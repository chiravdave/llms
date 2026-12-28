from math import ceil, log
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from src.layers.norm import RMSNorm


class MambaCache(NamedTuple):
    conv_history: torch.Tensor
    state: torch.Tensor


class _MambaBlock(nn.Module):
    conv: nn.Conv1d
    conv_left_padding: int

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _, _ = self._run(x, None)
        return output

    def prefill(self, x: torch.Tensor) -> tuple[torch.Tensor, MambaCache]:
        """Process a prompt and return the memory needed to continue it."""
        return self._run_cached(x, None)

    def step(self, x: torch.Tensor, cache: MambaCache) -> tuple[torch.Tensor, MambaCache]:
        """Process one new token shaped (batch, 1, d_model)."""
        if x.ndim != 3 or x.size(1) != 1:
            raise ValueError("Expected one token shaped (batch, 1, d_model)")
        return self._run_cached(x, cache)

    def _run_cached(
        self, x: torch.Tensor, cache: MambaCache | None
    ) -> tuple[torch.Tensor, MambaCache]:
        output, state, conv_input = self._run(x, cache)
        # Save the raw inputs to Conv1d. Copy the tail so the cache does not
        # retain the whole prompt's storage. With d_conv=1 the tail is empty.
        tail_start = conv_input.size(-1) - self.conv_left_padding
        conv_history = conv_input[..., tail_start:].clone()
        return output, MambaCache(conv_history, state)

    def _convolve(
        self, features: torch.Tensor, cache: MambaCache | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # (_, length, features) -> (_, features, length) for Conv1d.
        conv_input = features.transpose(1, 2)
        if cache is None:
            conv_input = F.pad(conv_input, (self.conv_left_padding, 0))
        else:
            # The saved history supplies the preceding d_conv - 1 positions.
            conv_input = torch.cat((cache.conv_history, conv_input), dim=-1)
        return F.silu(self.conv(conv_input).transpose(1, 2)), conv_input

    def _run(
        self, x: torch.Tensor, cache: MambaCache | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class Mamba1Block(_MambaBlock):
    """
    Mamba-1 mixer for [batch, tokens, d_model] inputs.
    """

    def __init__(
        self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2
    ) -> None:
        super().__init__()
        d_inner = expand * d_model
        self.d_state = d_state
        # Project through a smaller dt_rank dimension to use fewer weights
        # than a direct projection from d_inner to d_inner.
        self.dt_rank = ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        # Left-only padding will be applied during forward pass so no future tokens are visible.
        self.conv_left_padding = d_conv - 1
        self.conv = nn.Conv1d(
            d_inner, d_inner, d_conv, groups=d_inner, padding="valid"
        )
        self.ssm_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        # S4D-Real is Mamba-1's HiPPO-derived diagonal initialization: A[n] = -(n + 1).
        # Each signal feature gets its own copy.
        initial_decay_magnitudes = torch.arange(1, d_state + 1, dtype=torch.float32)
        # Store as log magnitudes so that -exp(self.A_log) gives the intended starting rates
        # (e.g. -exp(log(2)) = -2)
        # (d_state,) -> (d_inner, d_state)
        self.A_log = nn.Parameter(initial_decay_magnitudes.log().repeat(d_inner, 1))
        # Learn how much of each convolved signal feature to add directly to the scan output.
        self.d_skip = nn.Parameter(torch.ones(d_inner))

    def _run(
        self, x: torch.Tensor, cache: MambaCache | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Upward projection of input features: (_, seq_len, d_model) -> (_, seq_len, 2 * d_inner)
        # Tensor split along feature dim: (_, seq_len, d_inner), (_, seq_len, d_inner)
        signal, gate = self.in_proj(x).chunk(2, dim=-1)

        # Convolution preserves (_, seq_len, d_inner) for ssm_proj.
        signal, conv_input = self._convolve(signal, cache)

        # ssm_proj produces dt_rank step features alongside the write and read weights.
        # dt_proj combines those shared features into one step size per signal feature,
        # so each signal feature can control its own state update.
        # (_, seq_len, d_inner) -> (_, seq_len, dt_rank + 2 * d_state)
        dt_features, B, C = self.ssm_proj(signal).split(
            (self.dt_rank, self.d_state, self.d_state), dim=-1
        )
        # Softplus makes the projected step size for each feature positive.
        # (_, seq_len, dt_rank) -> (_, seq_len, d_inner)
        delta = F.softplus(self.dt_proj(dt_features))
        # A is shared across tokens. The scan retains old state by exp(delta_t * A),
        # so a smaller delta_t preserves more and a larger delta_t decays more.
        # We apply exponential so that the value remains positive which we then negate to
        # get negative rates.
        A = -self.A_log.exp()
        state = cache.state if cache is not None else None
        mixed, state = self._selective_scan(signal, delta, A, B, C, state)

        # A local cue can help predict the next token even if it is barely written to memory.
        # The skip gives that cue a direct path alongside what the scan recalls.
        mixed = mixed + self.d_skip * signal
        # The current token can emphasize or suppress features from local context and memory
        # before the block passes them to the next layer.
        # Gate multiplication preserves (_, seq_len, d_inner).
        # Output projection maps (_, seq_len, d_inner) -> (_, seq_len, d_model).
        return self.out_proj(mixed * F.silu(gate)), state, conv_input

    def _selective_scan(
        self,
        signal: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return one readout per token and the final state. Start at zero for a new prompt.

        signal and delta: (batch, seq_len, d_inner)
        A: (d_inner, d_state)
        B and C: (batch, seq_len, d_state)
        """
        batch_size, seq_len, d_inner = signal.shape
        if state is None:
            state = A.new_zeros((batch_size, d_inner, A.size(-1)))
        delta = delta.to(dtype=A.dtype)
        readouts = []

        for t in range(seq_len):
            # Looping over tokens one at a time in increasing order.
            signal_t = signal[:, t]  # (_, d_inner)
            delta_t = delta[:, t]  # (_, d_inner)

            # Scale each feature's decay rates by this token's step size.
            # (_, d_inner, 1) * (d_inner, d_state) -> (_, d_inner, d_state)
            retention = (delta_t.unsqueeze(-1) * A).exp()

            # Scale the token's write weights by the input to each signal feature.
            # Multiply delta_t by signal_t first to keep the intermediate at (batch, d_inner).
            # Multiplying by B first would introduce the d_state axis earlier.
            # Step 1: (_, d_inner) * (_, d_inner) -> (_, d_inner)
            # Step 2: (_, d_inner, 1) * (_, 1, d_state) -> (_, d_inner, d_state)
            write = (delta_t * signal_t).unsqueeze(-1) * B[:, t].unsqueeze(1)

            # State update
            # Step 1: (_, d_inner, d_state) * (_, d_inner, d_state) -> (_, d_inner, d_state)
            # Step 2: (_, d_inner, d_state) + (_, d_inner, d_state) -> (_, d_inner, d_state)
            state = retention * state + write

            # Read the updated state by summing over its d_state slots for each feature.
            # Step 1: (_, d_inner, d_state) * (_, 1, d_state) -> (_, d_inner, d_state)
            # Step 2: (_, d_inner, d_state) -> (_, d_inner)
            readout = (state * C[:, t].unsqueeze(1)).sum(dim=-1)
            readouts.append(readout)

        # Stack of (_, d_inner) -> (_, seq_len, d_inner)
        return torch.stack(readouts, dim=1).to(dtype=signal.dtype), state


class Mamba2Block(_MambaBlock):
    """
    Mamba-2 mixer with chunked SSD for (batch, seq_len, d_model) inputs.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        n_heads: int = 4,
        chunk_size: int = 64,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_inner = expand * d_model
        if n_heads <= 0 or self.d_inner % n_heads != 0:
            raise ValueError("n_heads must be positive and divide d_inner")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        # Split the expanded channels evenly across the heads.
        self.n_heads = n_heads
        self.d_head = self.d_inner // n_heads
        self.d_state = d_state
        self.chunk_size = chunk_size

        # Use one group of write and read vectors shared across all heads.
        # Each head still has its own step size, decay rate, and memory.
        self.conv_dim = self.d_inner + 2 * d_state
        self.in_proj = nn.Linear(
            d_model, self.d_inner + self.conv_dim + self.n_heads, bias=False
        )
        self.conv_left_padding = d_conv - 1
        self.conv = nn.Conv1d(self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim)

        # Sample each head's decay magnitude uniformly from the reference range [1, 16].
        # At the same step size, a smaller magnitude keeps old state longer, so
        # heads start with different memory lifetimes.
        initial_decay_magnitudes = torch.empty(self.n_heads).uniform_(1, 16)
        self.A_log = nn.Parameter(initial_decay_magnitudes.log())
        # Sample one target step size per head uniformly in log space. This gives
        # [0.001, 0.01] and [0.01, 0.1] equal probability.
        initial_dt = torch.empty(self.n_heads).uniform_(log(0.001), log(0.1)).exp()
        # Invert softplus so softplus(dt_bias) recovers the target when the token's
        # projected dt is zero. expm1 computes exp(-initial_dt) - 1 accurately
        # for small target step sizes.
        self.dt_bias = nn.Parameter(initial_dt + (-initial_dt).expm1().neg().log())

        # Learn one skip weight per head, shared across its channels. Start at 1
        # so the convolved signal initially contributes at full strength.
        # d_skip: (n_heads,)
        self.d_skip = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNorm(self.d_inner, eps=norm_eps)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _run(
        self, x: torch.Tensor, cache: MambaCache | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Project the gate, signal/write/read features, and step sizes in parallel.
        # (_, seq_len, d_model) -> (_, seq_len, d_inner), (_, seq_len, conv_dim) & (_, seq_len, n_heads)
        gate, signal_bc, dt = self.in_proj(x).split(
            (self.d_inner, self.conv_dim, self.n_heads), dim=-1
        )

        # Use local, causal context for the signal and both memory vectors.
        # Mamba-1 derives B and C from the convolved signal. Here, B and C have
        # their own projected features, each with its own depthwise filter over
        # the current and recent tokens. All filters run in the same Conv1d call.
        # Convolution preserves (_, seq_len, conv_dim).
        signal_bc, conv_input = self._convolve(signal_bc, cache)
        # Signal: (_, seq_len, d_inner). B and C: (_, seq_len, d_state).
        signal, B, C = signal_bc.split((self.d_inner, self.d_state, self.d_state), dim=-1)
        # (_, seq_len, d_inner) -> (batch, seq_len, n_heads, d_head)
        signal = signal.unflatten(-1, (self.n_heads, self.d_head))

        # Run the recurrence in float32. Disabling autocast stops it from lowering
        # precision, and the casts convert any 16-bit inputs.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dt, signal_fp, B, C = (t.float() for t in (dt, signal, B, C))
            # Softplus makes the projected step size for each head positive.
            delta = F.softplus(dt + self.dt_bias.float())
            # Decay rate for each head.
            # (_, seq_len, n_heads) * (n_heads,) -> (_, seq_len, n_heads)
            log_decay = -delta * self.A_log.float().exp()
            # Scale each channel's write by the head's step size:
            # write = delta * (signal * B) = (delta * signal) * B
            # (_, seq_len, n_heads, d_head) * (_, seq_len, n_heads, 1) -> (_, seq_len, n_heads, d_head)
            scaled_signal = signal_fp * delta.unsqueeze(-1)
            if cache is None:
                mixed, state = self._chunked_ssd(scaled_signal, log_decay, B, C)
            else:
                mixed, state = self._recurrent_step(scaled_signal, log_decay, B, C, cache.state)

        # Add the unscaled convolved signal so a local cue can
        # reach the output even when the current token barely writes it to memory.
        # d_skip[:, None]: (n_heads,) -> (n_heads, 1), shared across d_head channels.
        # signal * d_skip[:, None]: (_, seq_len, n_heads, d_head) * (n_heads, 1)
        # -> (_, seq_len, n_heads, d_head), the same shape as the SSD readout.
        # Add the skip and readout elementwise, then flatten the last two axes
        # to match the gate: (_, seq_len, n_heads, d_head) -> (_, seq_len, d_inner).
        mixed = (mixed + signal * self.d_skip[:, None]).flatten(-2)
        # The gate comes straight from this token's input projection. It bypasses
        # the convolution and SSD so the current token can use its own features
        # to emphasize or suppress what the mixer recalls from memory and local context.
        # mixed and gate both have shape (_, seq_len, d_inner). Multiply feature
        # by feature, normalize across d_inner, then project back to d_model.
        gated = self.norm(mixed * F.silu(gate))
        return self.out_proj(gated.to(dtype=signal.dtype)), state, conv_input

    def _recurrent_step(
        self,
        scaled_signal: torch.Tensor,
        log_decay: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # One token needs one recurrence update. Broadcast the head's decay
        # across channels and slots, then write B times each scaled channel.
        # Both terms have shape (batch, n_heads, d_head, d_state).
        retention = log_decay[:, 0].exp()[..., None, None]
        write = scaled_signal[:, 0, :, :, None] * B[:, 0, None, None, :]
        state = retention * state + write
        # Read the updated slots with C and restore the length-1 token axis.
        # (batch, n_heads, d_head, d_state) -> (batch, 1, n_heads, d_head)
        readout = (state * C[:, 0, None, None, :]).sum(dim=-1).unsqueeze(1)
        return readout, state

    def _chunked_ssd(
        self,
        scaled_signal: torch.Tensor,
        log_decay: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the recurrent readouts with matrix multiplications inside each chunk.

        For one channel, the token-by-token update is
            h_t = a_t * h_(t-1) + B_t * x_t
            y_t = dot(C_t, h_t)
        Here a_t = exp(log_decay_t) is shared by the head and x_t is already
        scaled by the step size. Expanding h_t separates the incoming state
        from writes made inside the chunk. We read both contributions and
        pass the final state across the chunk boundary.
        """
        batch_size, seq_len, _, _ = scaled_signal.shape
        state = scaled_signal.new_zeros(
            (batch_size, self.n_heads, self.d_head, self.d_state)
        )
        readouts = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            length = end - start
            # Put heads before tokens so matmul works on each head's last two dimensions.
            # x: (_, n_heads, length, d_head). decay: (_, n_heads, length).
            x = scaled_signal[:, start:end].transpose(1, 2)
            decay = log_decay[:, start:end].transpose(1, 2)
            # Slice B and C to this chunk. Both have shape (_, 1, length, d_state).
            # The singleton axis broadcasts the same write and read vectors over heads.
            write = B[:, None, start:end]
            read = C[:, None, start:end]

            # 1. Expand the recurrence for writes made inside this chunk.
            # log_steps repeats each token's log decay across all source columns.
            # For one head with three tokens, let L1, L2, L3 = log(a1), log(a2), log(a3).
            # log_steps = [[L1, L1, L1], [L2, L2, L2], [L3, L3, L3]].
            # (_, n_heads, length, 1) -> (_, n_heads, length, length)
            log_steps = decay.unsqueeze(-1).expand(-1, -1, -1, length)

            # Row t, column s is how much of token s's write survives at token t.
            # tril(-1) keeps steps after the write, and cumsum down the rows adds
            # their log decays. exp turns that sum into a product. The diagonal
            # is 1 because each token writes after its own decay. The final tril()
            # zeros future writes. For three tokens, pair_retention is
            # [[1, 0, 0], [a2, 1, 0], [a2 * a3, a3, 1]].
            # With a constant decay of 0.5, the bottom-left entry is 0.5**2 = 0.25.
            # pair_retention: (batch, n_heads, length, length)
            pair_retention = log_steps.tril(diagonal=-1).cumsum(dim=-2).exp().tril()

            # Substitute the expanded state into y_t = dot(C_t, h_t). The
            # coefficient on x_s is dot(C_t, B_s) * pair_retention[t, s].
            # For example, if C_t reads B_s with weight 2 and half the write
            # survives, the coefficient on x_s is 2 * 0.5 = 1.
            # read @ write.transpose(-1, -2):
            # (_, 1, length, d_state) @ (_, 1, d_state, length) -> (_, 1, length, length)
            # Multiply by pair_retention, broadcasting over the head axis:
            # (_, 1, length, length) * (_, n_heads, length, length) -> (_, n_heads, length, length)
            weights = (read @ write.transpose(-1, -2)) * pair_retention
            # The shared decay lets every channel in the head reuse these
            # coefficients. One matmul gets all the local readouts in the chunk.
            # (_, n_heads, length, length) @ (_, n_heads, length, d_head)
            local = weights @ x

            # 2. Read the state that arrived from earlier chunks. To get its
            # contribution at token t, multiply by every decay from the start of
            # this chunk through t. For [a1, a2, a3], that gives
            # [a1, a1 * a2, a1 * a2 * a3], or [0.5, 0.25, 0.125] if all are 0.5.
            # prefix_retention: (batch, n_heads, length)
            prefix_retention = decay.cumsum(dim=-1).exp()

            # Each token reads the same incoming state with its own C_t. Because
            # retention is a scalar per head, apply it after the dot product.
            # For state [4, 2] and C_2 = [1, 1], token 2 gets (4 + 2) * 0.25 = 1.5.
            # read @ state.transpose(-1, -2):
            # (_, 1, length, d_state) @ (_, n_heads, d_state, d_head) -> (_, n_heads, length, d_head)
            # Multiply by prefix_retention.unsqueeze(-1), broadcasting over d_head:
            # (_, n_heads, length, d_head) * (_, n_heads, length, 1) -> (_, n_heads, length, d_head)
            carried = (read @ state.transpose(-1, -2)) * prefix_retention.unsqueeze(-1)
            # Add the local writes and restore (batch, length, n_heads, d_head).
            readouts.append((local + carried).transpose(1, 2))

            # 3. Build h for the next chunk. Take the last row of pair_retention
            # to get how much of each local write survives at the final token.
            # With x = [2, 4] and last-row retention [0.5, 1], this gives [1, 4].
            # pair_retention[..., -1, :]: (_, n_heads, length)
            # unsqueeze(-1) lets retention broadcast across channels:
            # (_, n_heads, length, d_head) * (_, n_heads, length, 1) -> (_, n_heads, length, d_head)
            final_writes = x * pair_retention[..., -1, :].unsqueeze(-1)

            # Scale the incoming state by the full chunk's decay. For [4, 2]
            # with two decays of 0.5, the surviving memory is [1, 0.5].
            # (_, n_heads, d_head, d_state) * (_, n_heads, 1, 1) -> (_, n_heads, d_head, d_state)
            # Then add the local writes. The matmul applies each B_s and sums
            # across tokens. Here 1 * [1, 0] + 4 * [1, 1] gives [5, 4].
            # (_, n_heads, d_head, length) @ (_, 1, length, d_state) -> (_, n_heads, d_head, d_state)
            # Both terms have the state shape. The sum is [6, 4.5] in this example.
            # Keep all slots so the next chunk can read them with its own C.
            state = state * prefix_retention[..., -1, None, None] + (
                final_writes.transpose(-1, -2) @ write
            )

        # Concatenate along tokens: (_, seq_len, n_heads, d_head).
        return torch.cat(readouts, dim=1), state

