from math import ceil

import torch
from torch import nn
from torch.nn import functional as F


class Mamba1Block(nn.Module):
    """Mamba-1 mixer for [batch, tokens, d_model] inputs with at least one token."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upward projection of input features: (_, seq_len, d_model) -> (_, seq_len, 2 * d_inner)
        # Tensor split along feature dim: (_, seq_len, d_inner), (_, seq_len, d_inner)
        signal, gate = self.in_proj(x).chunk(2, dim=-1)

        # Transpose for Conv1d: (_, seq_len, d_inner) -> (_, d_inner, seq_len).
        # Left padding adds d_conv - 1 positions so each window ends at the current token.
        signal = F.pad(signal.transpose(1, 2), (self.conv_left_padding, 0))
        # Convolution restores (_, d_inner, seq_len).
        signal = self.conv(signal)
        # Restore (_, seq_len, d_inner) so ssm_proj sees features on the last axis.
        signal = F.silu(signal.transpose(1, 2))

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
        mixed = self._selective_scan(signal, delta, A, B, C)

        # A local cue can help predict the next token even if it is barely written to memory.
        # The skip gives that cue a direct path alongside what the scan recalls.
        mixed = mixed + self.d_skip * signal
        # The current token can emphasize or suppress features from local context and memory
        # before the block passes them to the next layer.
        # Gate multiplication preserves (_, seq_len, d_inner).
        # Output projection maps (_, seq_len, d_inner) -> (_, seq_len, d_model).
        return self.out_proj(mixed * F.silu(gate))

    def _selective_scan(
        self,
        signal: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """Return one readout per token in a nonempty sequence, starting with zero state.

        signal and delta: (batch, seq_len, d_inner)
        A: (d_inner, d_state)
        B and C: (batch, seq_len, d_state)
        """
        batch_size, seq_len, d_inner = signal.shape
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
        return torch.stack(readouts, dim=1).to(dtype=signal.dtype)
