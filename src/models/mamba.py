from collections.abc import Callable
from typing import TypeVar

import torch
from torch import nn

from src.inference.mamba_generation import generate_tokens
from src.layers.mamba import Mamba1Block, Mamba2Block, MambaCache
from src.layers.norm import RMSNorm
from src.train.utils import Mamba2ModelArgs, MambaModelArgs


ModelArgsT = TypeVar("ModelArgsT", bound=MambaModelArgs)


class MambaLayer(nn.Module):
    """Wrap the sequence mixer with normalization and a residual path."""

    def __init__(self, args: MambaModelArgs, mixer: Mamba1Block | Mamba2Block) -> None:
        super().__init__()
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.mixer = mixer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the original token features alongside what the mixer learns from the sequence.
        # Both paths have shape (_, seq_len, dim), so they can be added elementwise.
        return x + self.mixer(self.norm(x))

    def prefill(self, x: torch.Tensor) -> tuple[torch.Tensor, MambaCache]:
        mixed, cache = self.mixer.prefill(self.norm(x))
        return x + mixed, cache

    def step(self, x: torch.Tensor, cache: MambaCache) -> tuple[torch.Tensor, MambaCache]:
        mixed, next_cache = self.mixer.step(self.norm(x), cache)
        return x + mixed, next_cache


class Mamba1Layer(MambaLayer):
    def __init__(self, args: MambaModelArgs) -> None:
        super().__init__(
            args,
            Mamba1Block(
                d_model=args.dim,
                d_state=args.d_state,
                d_conv=args.d_conv,
                expand=args.expand,
            ),
        )


class Mamba2Layer(MambaLayer):
    def __init__(self, args: Mamba2ModelArgs) -> None:
        super().__init__(
            args,
            Mamba2Block(
                d_model=args.dim,
                d_state=args.d_state,
                d_conv=args.d_conv,
                expand=args.expand,
                n_heads=args.n_heads,
                chunk_size=args.chunk_size,
                norm_eps=args.norm_eps,
            ),
        )


class Mamba(nn.Module):
    """Mamba next-token model parameterized by the layer used in its stack."""

    def __init__(
        self, args: ModelArgsT, layer_type: Callable[[ModelArgsT], MambaLayer]
    ) -> None:
        super().__init__()
        if args.vocab_size <= 0:
            raise ValueError("Vocab size must be positive")
        self.token_embeddings = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(layer_type(args) for _ in range(args.n_layers))
        self.rms_norm = RMSNorm(args.dim, args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Map token IDs (_, seq_len) to logits (_, seq_len, vocab_size)."""
        # (_, seq_len) -> (_, seq_len, dim)
        embeddings = self.token_embeddings(batch)
        return self.forward_pass(embeddings)

    def forward_pass(self, embeddings: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            embeddings = layer(embeddings)

        # (_, seq_len, dim) -> (_, seq_len, vocab_size)
        return self.output(self.rms_norm(embeddings))

    @torch.no_grad()
    def prefill(self, batch: torch.Tensor) -> tuple[torch.Tensor, list[MambaCache]]:
        """Return the prompt's last logits and one cache per layer."""
        embeddings = self.token_embeddings(batch)
        caches = []
        for layer in self.layers:
            embeddings, cache = layer.prefill(embeddings)
            caches.append(cache)
        # Only the last prompt position is used to sample the next token.
        return self.output(self.rms_norm(embeddings[:, -1:])), caches

    @torch.no_grad()
    def step(
        self, batch: torch.Tensor, caches: list[MambaCache]
    ) -> tuple[torch.Tensor, list[MambaCache]]:
        """Return next-token logits after consuming one token per batch item."""
        if batch.ndim != 2 or batch.size(1) != 1:
            raise ValueError("Expected one token per batch item shaped (batch, 1)")
        embeddings = self.token_embeddings(batch)
        next_caches = []
        for layer, cache in zip(self.layers, caches, strict=True):
            embeddings, next_cache = layer.step(embeddings, cache)
            next_caches.append(next_cache)
        return self.output(self.rms_norm(embeddings)), next_caches

    def save_ckpt(
        self, epoch: int, ckpt_path: str, optimizer: torch.optim.Optimizer | None = None
    ) -> None:
        checkpoint = {"epoch": epoch, "model_state_dict": self.state_dict()}
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(checkpoint, ckpt_path)

    def load_ckpt(
        self, ckpt_path: str, optimizer: torch.optim.Optimizer | None = None
    ) -> int:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None:
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            else:
                print("No optimizer states found in the checkpoint file")
        return checkpoint["epoch"]

    def generate(
        self,
        batch: torch.Tensor,
        *,
        TEMPERATURE: float = 1.0,
        MAX_SEQ_LEN: int = 512,
        EOS_TOKEN_ID: int | None = None,
        USE_CACHE: bool = True,
    ) -> torch.Tensor:
        """Generate new token IDs for one prompt, up to MAX_SEQ_LEN total tokens."""
        return generate_tokens(
            self,
            batch,
            TEMPERATURE=TEMPERATURE,
            MAX_SEQ_LEN=MAX_SEQ_LEN,
            EOS_TOKEN_ID=EOS_TOKEN_ID,
            prefill=self.prefill if USE_CACHE else None,
            step=self.step if USE_CACHE else None,
        )


class Mamba1(Mamba):
    """Next-token model with Mamba-1 selective scan layers."""

    def __init__(self, args: MambaModelArgs) -> None:
        super().__init__(args, Mamba1Layer)


class Mamba2(Mamba):
    """Next-token model with Mamba-2 chunked SSD layers."""

    def __init__(self, args: Mamba2ModelArgs) -> None:
        super().__init__(args, Mamba2Layer)
