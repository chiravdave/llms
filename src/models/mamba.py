from dataclasses import dataclass

import torch
from torch import nn

from src.layers.mamba import Mamba1Block
from src.layers.norm import RMSNorm
from src.train.utils import MambaModelArgs


class Mamba1Layer(nn.Module):
    """Wrap the sequence mixer with normalization and a residual path."""

    def __init__(self, args: MambaModelArgs) -> None:
        super().__init__()
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.mixer = Mamba1Block(
            d_model=args.dim,
            d_state=args.d_state,
            d_conv=args.d_conv,
            expand=args.expand,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the original token features alongside what the mixer learns from the sequence.
        return x + self.mixer(self.norm(x))


class Mamba1(nn.Module):
    """Mamba-1 next-token model with one vocabulary logit vector per token."""

    def __init__(self, args: MambaModelArgs) -> None:
        super().__init__()
        if args.vocab_size <= 0:
            raise ValueError("Vocab size must be positive")
        self.token_embeddings = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(Mamba1Layer(args) for _ in range(args.n_layers))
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

    @torch.no_grad()
    def generate(
        self,
        batch: torch.Tensor,
        *,
        TEMPERATURE: float = 1.0,
        MAX_SEQ_LEN: int = 512,
        EOS_TOKEN_ID: int | None = None,
    ) -> torch.Tensor:
        """Generate new token IDs for one prompt, up to MAX_SEQ_LEN total tokens."""
        if batch.ndim != 2 or batch.size(0) != 1 or batch.size(1) == 0:
            raise ValueError("Expected one nonempty prompt shaped [1, seq_len]")
        if not 0.0 <= TEMPERATURE <= 1.0:
            raise ValueError("Temperature must be between 0 and 1")

        prompt_len = batch.size(1)
        tokens = batch
        for _ in range(MAX_SEQ_LEN - prompt_len):
            # Run the scan over the current prefix. Its last position predicts the next token.
            logits = self(tokens)[:, -1, :]
            if TEMPERATURE == 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / TEMPERATURE, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat((tokens, next_token), dim=1)
            if EOS_TOKEN_ID is not None and next_token.item() == EOS_TOKEN_ID:
                break

        return tokens[:, prompt_len:]
