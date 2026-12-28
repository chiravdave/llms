"""Standalone generation for Mamba models."""

from collections.abc import Callable
from typing import TypeVar

import torch


CacheT = TypeVar("CacheT")


@torch.no_grad()
def generate_tokens(
    score_tokens: Callable[[torch.Tensor], torch.Tensor],
    batch: torch.Tensor,
    *,
    TEMPERATURE: float = 1.0,
    MAX_SEQ_LEN: int = 512,
    EOS_TOKEN_ID: int | None = None,
    prefill: Callable[[torch.Tensor], tuple[torch.Tensor, CacheT]] | None = None,
    step: Callable[[torch.Tensor, CacheT], tuple[torch.Tensor, CacheT]] | None = None,
) -> torch.Tensor:
    """Generate new token IDs for one prompt, up to MAX_SEQ_LEN total tokens."""
    if batch.ndim != 2 or batch.size(0) != 1 or batch.size(1) == 0:
        raise ValueError("Expected one nonempty prompt shaped [1, seq_len]")
    if not 0.0 <= TEMPERATURE <= 1.0:
        raise ValueError("Temperature must be between 0 and 1")

    max_new_tokens = MAX_SEQ_LEN - batch.size(1)
    if max_new_tokens <= 0:
        return batch[:, :0]
    if (prefill is None) != (step is None):
        raise ValueError("Cached generation requires both prefill and step")

    tokens = batch
    generated = []
    for i in range(max_new_tokens):
        if prefill is not None and step is not None:
            # The prompt initializes the cache. Each later call consumes only
            # the last sampled token and updates the same fixed-size memory.
            logits, cache = prefill(tokens) if i == 0 else step(tokens, cache)
        else:
            logits = score_tokens(tokens)
        last_logits = logits[:, -1, :]
        if TEMPERATURE == 0.0:
            next_token = last_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(last_logits / TEMPERATURE, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        generated.append(next_token)
        if EOS_TOKEN_ID is not None and next_token.item() == EOS_TOKEN_ID:
            break
        tokens = next_token if step is not None else torch.cat((tokens, next_token), dim=1)

    return torch.cat(generated, dim=1)
