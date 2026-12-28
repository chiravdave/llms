"""Standalone generation for Transformer models."""

import torch


@torch.no_grad()
def generate_tokens(
    model,
    batch: torch.Tensor,
    *,
    TEMPERATURE: float = 1.0,
    MAX_SEQ_LEN: int = 512,
    EOS_TOKEN_ID: int | None = None,
    USE_CACHE: bool = True,
) -> torch.Tensor:
    """Generate a continuation for one prompt, with optional KV caching."""
    if batch.ndim != 2 or batch.size(0) != 1 or batch.size(1) == 0:
        raise ValueError("Expected one nonempty prompt shaped [1, seq_len]")
    if not 0.0 <= TEMPERATURE <= 1.0:
        raise ValueError("Temperature must be between 0 and 1")

    prompt_len = batch.size(1)
    if prompt_len >= MAX_SEQ_LEN:
        return batch[:, :0]
    if MAX_SEQ_LEN - 1 > model.freqs.size(0):
        raise ValueError("Generation length exceeds available rotary positions")

    if USE_CACHE:
        model.eval(batch.size(0), MAX_SEQ_LEN - 1)
    else:
        model.train(False)

    tokens = batch
    generated = []
    for seq_len in range(prompt_len, MAX_SEQ_LEN):
        if USE_CACHE:
            # Prefill with the prompt, then embed just the latest sampled token.
            # DeepSeek reconstructs cached keys, so it needs their positions too.
            embeddings = model.token_embeddings(tokens)
            logits = model.forward_pass(embeddings, model.freqs[:seq_len], use_cache=True)
        else:
            logits = model(tokens)
        last_logits = logits[:, -1, :]
        if TEMPERATURE == 0.0:
            next_token = last_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(last_logits / TEMPERATURE, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        generated.append(next_token)
        if EOS_TOKEN_ID is not None and next_token.item() == EOS_TOKEN_ID:
            break
        tokens = next_token if USE_CACHE else torch.cat((tokens, next_token), dim=1)

    return torch.cat(generated, dim=1)
