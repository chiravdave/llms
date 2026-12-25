from argparse import ArgumentParser
from functools import partial

import torch
from torch import nn

from src.models.deepseek import DeepSeek
from src.models.llama2 import Llama2
from src.models.mistral import Mistral
from src.train.config import load_model_config
from src.train.utils import DeepSeekModelArgs, MistralModelArgs, ModelArgs
from test.common import load_completion_files, parse_completion_args, run_completions


MODELS = {
    "llama2": (Llama2, ModelArgs),
    "mistral": (Mistral, MistralModelArgs),
    "deepseek": (DeepSeek, DeepSeekModelArgs),
}


@torch.no_grad()
def generate(
    model: nn.Module,
    tokens: torch.Tensor,
    *,
    TEMPERATURE: float,
    MAX_SEQ_LEN: int,
    EOS_TOKEN_ID: int | None,
) -> torch.Tensor:
    prompt_len = tokens.size(1)
    for _ in range(MAX_SEQ_LEN - prompt_len):
        # Score the full prefix with the same causal forward pass used during training.
        logits = model(tokens)[:, -1, :]
        if TEMPERATURE == 0.0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / TEMPERATURE, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat((tokens, next_token), dim=1)
        if EOS_TOKEN_ID is not None and next_token.item() == EOS_TOKEN_ID:
            break
    return tokens[:, prompt_len:]


def main() -> None:
    parser = ArgumentParser(description="Generate completions from a Transformer checkpoint.")
    parser.add_argument("--model", required=True, choices=MODELS)
    args = parse_completion_args(parser)

    config = load_model_config(f"{args.model}.yaml")
    device = torch.device(config["device"])
    tokenizer, state_dict = load_completion_files(config, args.model)
    model_type, args_type = MODELS[args.model]
    model_args = args_type(vocab_size=len(tokenizer), device=str(device), **config["model_args"])
    model = model_type(model_args).to(device)
    model.load_state_dict(state_dict)
    # The standard eval mode is enough for full-prefix decoding.
    model.train(False)

    run_completions(partial(generate, model), tokenizer, device, model_args.max_seq_len, args)


if __name__ == "__main__":
    main()
