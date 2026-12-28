from argparse import ArgumentParser

import torch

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
    run_completions(model.generate, tokenizer, device, model_args.max_seq_len, args)


if __name__ == "__main__":
    main()
