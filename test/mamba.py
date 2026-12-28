from argparse import ArgumentParser

import torch

from src.train.config import load_model_config
from src.train.mamba import build_model
from test.common import load_completion_files, parse_completion_args, run_completions


def main() -> None:
    parser = ArgumentParser(description="Generate completions from a Mamba checkpoint.")
    parser.add_argument("--model", choices=("mamba1", "mamba2"), default="mamba1")
    args = parse_completion_args(parser)

    config = load_model_config(f"{args.model}.yaml")
    device = torch.device(config["device"])
    tokenizer, state_dict = load_completion_files(config, args.model)
    model, model_args = build_model(args.model, len(tokenizer), config["model_args"])
    model = model.to(device)
    model.load_state_dict(state_dict)
    model.eval()

    run_completions(model.generate, tokenizer, device, model_args.max_seq_len, args)


if __name__ == "__main__":
    main()
