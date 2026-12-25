from argparse import ArgumentParser

import torch

from src.models.mamba import Mamba1
from src.train.config import load_model_config
from src.train.utils import MambaModelArgs
from test.common import load_completion_files, parse_completion_args, run_completions


def main() -> None:
    parser = ArgumentParser(description="Generate completions from a Mamba-1 checkpoint.")
    args = parse_completion_args(parser)

    config = load_model_config("mamba1.yaml")
    device = torch.device(config["device"])
    tokenizer, state_dict = load_completion_files(config, "mamba1")
    model_args = MambaModelArgs(vocab_size=len(tokenizer), **config["model_args"])
    model = Mamba1(model_args).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    run_completions(model.generate, tokenizer, device, model_args.max_seq_len, args)


if __name__ == "__main__":
    main()
