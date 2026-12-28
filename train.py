from argparse import ArgumentParser
from functools import partial
from os import environ

import torch

from src.train import deepseek, llama2, mamba, mistral
from src.train.config import load_model_config


TRAINERS = {
    "llama2": llama2.train,
    "mistral": mistral.train,
    "deepseek": deepseek.train,
    "mamba1": mamba.train,
    "mamba2": partial(mamba.train, model_name="mamba2"),
}


def main() -> None:
    parser = ArgumentParser(description="Train a model using its configuration in configs/.")
    parser.add_argument("--model", required=True, choices=TRAINERS)
    args = parser.parse_args()

    config = load_model_config(f"{args.model}.yaml")
    device = torch.device(config["device"])
    if config.get("ddp", False):
        if args.model in {"mamba1", "mamba2"}:
            parser.error("Mamba training supports a single device")
        if device.type != "cuda" or "LOCAL_RANK" not in environ:
            parser.error("DDP requires a CUDA device in the config and a torchrun launch")
        device = torch.device("cuda", int(environ["LOCAL_RANK"]))
    elif int(environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Enable ddp in the model config before using multiple torchrun processes")

    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            parser.error(f"CUDA device {index} is unavailable. Check the model's device setting.")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        parser.error("The model's device setting must specify cpu or a CUDA GPU")

    TRAINERS[args.model](config, device)


if __name__ == "__main__":
    main()
