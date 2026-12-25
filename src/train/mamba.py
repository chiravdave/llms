from typing import Any, Dict
from pathlib import Path

import torch

from src.models.mamba import Mamba1
from src.train.data import build_dataloader, load_tokenizer
from src.train.mamba_trainer import MambaTrainer
from src.train.utils import MambaModelArgs, configure_optimizer


def train(config: Dict[str, Any], device: torch.device) -> None:
    torch.manual_seed(42)
    save_dir = Path(config["save"]["model_save_dir"])
    checkpoint = save_dir / config["save"]["ckpt"]

    tokenizer = load_tokenizer(config["tokenizer"], save_dir, checkpoint)

    model_args = MambaModelArgs(vocab_size=len(tokenizer), **config["model_args"])
    model = Mamba1(model_args).to(device)
    optimizer = configure_optimizer(
        model.named_parameters(), lr_rate=6e-4, weight_decay=0.1, device_type=device.type
    )
    start_epoch = 0
    if checkpoint.is_file():
        start_epoch = model.load_ckpt(str(checkpoint), optimizer)
        print(f"Resuming from checkpoint after epoch {start_epoch}.")

    hyper_params = config["hyper_params"].copy()
    batch_size = hyper_params.pop("batch_size")
    if hyper_params["use_mix_precision"] and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        print(f"Using float32 training on {device}.")
        hyper_params["use_mix_precision"] = False

    dataloader = build_dataloader(
        tokenizer, config["text_file"], model_args.max_seq_len, batch_size, device
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    trainer = MambaTrainer(
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        train_dataloader=dataloader,
        model_save_dir=str(save_dir),
        ckpt=config["save"]["ckpt"],
        device=device,
        device_type=device.type,
        **hyper_params,
    )
    trainer.train(start_epoch=start_epoch)
