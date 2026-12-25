from collections.abc import Callable
from pathlib import Path

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from transformers import PreTrainedTokenizerBase

from src.train.data import build_dataloader, load_tokenizer
from src.train.trainer import Trainer
from src.train.utils import ModelArgs, configure_optimizer, setups


def train_transformer(
    config: dict,
    device: torch.device,
    model_type: Callable[[ModelArgs], nn.Module],
    args_type: type[ModelArgs],
    *,
    find_unused_parameters: bool = False,
) -> None:
    distributed = config.get("ddp", False)
    if device.type == "cuda":
        setups(device.type)
    else:
        torch.manual_seed(42)

    if distributed:
        dist.init_process_group(backend="nccl")
    try:
        _train(
            config, device, model_type, args_type, distributed,
            find_unused_parameters=find_unused_parameters,
        )
    finally:
        if distributed:
            dist.destroy_process_group()


def _load_training_tokenizer(
    tokenizer_name: str,
    save_dir: Path,
    checkpoint: Path,
    device: torch.device,
    distributed: bool,
) -> PreTrainedTokenizerBase:
    if not distributed:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        return load_tokenizer(tokenizer_name, save_dir, checkpoint)

    tokenizer = None
    load_error = None
    failed = torch.zeros(1, dtype=torch.int32, device=device)
    if dist.get_rank() == 0:
        try:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            tokenizer = load_tokenizer(tokenizer_name, save_dir, checkpoint)
        except Exception as exc:
            load_error = exc
            failed.fill_(1)

    # Every rank waits here for rank zero to finish and report success or failure.
    dist.broadcast(failed, src=0)
    if failed.item():
        raise RuntimeError(f"Rank 0 could not prepare the tokenizer in {save_dir}") from load_error

    if tokenizer is None:
        tokenizer = load_tokenizer(tokenizer_name, save_dir, checkpoint, local_files_only=True)
    return tokenizer


def _train(
    config: dict,
    device: torch.device,
    model_type: Callable[[ModelArgs], nn.Module],
    args_type: type[ModelArgs],
    distributed: bool,
    *,
    find_unused_parameters: bool,
) -> None:
    save_dir = Path(config["save"]["model_save_dir"])
    checkpoint = save_dir / config["save"]["ckpt"]
    tokenizer = _load_training_tokenizer(config["tokenizer"], save_dir, checkpoint, device, distributed)

    model_args = args_type(vocab_size=len(tokenizer), device=str(device), **config["model_args"])
    model = model_type(model_args).to(device)
    optimizer = configure_optimizer(
        model.named_parameters(), lr_rate=6e-4, weight_decay=0.1, device_type=device.type
    )
    if checkpoint.is_file():
        print(f"Loading checkpoint from {checkpoint}.")
        model.load_ckpt(str(checkpoint), optimizer)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index],
            find_unused_parameters=find_unused_parameters,
        )

    hyper_params = config["hyper_params"].copy()
    batch_size = hyper_params.pop("batch_size")
    if device.type == "cpu":
        hyper_params["use_mix_precision"] = False
    dataloader = build_dataloader(
        tokenizer, config["text_file"], model_args.max_seq_len, batch_size, device,
        distributed=distributed,
    )
    trainer = Trainer(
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
    if distributed:
        trainer.train_ddp()
    else:
        trainer.train()
