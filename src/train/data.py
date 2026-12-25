from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.train.dataloader import ShakespearDataset, generate_ip_op_pairs


def load_tokenizer(
    tokenizer_name: str,
    save_dir: Path,
    checkpoint: Path,
    *,
    local_files_only: bool = False,
) -> PreTrainedTokenizerBase:
    if local_files_only or checkpoint.is_file() or (save_dir / "tokenizer_config.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(save_dir, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer.pad_token_id in (None, tokenizer.eos_token_id):
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        save_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(save_dir)
    tokenizer.padding_side = "right"
    return tokenizer


def build_dataloader(
    tokenizer: PreTrainedTokenizerBase,
    text_file: str,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
    *,
    distributed: bool = False,
) -> DataLoader:
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None or pad_token_id == tokenizer.eos_token_id:
        raise ValueError("Training requires a padding token distinct from EOS")

    dataset = ShakespearDataset(tokenizer, text_file, max_seq_len)
    if len(dataset) == 0:
        raise ValueError("Training text must contain at least one next-token pair")

    sampler = DistributedSampler(dataset) if distributed else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        collate_fn=partial(generate_ip_op_pairs, pad_token_id=pad_token_id),
    )
