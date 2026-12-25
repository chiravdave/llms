import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class ShakespearDataset(Dataset[Tensor]):
    """Read a continuous token stream as windows for next-token prediction."""

    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, text_file: str, max_seq_len: int
    ) -> None:
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")

        with open(text_file, encoding="utf-8") as source_file:
            text = source_file.read()

        token_ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        eos_token_id = tokenizer.eos_token_id
        if token_ids and eos_token_id is not None and token_ids[-1] != eos_token_id:
            token_ids.append(eos_token_id)

        tokens = torch.tensor(token_ids, dtype=torch.long)
        # Include one extra token for the final target in each window.
        # That target is also the first input of the next window.
        self.windows = [
            tokens[start : start + max_seq_len + 1]
            for start in range(0, len(tokens) - 1, max_seq_len)
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tensor:
        return self.windows[idx]


def generate_ip_op_pairs(batch: list[Tensor], pad_token_id: int) -> tuple[Tensor, Tensor]:
    """Shift each window by one token and right-pad the resulting batch."""
    inputs = pad_sequence(
        [tokens[:-1] for tokens in batch], batch_first=True, padding_value=pad_token_id
    )
    targets = pad_sequence(
        [tokens[1:] for tokens in batch], batch_first=True, padding_value=pad_token_id
    )
    return inputs, targets
