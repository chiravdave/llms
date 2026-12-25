from typing import Any, Dict

import torch

from src.models.deepseek import DeepSeek
from src.train.transformer import train_transformer
from src.train.utils import DeepSeekModelArgs


def train(config: Dict[str, Any], device: torch.device) -> None:
    train_transformer(config, device, DeepSeek, DeepSeekModelArgs)
