from typing import Any, Dict

import torch

from src.models.llama2 import Llama2
from src.train.transformer import train_transformer
from src.train.utils import ModelArgs


def train(config: Dict[str, Any], device: torch.device) -> None:
    train_transformer(config, device, Llama2, ModelArgs)
