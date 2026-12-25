from typing import Any, Dict

import torch

from src.models.mistral import Mistral
from src.train.transformer import train_transformer
from src.train.utils import MistralModelArgs


def train(config: Dict[str, Any], device: torch.device) -> None:
    num_experts = config["model_args"].get("num_experts", MistralModelArgs.num_experts)
    # An expert can receive no tokens on a rank, leaving its weights without gradients.
    train_transformer(
        config, device, Mistral, MistralModelArgs, find_unused_parameters=num_experts > 1
    )
