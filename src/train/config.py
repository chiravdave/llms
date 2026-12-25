from pathlib import Path
from typing import Any

from yaml import safe_load


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_model_config(fname: str) -> dict[str, Any]:
    config_path = CONFIG_DIR / fname
    with config_path.open(encoding="utf-8") as config_file:
        return safe_load(config_file)
