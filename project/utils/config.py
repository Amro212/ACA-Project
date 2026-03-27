from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    seq_len: int
    n_layers: int
    d_model: int
    n_heads: int
    mlp_ratio: float
    dropout: float


def load_model_config(name: str) -> ModelConfig:
    config_path = Path(__file__).resolve().parents[2] / "configs" / f"{name}.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return ModelConfig(**payload)
