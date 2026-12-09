"""Shared configuration loading helpers for GlaDos model components."""

from pathlib import Path
from typing import Any

import torch
import yaml

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent.parent / "configs" / "config.yaml"
)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the full project YAML configuration."""
    path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_model_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the `model` section from the project YAML config."""
    return load_config(config_path)["model"]


def resolve_dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    """Convert a string dtype name from config.yaml into a torch.dtype."""
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    key = dtype.strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_MAP)}"
        )
    return _DTYPE_MAP[key]
