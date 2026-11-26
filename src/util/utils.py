from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a YAML mapping: {path}")
    return config


def ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class _InlineListDumper(yaml.SafeDumper):
    """Keep mappings readable and all YAML lists in brackets."""


def _represent_inline_list(dumper, value):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=True)


_InlineListDumper.add_representer(list, _represent_inline_list)


def save_config(config: Dict[str, Any], path: str | Path) -> None:
    path = ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        yaml.dump(config, handle, Dumper=_InlineListDumper, sort_keys=False,
                  allow_unicode=True, width=120)


def save_json(value: Any, path: str | Path) -> None:
    path = ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def lightning_imports():
    """Support both the `lightning` and `pytorch_lightning` package names."""
    try:
        import lightning.pytorch as pl
        from lightning.pytorch import callbacks, loggers
    except ImportError:
        import pytorch_lightning as pl
        from pytorch_lightning import callbacks, loggers
    return pl, callbacks, loggers
