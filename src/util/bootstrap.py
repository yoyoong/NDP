"""Process bootstrap helpers that must run before importing PyTorch."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import yaml


def configure_cuda_from_cli(section: str, default_config: str = "configs/ndp_yield_random.yaml", *,
                            argv=None) -> Optional[str]:
    """Restrict CUDA visibility before PyTorch performs its lazy device checks.

    CLI flags take precedence. An existing scheduler-provided
    ``CUDA_VISIBLE_DEVICES`` takes precedence over the YAML default.
    """
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=default_config)
    bootstrap.add_argument("--gpu", default=None)
    bootstrap.add_argument("--cpu", action="store_true")
    args, _ = bootstrap.parse_known_args(argv)

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    elif "CUDA_VISIBLE_DEVICES" not in os.environ:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as handle:
                config = yaml.safe_load(handle) or {}
            configured = config.get(section, {}).get("cuda_visible_devices")
            if configured is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(configured)
    return os.environ.get("CUDA_VISIBLE_DEVICES")

