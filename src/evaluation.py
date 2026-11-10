"""Shared, deterministic context protocol for validation and offline evaluation."""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .metrics import regression_metrics

DEFAULT_CONTEXT_PERCENTAGES = (0.0, 1.25, 2.5, 5.0, 10.0)


def stable_seed(seed: int, task_id: str, repeat: int) -> int:
    key = f"{seed}:{task_id}:{repeat}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def context_count(count: int, percentage: float, minimum: int) -> int:
    return min(max(minimum, round(count * percentage / 100)), count - 1) if percentage > 0 else 0


def move_task_to_device(task: Mapping[str, Any], device: torch.device) -> dict:
    return {
        key: ({name: value.to(device) for name, value in values.items()} if isinstance(values, dict)
              else values.to(device) if isinstance(values, torch.Tensor) else values)
        for key, values in task.items()
    }


@torch.no_grad()
def evaluate_task(model, task: Mapping[str, Any], percentages: Sequence[float], *,
                  repeats: int, num_samples: int, sampling_steps: int, eta: float,
                  seed: int, sample_batch_size: int | None = None,
                  interval_level: float = 0.95, variance_floor: float = 1e-4,
                  mean_only: bool = False, finetune: bool = False,
                  finetune_steps: int = 100, finetune_lr: float = 1e-3) -> list[dict]:
    """Each row describes ONE conditional distribution, never a repeat ensemble.

    Contexts are nested. All levels use the complement of the largest context
    as their identical target set, with identical diffusion seeds per repeat.
    """
    if repeats < 1 or num_samples < 1:
        raise ValueError("repeats and num_samples must be positive")
    if not 0 < interval_level < 1 or variance_floor <= 0:
        raise ValueError("Require 0 < interval_level < 1 and variance_floor > 0")
    percentages = list(map(float, percentages))
    if not percentages or len(set(percentages)) != len(percentages) or any(not 0 <= p < 100 for p in percentages):
        raise ValueError("Context percentages must be distinct values in [0, 100)")
    device = task["y"].device
    count = len(task["y"])
    sizes = [context_count(count, p, model.min_context) for p in percentages]
    if count - max(sizes) < 2:
        raise ValueError(f"Task {task['task_id']} needs at least two held-out targets for R2")
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    rows = []
    for repeat in range(repeats):
        task_seed = stable_seed(seed, str(task["task_id"]), repeat)
        permutation = np.random.default_rng(task_seed).permutation(count)
        target_indices = torch.as_tensor(permutation[max(sizes):], dtype=torch.long, device=device)
        truth = task["y"][target_indices, 0].detach().cpu().numpy()
        for percentage, size in zip(percentages, sizes):
            context_indices = torch.as_tensor(permutation[:size], dtype=torch.long, device=device)
            # Validation does not consume the training RNG, including on CUDA.
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(task_seed + 1)
                for gpu in devices:
                    torch.cuda.default_generators[gpu].manual_seed(task_seed + 1)
                if mean_only:
                    base_mean = model.predict_task_mean(
                        task, context_indices, target_indices, finetune=finetune,
                        finetune_steps=finetune_steps, finetune_lr=finetune_lr,
                    ).clamp(0, 1)
                    samples = base_mean.unsqueeze(0)
                else:
                    samples, base_mean = model.sample_task(
                        task, context_indices, target_indices, num_samples=num_samples,
                        sampling_steps=sampling_steps, eta=eta, sample_batch_size=sample_batch_size,
                        finetune=finetune, finetune_steps=finetune_steps, finetune_lr=finetune_lr,
                        return_base_mean=True,
                    )
            samples = samples.float().cpu().numpy().astype(np.float64)
            base_mean = base_mean.float().cpu().numpy().astype(np.float64)
            if not np.isfinite(samples).all():
                raise FloatingPointError(f"Non-finite samples for task {task['task_id']}, context={percentage}%")
            base_metrics = regression_metrics(truth, base_mean[None], interval_level, variance_floor)
            rows.append({
                "context_repeat": repeat, "context_percentage": percentage, "context_size": size,
                "target_points": len(target_indices), "context_indices": context_indices.cpu(),
                "target_indices": target_indices.cpu(), "truth": truth, "samples": samples,
                "base_mean": base_mean,
                **{f"base_{key}": base_metrics[key] for key in ("r2", "mae", "rmse")},
                "sample_boundary_fraction": float(((samples == 0) | (samples == 1)).mean()),
                **regression_metrics(truth, samples, interval_level, variance_floor),
            })
    return rows
