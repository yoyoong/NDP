from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(
    truth: np.ndarray,
    samples: np.ndarray,
    interval_level: float = 0.95,
    variance_floor: float = 1e-4,
) -> Dict[str, float]:
    """Metrics for samples shaped [num_samples, num_target_points]."""
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != len(truth):
        raise ValueError(f"Expected samples [S, {len(truth)}], got {samples.shape}")
    mean = samples.mean(axis=0)
    std = samples.std(axis=0, ddof=0)
    variance = np.maximum(std**2, variance_floor)
    alpha = (1.0 - interval_level) / 2.0
    lower = np.quantile(samples, alpha, axis=0)
    upper = np.quantile(samples, 1.0 - alpha, axis=0)
    nll = 0.5 * (np.log(2.0 * np.pi * variance) + (truth - mean) ** 2 / variance)
    return {
        "mae": float(mean_absolute_error(truth, mean)),
        "rmse": float(np.sqrt(mean_squared_error(truth, mean))),
        "r2": float(r2_score(truth, mean)) if len(truth) > 1 else float("nan"),
        "gaussian_nll": float(nll.mean()),
        "interval_coverage": float(np.mean((truth >= lower) & (truth <= upper))),
        "mean_interval_width": float(np.mean(upper - lower)),
        "mean_predictive_std": float(std.mean()),
    }

