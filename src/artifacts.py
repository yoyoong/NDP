"""Flat filenames shared by training and evaluation."""
from pathlib import Path


def versioned_name(name: str, version: str = "") -> str:
    path = Path(name)
    return f"{path.stem}-{version}{path.suffix}" if version else name


TRAINING_NAMES = {
    "best.ckpt": "best.ckpt", "last.ckpt": "last.ckpt",
    "curves.csv": "training_curves.csv", "result.json": "training_result.json",
}
EVALUATION_NAMES = (
    "evaluation_metadata.json", "contexts.csv", "predictions.csv", "metrics_by_task_context.csv",
    "metrics_summary.csv", "predicted_vs_true.png", "context_size_vs_error.png",
    "uncertainty_vs_context_size.png",
)


def training_names(version: str = "") -> dict[str, str]:
    return {key: versioned_name(value, version) for key, value in TRAINING_NAMES.items()}
