from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, r2_score, recall_score, roc_auc_score, roc_curve

from src.bootstrap import configure_cuda_from_cli

CUDA_VISIBLE_DEVICES = configure_cuda_from_cli("evaluation")

import torch
import torch.nn.functional as F

from src.data import ReactionTaskDataModule, context_percentages as resolve_context_percentages, resolve_dataset_config
from src.metrics import regression_metrics
from src.model import NeuralDiffusionProcess
from src.utils import load_config, resolve_device, seed_everything
from typing import Any, Dict, List, Mapping


def move_task_to_device(task: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for key, value in task.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = {
                nested_key: nested_value.to(device) if torch.is_tensor(nested_value) else nested_value
                for nested_key, nested_value in value.items()
            }
        else:
            moved[key] = value
    return moved


def _stable_seed(base: int, task_id: str, repeat: int) -> int:
    digest = int(hashlib.sha1(task_id.encode("utf-8")).hexdigest()[:8], 16)
    return (base + digest + repeat * 1009) % (2**32)


def _safe_r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if truth.shape != prediction.shape:
        raise ValueError(
            f"R2 inputs must have the same shape, got {truth.shape} and {prediction.shape}"
        )
    return float(r2_score(truth, prediction)) if len(truth) > 1 else float("nan")


def _sample_in_chunks(
    model: NeuralDiffusionProcess,
    task: Dict[str, Any],
    context_indices: torch.Tensor,
    target_indices: torch.Tensor,
    num_samples: int,
    sample_batch_size: int,
    sampling_steps: int,
    eta: float,
) -> torch.Tensor:
    chunks = []
    for start in range(0, num_samples, sample_batch_size):
        count = min(sample_batch_size, num_samples - start)
        chunks.append(
            model.sample_task(
                task,
                context_indices=context_indices,
                target_indices=target_indices,
                num_samples=count,
                sampling_steps=sampling_steps,
                eta=eta,
            ).cpu()
        )
    return torch.cat(chunks, dim=0)


@contextmanager
def _finetuned_model(
    model: NeuralDiffusionProcess,
    task: Dict[str, Any],
    context_indices: torch.Tensor,
    n_steps: int = 100,
    lr: float = 1e-3,
):
    """Optional adaptation; generate the entire R-DNP distribution before restoring."""
    output_layer = model.mean_predictor.output
    orig_state = {k: v.detach().clone() for k, v in output_layer.state_dict().items()}
    parameters = list(model.mean_predictor.parameters())
    original_requires_grad = [parameter.requires_grad for parameter in parameters]

    with torch.no_grad():
        x = model._encode_task_x(task)
        y = task["y"]
        context = (
            model.context_encoder(
                x[context_indices].unsqueeze(0),
                model._to_diffusion_y(y[context_indices]).unsqueeze(0),
            )
            if context_indices.numel() > 0
            else None
        )

    for param in parameters:
        param.requires_grad = False
    for param in output_layer.parameters():
        param.requires_grad = True

    def frozen_features(x_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if model.mean_predictor.mode == "context_residual":
                return model.mean_predictor.prior_features(x_values.unsqueeze(0))
            features = model.mean_predictor.target_mlp(x_values.unsqueeze(0))
            features = model.mean_predictor.self_attention(features)
            if context is not None and context.size(1) > 0:
                attended, _ = model.mean_predictor.cross_attention(
                    features, context, context
                )
                features = features + attended
            return model.mean_predictor.norm(features)

    try:
        # K=0 has no supervision, so evaluating the pretrained output layer is
        # the only defined behavior. Optimizing an empty MSE produces NaN.
        with torch.enable_grad():
            if context_indices.numel() > 0 and n_steps > 0:
                optimizer = torch.optim.Adam(output_layer.parameters(), lr=lr)
                context_features = frozen_features(x[context_indices])
                context_y = model._to_diffusion_y(y[context_indices]).unsqueeze(0)
                for _ in range(n_steps):
                    optimizer.zero_grad()
                    prediction = output_layer(context_features)
                    loss = F.mse_loss(prediction, context_y)
                    loss.backward()
                    optimizer.step()
        yield model
    finally:
        output_layer.load_state_dict(orig_state)
        for parameter, requires_grad in zip(parameters, original_requires_grad):
            parameter.requires_grad = requires_grad


def _feasibility_metrics(
    true_yield: np.ndarray,
    prediction_mean: np.ndarray,
    yield_threshold: float,
) -> Dict[str, float | int]:
    true_feasible = (np.asarray(true_yield) >= yield_threshold).astype(np.int64)
    predicted_feasible = (np.asarray(prediction_mean) >= yield_threshold).astype(np.int64)
    auc = (
        float(roc_auc_score(true_feasible, prediction_mean))
        if np.unique(true_feasible).size == 2
        else float("nan")
    )
    return {
        "feasibility_auc_roc": auc,
        "feasibility_accuracy": float(accuracy_score(true_feasible, predicted_feasible)),
        "feasibility_precision": float(precision_score(true_feasible, predicted_feasible, zero_division=0)),
        "feasibility_recall": float(recall_score(true_feasible, predicted_feasible, zero_division=0)),
        "feasibility_f1": float(f1_score(true_feasible, predicted_feasible, zero_division=0)),
        "feasible_points": int(true_feasible.sum()),
        "infeasible_points": int((1 - true_feasible).sum()),
    }


def _aggregate_metrics(
    predictions: pd.DataFrame,
    level: float,
    variance_floor: float,
    feasibility_yield_threshold: float,
    pooled_tasks: bool = False,
) -> pd.DataFrame:
    rows = []
    group_columns = (
        ["context_percentage"]
        if pooled_tasks
        else ["task_id", "task_label", "context_percentage"]
    )
    for key, group in predictions.groupby(group_columns, sort=True):
        if pooled_tasks:
            context_percentage = float(key[0] if isinstance(key, tuple) else key)
            task_id = "__ALL_TASKS__"
            task_label = "All test tasks"
        else:
            task_id, task_label, context_percentage = key
        error = group["prediction_mean"].to_numpy() - group["true_yield"].to_numpy()
        variance = np.maximum(group["prediction_std"].to_numpy() ** 2, variance_floor)
        nll = 0.5 * (np.log(2.0 * np.pi * variance) + error**2 / variance)
        context_sizes = group["context_size"].to_numpy()
        feasibility = _feasibility_metrics(
            group["true_yield"].to_numpy(),
            group["prediction_mean"].to_numpy(),
            feasibility_yield_threshold,
        )
        rows.append(
            {
                "task_id": task_id,
                "task_label": task_label,
                "evaluation_scope": "all_tasks" if pooled_tasks else "single_task",
                "task_count": int(group["task_id"].nunique()),
                "context_percentage": float(context_percentage),
                "context_size": float(context_sizes.mean()),
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "r2": _safe_r2(group["true_yield"], group["prediction_mean"]),
                "gaussian_nll": float(nll.mean()),
                "interval_coverage": float(
                    ((group["true_yield"] >= group["lower"]) & (group["true_yield"] <= group["upper"])).mean()
                ),
                "mean_interval_width": float((group["upper"] - group["lower"]).mean()),
                "mean_predictive_std": float(group["prediction_std"].mean()),
                "target_points": int(len(group)),
                "interval_level": level,
                **({
                    "base_mae": float(np.abs(group["base_prediction_mean"] - group["true_yield"]).mean()),
                    "base_rmse": float(np.sqrt(np.mean((group["base_prediction_mean"] - group["true_yield"]) ** 2))),
                    "base_r2": _safe_r2(group["true_yield"], group["base_prediction_mean"]),
                    "sample_boundary_fraction": float(group["sample_boundary_fraction"].mean()),
                } if "base_prediction_mean" in group else {}),
                "feasibility_yield_threshold": feasibility_yield_threshold,
                **feasibility,
            }
        )
    return pd.DataFrame(rows)


def _make_pooled_task_plots(
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    output: Path,
    feasibility_yield_threshold: float,
) -> None:
    """Render all tasks together without allocating one subplot per task."""
    # This file belongs to the small-dataset faceted mode. Remove a stale copy
    # left by an earlier evaluation in the same output directory.
    stale_example = output / "example_task_landscape.png"
    if stale_example.exists():
        stale_example.unlink()

    percentages = sorted(predictions["context_percentage"].unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(percentages)))
    columns = min(3, len(percentages))
    rows = int(np.ceil(len(percentages) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.0 * columns, 4.5 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, percentage in zip(axes.flat, percentages):
        group = predictions[predictions["context_percentage"] == percentage]
        metric = summary[summary["context_percentage"] == percentage].iloc[0]
        ax.hexbin(
            group["true_yield"],
            group["prediction_mean"],
            gridsize=45,
            extent=(0.0, 1.0, 0.0, 1.0),
            mincnt=1,
            cmap="viridis",
        )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.text(
            0.04,
            0.96,
            f"R² = {metric['r2']:.3f}\nMAE = {metric['mae']:.3f}\n"
            f"RMSE = {metric['rmse']:.3f}\nn = {len(group):,}\n"
            f"tasks = {group['task_id'].nunique():,}",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
        )
        ax.set_title(
            f"Context {percentage:g}% (mean K={group['context_size'].mean():.1f})"
        )
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("True yield")
        ax.set_ylabel("Predicted mean yield")
    for ax in axes.flat[len(percentages):]:
        ax.set_visible(False)
    fig.suptitle("Predicted vs. true yield pooled across all test tasks", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "predicted_vs_true.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for percentage, color in zip(percentages, colors):
        group = predictions[predictions["context_percentage"] == percentage]
        truth = group["true_yield"].to_numpy()
        score = group["prediction_mean"].to_numpy()
        true_feasible = (truth >= feasibility_yield_threshold).astype(np.int64)
        if np.unique(true_feasible).size != 2:
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(true_feasible, score)
        auc = roc_auc_score(true_feasible, score)
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            linewidth=2,
            label=f"context={percentage:g}% (AUC={auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
        title=(
            "Reaction feasibility ROC pooled across all test tasks\n"
            f"yield threshold = {100.0 * feasibility_yield_threshold:g}%"
        ),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "feasibility_roc_auc.png", dpi=220)
    plt.close(fig)

    ordered = summary.sort_values("context_percentage")
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    ax.plot(ordered["context_percentage"], ordered["mae"], "o-", label="MAE")
    ax.plot(ordered["context_percentage"], ordered["rmse"], "s--", label="RMSE")
    ax.set(
        xlabel="Context observations (% of task)",
        ylabel="Error pooled across all test tasks",
        xticks=percentages,
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "context_size_vs_error.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    ax.plot(
        ordered["context_percentage"],
        ordered["mean_predictive_std"],
        "o-",
    )
    ax.set(
        xlabel="Context observations (% of task)",
        ylabel="Mean predictive standard deviation",
        xticks=percentages,
    )
    fig.tight_layout()
    fig.savefig(output / "uncertainty_vs_context_size.png", dpi=220)
    plt.close(fig)


def _make_plots(
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    output: Path,
    feasibility_yield_threshold: float,
    pooled_tasks: bool = False,
) -> None:
    if pooled_tasks:
        _make_pooled_task_plots(
            predictions, summary, output, feasibility_yield_threshold
        )
        return

    percentages = sorted(predictions["context_percentage"].unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(percentages)))

    # Keep every task/context-size combination separate. A panel pools all
    # context repeats for that exact combination, and its metrics are therefore
    # computed from precisely the points shown in the panel.
    task_rows = (
        predictions[["task_id", "task_label"]]
        .drop_duplicates()
        .sort_values(["task_label", "task_id"])
        .itertuples(index=False, name=None)
    )
    tasks = list(task_rows)
    fig, axes = plt.subplots(
        len(tasks),
        len(percentages),
        figsize=(4.2 * len(percentages), 4.0 * len(tasks)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row, (task_id, task_label) in enumerate(tasks):
        for column, (percentage, color) in enumerate(zip(percentages, colors)):
            ax = axes[row, column]
            group = predictions[
                (predictions["task_id"] == task_id)
                & (predictions["context_percentage"] == percentage)
            ]
            if group.empty:
                ax.set_visible(False)
                continue

            truth = group["true_yield"].to_numpy()
            predicted = group["prediction_mean"].to_numpy()
            error = predicted - truth
            mae = float(np.abs(error).mean())
            rmse = float(np.sqrt(np.mean(error**2)))
            r2 = _safe_r2(truth, predicted)
            repeats = int(group["context_repeat"].nunique())
            context_size = int(group["context_size"].iloc[0])

            ax.scatter(truth, predicted, s=9, alpha=0.30, color=color, edgecolors="none")
            ax.plot([0, 1], [0, 1], "k--", linewidth=1)
            ax.set_title(
                f"{task_label}\n{task_id} | context={percentage:g}% (K={context_size})",
                fontsize=10,
            )
            ax.text(
                0.04,
                0.96,
                f"R² = {r2:.3f}\nMAE = {mae:.3f}\nRMSE = {rmse:.3f}\nn = {len(group):,} ({repeats} repeats)",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.75"},
            )
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_aspect("equal", adjustable="box")
            if row == len(tasks) - 1:
                ax.set_xlabel("True yield")
            if column == 0:
                ax.set_ylabel("Predicted mean yield")

    fig.suptitle("Predicted vs. true yield by unseen substrate task and context percentage", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "predicted_vs_true.png", dpi=220)
    plt.close(fig)


    fig, axes = plt.subplots(
        len(tasks),
        len(percentages),
        figsize=(4.2 * len(percentages), 4.0 * len(tasks)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row, (task_id, task_label) in enumerate(tasks):
        for column, (percentage, color) in enumerate(zip(percentages, colors)):
            ax = axes[row, column]
            group = predictions[
                (predictions["task_id"] == task_id)
                & (predictions["context_percentage"] == percentage)
            ]
            if group.empty:
                ax.set_visible(False)
                continue

            truth = group["true_yield"].to_numpy()
            score = group["prediction_mean"].to_numpy()
            true_feasible = (truth >= feasibility_yield_threshold).astype(np.int64)
            metrics = _feasibility_metrics(truth, score, feasibility_yield_threshold)
            if np.unique(true_feasible).size == 2:
                false_positive_rate, true_positive_rate, _ = roc_curve(true_feasible, score)
                ax.plot(false_positive_rate, true_positive_rate, color=color, linewidth=2)
                auc_text = f"{metrics['feasibility_auc_roc']:.3f}"
            else:
                auc_text = "N/A"
                ax.text(
                    0.5,
                    0.5,
                    "ROC undefined:\nonly one true class",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="0.35",
                )
            ax.plot([0, 1], [0, 1], "k--", linewidth=1)
            context_size = int(group["context_size"].iloc[0])
            ax.set_title(
                f"{task_label}\n{task_id} | context={percentage:g}% (K={context_size})",
                fontsize=10,
            )
            ax.text(
                0.97,
                0.03,
                f"AUC = {auc_text}\n"
                f"Accuracy = {metrics['feasibility_accuracy']:.3f}\n"
                f"Precision = {metrics['feasibility_precision']:.3f}\n"
                f"Recall = {metrics['feasibility_recall']:.3f}\n"
                f"F1 = {metrics['feasibility_f1']:.3f}\n"
                f"Feasible = {metrics['feasible_points']}/{len(group)}",
                transform=ax.transAxes,
                va="bottom",
                ha="right",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.75"},
            )
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_aspect("equal", adjustable="box")
            if row == len(tasks) - 1:
                ax.set_xlabel("False positive rate")
            if column == 0:
                ax.set_ylabel("True positive rate")

    fig.suptitle(
        f"Reaction feasibility ROC by task and context "
        f"(yield threshold = {100.0 * feasibility_yield_threshold:g}%)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "feasibility_roc_auc.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    for (task_id, task_label), group in summary.groupby(["task_id", "task_label"], sort=True):
        group = group.sort_values("context_percentage")
        label = f"{task_label} ({task_id})"
        ax.plot(group["context_percentage"], group["mae"], "o-", label=f"{label} MAE")
        ax.plot(group["context_percentage"], group["rmse"], "s--", label=f"{label} RMSE")
    ax.set(xlabel="Context observations (% of task)", ylabel="Error", xticks=percentages)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "context_size_vs_error.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    for (task_id, task_label), group in summary.groupby(["task_id", "task_label"], sort=True):
        group = group.sort_values("context_percentage")
        ax.plot(
            group["context_percentage"],
            group["mean_predictive_std"],
            "o-",
            label=f"{task_label} ({task_id})",
        )
    ax.set(
        xlabel="Context observations (% of task)",
        ylabel="Mean predictive standard deviation",
        xticks=percentages,
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "uncertainty_vs_context_size.png", dpi=220)
    plt.close(fig)

    selected_task = sorted(predictions["task_id"].unique())[0]
    selected = predictions[predictions["task_id"] == selected_task]
    # Show one conditional distribution per condition in the example landscape.
    selected = selected[selected["context_repeat"] == selected["context_repeat"].min()]
    fig, axes = plt.subplots(
        len(percentages), 1, figsize=(10, 2.5 * len(percentages)), sharex=False, squeeze=False
    )
    for ax, percentage, color in zip(axes[:, 0], percentages, colors):
        group = (
            selected[selected["context_percentage"] == percentage]
            .sort_values("row_id")
            .reset_index(drop=True)
        )
        context_size = int(group["context_size"].iloc[0])
        x = np.arange(len(group))
        ax.plot(x, group["true_yield"], color="black", linewidth=1.0, label="true")
        ax.plot(x, group["prediction_mean"], color=color, linewidth=1.0, label="predicted")
        ax.fill_between(x, group["lower"], group["upper"], color=color, alpha=0.25, label="prediction interval")
        ax.set_ylabel(f"Yield\n{percentage:g}% (K={context_size})")
        ax.set_ylim(-0.03, 1.03)
    axes[0, 0].legend(ncol=3, frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("Held-out conditions (ordered by source row)")
    fig.suptitle(str(selected.iloc[0]["task_label"]))
    fig.tight_layout()
    fig.savefig(output / "example_task_landscape.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate complete R-DNP samples without fine-tuning by default")
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sampling-steps", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--gpu", default=None, help="Physical GPU id(s), e.g. 0 or 0,1")
    parser.add_argument("--finetune", action="store_true", help="Enable few-shot fine-tuning of mean_predictor on context points")
    parser.add_argument("--finetune-steps", type=int, default=100, help="Few-shot fine-tuning steps")
    parser.add_argument("--finetune-lr", type=float, default=1e-3, help="Few-shot fine-tuning learning rate")
    parser.add_argument("--fixed-targets", action="store_true",
                        help="Score identical held-out targets and use one full query grid at all context levels")
    args = parser.parse_args()

    config = resolve_dataset_config(load_config(args.config))
    evaluation = config["evaluation"]
    checkpoint = Path(args.checkpoint or evaluation["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. This config's training output is "
            f"{config['paths']['checkpoint_dir']}; configured checkpoint: {evaluation['checkpoint']}"
        )
    seed_everything(int(config["seed"]))
    device = resolve_device("cpu" if args.cpu else evaluation.get("device", "auto"))

    data = ReactionTaskDataModule(config)
    data.setup("test")
    model = NeuralDiffusionProcess.load_from_checkpoint(str(checkpoint), map_location=device)
    model.to(device).eval()
    print(f"[evaluation] checkpoint={checkpoint.resolve()}, stage={model.training_stage}, "
          f"prediction_type={model.diffusion.prediction_type}, residual_scale={model.residual_scale}")

    num_samples = args.num_samples if args.num_samples is not None else int(evaluation["num_samples"])
    sampling_steps = args.sampling_steps if args.sampling_steps is not None else int(evaluation["sampling_steps"])
    sample_batch_size = int(evaluation.get("sample_batch_size", num_samples))
    repeats = int(evaluation.get("repeats", 1))
    interval_level = float(evaluation.get("interval_level", 0.95))
    variance_floor = float(evaluation.get("variance_floor", 1e-4))
    if min(num_samples, sample_batch_size, sampling_steps, repeats) < 1:
        raise ValueError("Sample counts, sampling steps and repeats must be positive")
    if not 0.0 < interval_level < 1.0 or variance_floor <= 0.0:
        raise ValueError("interval_level must be in (0, 1) and variance_floor must be positive")
    feasibility_yield_threshold = float(evaluation.get("feasibility_yield_threshold", 0.20))
    if not 0.0 <= feasibility_yield_threshold <= 1.0:
        raise ValueError("evaluation.feasibility_yield_threshold must be in [0, 1]")
    eta = float(config["diffusion"].get("ddim_eta", 1.0))
    fixed_targets = bool(args.fixed_targets or evaluation.get("fixed_targets", False))
    alpha = (1.0 - interval_level) / 2.0
    output = Path(args.output_dir or config["paths"]["output_dir"])
    default_output = Path(config["paths"]["experiment_dir"]) / "evaluation" / config.get("training", {}).get("stage", "joint")
    if args.output_dir is None and output == default_output:
        output = default_output.parent / model.training_stage
    config["paths"]["output_dir"] = str(output.resolve())

    use_context = bool(config["data"].get("use_context", True))
    context_percentages = resolve_context_percentages(config, "evaluation")
    if not use_context:
        if args.finetune:
            raise ValueError(
                "--finetune requires context observations, but context is disabled "
                f"for dataset {config['data']['dataset']!r}"
            )
        print("[evaluation] context disabled: evaluating only K=0")
    pooled_tasks = bool(config["data"].get("pooled_task_evaluation", False))
    test_task_count = len(data.tasks["test"])
    if pooled_tasks:
        print(
            f"[evaluation] pooled mode: {test_task_count:,} test tasks will be "
            "combined by context percentage"
        )

    if args.finetune:
        print(f"[finetune] enabled: steps={args.finetune_steps}, lr={args.finetune_lr}")
    else:
        print("[evaluation] R-DNP: context-conditioned residual generation, no gradient updates")

    prediction_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    context_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for task_number, original_task in enumerate(data.tasks["test"], start=1):
            task = move_task_to_device(original_task, device)
            count = len(task["y"])
            for repeat in range(repeats):
                rng = np.random.default_rng(_stable_seed(int(config["seed"]), task["task_id"], repeat))
                permutation = rng.permutation(count)
                max_context_size = min(round(count * max(context_percentages) / 100), count - 1)
                fixed_target_np = permutation[max_context_size:]
                for context_percentage in context_percentages:
                    context_size = min(int(round(count * context_percentage / 100.0)), count - 1)
                    context_np = permutation[:context_size]
                    target_np = fixed_target_np if fixed_targets else permutation[context_size:]
                    context_indices = torch.as_tensor(context_np, dtype=torch.long, device=device)
                    target_indices = torch.as_tensor(target_np, dtype=torch.long, device=device)
                    query_indices = torch.arange(count, device=device) if fixed_targets else target_indices
                    adaptation = (
                        _finetuned_model(
                            model, task, context_indices,
                            n_steps=args.finetune_steps, lr=args.finetune_lr,
                        ) if args.finetune else nullcontext(model)
                    )
                    with adaptation:
                        # Common random numbers when comparing context sizes.
                        random_scope = (torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else [])
                                        if fixed_targets else nullcontext())
                        with random_scope:
                            if fixed_targets:
                                torch.manual_seed(_stable_seed(int(config["seed"]) + 123456, task["task_id"], repeat))
                            base_mean = model.predict_task_mean(task, context_indices, query_indices).cpu().numpy()
                            samples_tensor = _sample_in_chunks(
                                model, task, context_indices, query_indices,
                                num_samples, sample_batch_size, sampling_steps, eta,
                            )
                        if fixed_targets:
                            base_mean = base_mean[target_np]
                            samples_tensor = samples_tensor[:, target_np]
                    samples = samples_tensor.numpy().astype(np.float64)
                    truth = task["y"][target_indices, 0].cpu().numpy().reshape(-1)
                    mean = samples.mean(axis=0).reshape(-1)
                    std = samples.std(axis=0)
                    lower = np.quantile(samples, alpha, axis=0)
                    upper = np.quantile(samples, 1.0 - alpha, axis=0)
                    point_metrics = regression_metrics(truth, samples, interval_level, variance_floor)
                    base_metrics = regression_metrics(truth, base_mean[None], interval_level, variance_floor)
                    boundary_fraction = ((samples == 0.0) | (samples == 1.0)).mean(axis=0)
                    point_metrics.update({f"base_{key}": base_metrics[key] for key in ("mae", "rmse", "r2")})
                    point_metrics["sample_boundary_fraction"] = float(boundary_fraction.mean())
                    point_metrics["feasibility_yield_threshold"] = feasibility_yield_threshold
                    point_metrics.update(_feasibility_metrics(truth, mean, feasibility_yield_threshold))
                    metric_rows.append(
                        {
                            "task_id": task["task_id"],
                            "task_label": task["task_label"],
                            "context_repeat": repeat,
                            "context_percentage": context_percentage,
                            "context_size": context_size,
                            "target_points": len(target_np),
                            **point_metrics,
                        }
                    )
                    for local, task_index in enumerate(target_np):
                        prediction_rows.append(
                            {
                                "task_id": task["task_id"],
                                "task_label": task["task_label"],
                                "context_repeat": repeat,
                                "context_percentage": context_percentage,
                                "context_size": context_size,
                                "row_id": int(task["row_id"][task_index].item()),
                                "condition": task["condition_labels"][task_index],
                                "true_yield": float(truth[local]),
                                "prediction_mean": float(mean[local]),
                                "base_prediction_mean": float(base_mean[local]),
                                "sample_boundary_fraction": float(boundary_fraction[local]),
                                "prediction_std": float(std[local]),
                                "lower": float(lower[local]),
                                "upper": float(upper[local]),
                            }
                        )
                    for task_index in context_np:
                        context_rows.append(
                            {
                                "task_id": task["task_id"],
                                "task_label": task["task_label"],
                                "context_repeat": repeat,
                                "context_percentage": context_percentage,
                                "context_size": context_size,
                                "row_id": int(task["row_id"][task_index].item()),
                                "condition": task["condition_labels"][task_index],
                                "observed_yield": float(task["y"][task_index, 0].item()),
                            }
                        )
                    if not pooled_tasks:
                        print(
                            f"{task['task_id']} repeat={repeat} "
                            f"context={context_percentage:g}% (K={context_size}): "
                            f"R2={point_metrics['r2']:.4f} "
                            f"MAE={point_metrics['mae']:.4f} "
                            f"RMSE={point_metrics['rmse']:.4f}"
                        )
            if pooled_tasks and (task_number % 100 == 0 or task_number == test_task_count):
                print(
                    f"[evaluation] processed {task_number:,}/{test_task_count:,} test tasks"
                )

    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "training_stage": model.training_stage,
        "mean_mode": model.mean_predictor.mode,
        "prediction_type": model.diffusion.prediction_type,
        "residual_scale": model.residual_scale,
        "config": str(Path(args.config).resolve()),
        "resolved_config": config,
        "finetune": args.finetune,
        "fixed_targets": fixed_targets,
        "num_samples": num_samples,
        "sampling_steps": sampling_steps,
        "eta": eta,
        "repeats": repeats,
    }
    (output / "evaluation_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions = pd.DataFrame(prediction_rows)
    # Each repeat conditions on a different context set. Keep its distribution
    # intact: averaging standard deviations/quantiles does not define a mixture.
    per_task = pd.DataFrame(metric_rows)
    contexts = pd.DataFrame(
        context_rows,
        columns=[
            "task_id",
            "task_label",
            "context_repeat",
            "context_percentage",
            "context_size",
            "row_id",
            "condition",
            "observed_yield",
        ],
    )
    summary = _aggregate_metrics(
        predictions,
        interval_level,
        variance_floor,
        feasibility_yield_threshold,
        pooled_tasks=pooled_tasks,
    )
    predictions.to_csv(output / "predictions.csv", index=False)
    contexts.to_csv(output / "contexts.csv", index=False)
    per_task.to_csv(output / "metrics_by_task_context.csv", index=False)
    summary.to_csv(output / "metrics_summary.csv", index=False)
    _make_plots(
        predictions,
        summary,
        output,
        feasibility_yield_threshold,
        pooled_tasks=pooled_tasks,
    )
    print("\n", summary.to_string(index=False))
    print(f"Saved evaluation outputs to {output}")


if __name__ == "__main__":
    main()
