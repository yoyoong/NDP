from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.bootstrap import configure_cuda_from_cli

configure_cuda_from_cli("evaluation")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ReactionTaskDataModule, resolve_dataset_config
from src.evaluation import evaluate_task, move_task_to_device
from src.model import NeuralDiffusionProcess
from src.metrics import regression_metrics, regression_metrics_from_summary
from src.utils import load_config, resolve_device, seed_everything

METRICS = ("r2", "mae", "rmse", "gaussian_nll", "interval_coverage", "mean_interval_width", "mean_predictive_std",
           "base_r2", "base_mae", "base_rmse")


def _aggregate_task_predictions(task, rows, interval_level, variance_floor):
    """Average available Context-repeat predictions by row ID before scoring.

    Pool their equally sized predictive sample sets to obtain one empirical
    mixture per target. Its mean is the average of the repeat means, and its
    spread includes both within-repeat variation and between-context variation.
    """
    by_percentage = {}
    for row in rows:
        by_percentage.setdefault(row["context_percentage"], []).append(row)
    row_ids = task["row_id"].detach().cpu().tolist()
    predictions, summary = [], []
    alpha = (1 - interval_level) / 2
    for percentage, repeats in by_percentage.items():
        points = {}
        for row in repeats:
            for column, target in enumerate(row["target_indices"].tolist()):
                point = points.setdefault(row_ids[target], {
                    "condition": task["condition_labels"][target], "truth": row["truth"][column],
                    "samples": [], "base_means": [],
                })
                point["samples"].append(row["samples"][:, column])
                point["base_means"].append(row["base_mean"][column])
        info = {"task_id": task["task_id"], "task_label": task["task_label"],
                "context_percentage": percentage, "context_size": repeats[0]["context_size"]}
        task_predictions = []
        for row_id, point in sorted(points.items()):
            samples = np.concatenate(point["samples"])
            lower, upper = np.quantile(samples, [alpha, 1 - alpha])
            task_predictions.append({
                **info, "row_id": row_id, "condition": point["condition"],
                "true_yield": float(point["truth"]), "n_repeats": len(point["samples"]),
                "prediction_mean": float(samples.mean()), "prediction_std": float(samples.std()),
                "base_prediction_mean": float(np.mean(point["base_means"])),
                "lower": float(lower), "upper": float(upper),
                "sample_boundary_fraction": float(((samples == 0) | (samples == 1)).mean()),
            })
        frame = pd.DataFrame(task_predictions)
        scores = regression_metrics_from_summary(
            frame.true_yield, frame.prediction_mean, frame.prediction_std,
            frame.lower, frame.upper, variance_floor,
        )
        base = regression_metrics(
            frame.true_yield, frame.base_prediction_mean.to_numpy()[None], interval_level, variance_floor,
        )
        summary.append({
            **info, "context_repeats": len(repeats), "target_points": len(frame), **scores,
            **{f"base_{key}": base[key] for key in ("r2", "mae", "rmse")},
            "sample_boundary_fraction": float(frame.sample_boundary_fraction.mean()),
        })
        predictions.extend(task_predictions)
    return predictions, summary


def _make_plots(predictions: pd.DataFrame, metrics: pd.DataFrame, output: Path):
    percentages = list(dict.fromkeys(metrics.context_percentage))
    tasks = list(dict.fromkeys(predictions.task_id))[:8]
    fig, axes = plt.subplots(len(tasks), len(percentages), squeeze=False,
                             figsize=(3.1 * len(percentages), 3.1 * len(tasks)))
    for row, task_id in enumerate(tasks):
        for column, percentage in enumerate(percentages):
            ax = axes[row, column]
            selected = predictions[(predictions.task_id == task_id) & (predictions.context_percentage == percentage)]
            scores = metrics[(metrics.task_id == task_id) & (metrics.context_percentage == percentage)]
            ax.scatter(selected.true_yield, selected.prediction_mean, s=5, alpha=0.4)
            ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="True yield", ylabel="Prediction mean")
            ax.set_title(f"{selected.task_label.iloc[0]}\nContext={percentage:g}% (K={int(scores.context_size.iloc[0])})", fontsize=8)
            ax.text(0.04, 0.96, f"R²={scores.r2.iloc[0]:.3f}\nMAE={scores.mae.iloc[0]:.3f}",
                    va="top", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "predicted_vs_true.png", dpi=160)
    plt.close(fig)
    for columns, ylabel, filename in (
        (["mae", "rmse"], "Error", "context_size_vs_error.png"),
        (["mean_predictive_std"], "Predictive standard deviation", "uncertainty_vs_context_size.png"),
    ):
        fig, ax = plt.subplots(figsize=(6, 4))
        for task_id, task_scores in metrics.groupby("task_id", sort=False):
            for name in columns:
                ax.plot(task_scores.context_percentage, task_scores[name], "o-", label=f"{task_id}: {name}")
        ax.set(xlabel="Context (%)", ylabel=ylabel, xticks=percentages)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate R-DNP with optional model-side context adaptation")
    parser.add_argument("--config", default="configs/rdnp_random.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--gpu")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    config = resolve_dataset_config(load_config(args.config))
    settings = config["evaluation"]
    finetune = settings.get("finetune", False)
    finetune_steps = settings.get("finetune_steps", 100)
    finetune_lr = settings.get("finetune_lr", 1e-3)
    checkpoint = Path(args.checkpoint or settings["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Train mean, joint or residual first.")
    seed_everything(int(config["seed"]))
    device = resolve_device("cpu" if args.cpu else settings.get("device", "auto"))
    model = NeuralDiffusionProcess.load_from_checkpoint(str(checkpoint), map_location=device).to(device).eval()
    mean_only = model.training_stage == "mean"
    feature_metadata = model.hparams.get("feature_metadata")
    data = ReactionTaskDataModule(
        config, allow_legacy_features=not feature_metadata or feature_metadata.get("cache_version") == 2,
    )
    data.setup("test")
    if not model.hparams.get("feature_metadata") and data.feature_cache_version >= 3:
        raise ValueError("Legacy checkpoints require their saved v2 task-core caches; retrain for full-reaction features")
    if model.hparams.get("feature_metadata") and model.hparams["feature_metadata"] != data.feature_metadata:
        raise ValueError("Checkpoint feature representation/settings do not match; use its saved config.yaml")
    for key, value in (("vocab_sizes", data.vocab_sizes), ("categorical_names", config["data"]["categorical_conditions"]),
                       ("continuous_dim", data.continuous_dim), ("rxnfp_dim", data.feature_dim)):
        if model.hparams[key] != value:
            raise ValueError(f"Checkpoint {key} does not match the evaluation data; use its saved config.yaml")
    num_samples = args.num_samples if args.num_samples is not None else int(settings.get("num_samples", 50))
    sampling_steps = args.sampling_steps if args.sampling_steps is not None else int(settings.get("sampling_steps", model.diffusion.steps))
    repeats = int(settings.get("repeats", 5))
    interval = float(settings.get("interval_level", 0.95))
    variance_floor = float(settings.get("variance_floor", 1e-4))
    eta = float(model.hparams["diffusion_cfg"].get("ddim_eta", 0.0))
    if mean_only:
        num_samples, sampling_steps, eta = 1, 0, 0.0
    # The split's context policy also applies to older checkpoints that saved
    # nonzero validation levels before random splits became context-free.
    percentages = model.validation_context_percentages if config["data"]["use_context"] else [0.0]
    output = Path(args.output_dir or config["paths"]["output_dir"])
    print(f"R-DNP checkpoint={checkpoint.resolve()}; stage={model.training_stage}; finetune={finetune}")
    if mean_only:
        print("Mean-only evaluation: R2 equals base_R2; diffusion is skipped. "
              "Spread after repeat aggregation reflects Context-selection variation; "
              "Gaussian NLL uses the configured variance floor when needed.")
    if finetune:
        print(f"Model-side output-head adaptation: steps={finetune_steps}; lr={finetune_lr}; context labels only")
    print(f"Restored model: prediction_type={model.diffusion.prediction_type}; "
          f"context_y_scale={model.context_encoder.y_scale}")
    print(f"Context levels={percentages}; average repeat predictions per task/condition before scoring")
    predictions, contexts, metrics, summaries = [], [], [], []
    for original in data.tasks["test"]:
        task = move_task_to_device(original, device)
        rows = evaluate_task(
            model, task, percentages, repeats=repeats, num_samples=num_samples,
            sampling_steps=sampling_steps, eta=eta, seed=model.validation_seed,
            sample_batch_size=int(settings.get("sample_batch_size", num_samples)),
            interval_level=interval, variance_floor=variance_floor,
            mean_only=mean_only,
            finetune=finetune, finetune_steps=finetune_steps, finetune_lr=finetune_lr,
        )
        for row in rows:
            info = {"task_id": task["task_id"], "task_label": task["task_label"],
                    **{key: row[key] for key in ("context_repeat", "context_percentage", "context_size")}}
            metrics.append({**info, "target_points": row["target_points"],
                            **{key: row[key] for key in METRICS}, "sample_boundary_fraction": row["sample_boundary_fraction"]})
            for observed in row["context_indices"].tolist():
                contexts.append({**info, "row_id": int(task["row_id"][observed]),
                                 "condition": task["condition_labels"][observed],
                                 "observed_yield": float(task["y"][observed, 0])})
            print(f"{task['task_id']} repeat={row['context_repeat']} context={row['context_percentage']:g}% "
                  f"(K={row['context_size']}): R2={row['r2']:.4f} base_R2={row['base_r2']:.4f} "
                  f"MAE={row['mae']:.4f} RMSE={row['rmse']:.4f} boundary={row['sample_boundary_fraction']:.1%}")
        task_predictions, task_summary = _aggregate_task_predictions(task, rows, interval, variance_floor)
        predictions.extend(task_predictions)
        summaries.extend(task_summary)
    if not metrics:
        raise ValueError("No test tasks available for evaluation")
    per_task = pd.DataFrame(metrics)
    predictions = pd.DataFrame(predictions)
    summary = pd.DataFrame(summaries)
    average_r2 = float(summary.r2.mean())
    output.mkdir(parents=True, exist_ok=True)
    per_task.to_csv(output / "metrics_by_task_context.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    context_columns = ["task_id", "task_label", "context_repeat", "context_percentage", "context_size", "row_id", "condition", "observed_yield"]
    pd.DataFrame(contexts, columns=context_columns).to_csv(output / "contexts.csv", index=False)
    summary.to_csv(output / "metrics_summary.csv", index=False)
    metadata = {
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "resolved_config": config, "training_stage": model.training_stage,
        "prediction_mode": "mean_only" if mean_only else "residual_diffusion",
        "predictive_uncertainty": not mean_only,
        "validation_context_percentages": percentages, "average_r2": average_r2,
        "aggregation": "average predictions over available Context repeats per task/context/row_id, then score per task/context",
        "uncertainty_aggregation": "empirical mixture of predictive samples over available Context repeats",
        "fixed_targets": True, "finetune": finetune, "num_samples": num_samples, "repeats": repeats,
        "finetune_steps": finetune_steps, "finetune_lr": finetune_lr,
        "sampling_steps": sampling_steps, "eta": eta, "context_seed": model.validation_seed,
        "prediction_type": model.diffusion.prediction_type, "context_y_scale": model.context_encoder.y_scale,
        "training_task_shift_std": model.task_shift_std,
    }
    (output / "evaluation_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    _make_plots(predictions, summary, output)
    for (task_id, task_label), task_summary in summary.groupby(["task_id", "task_label"], sort=False):
        print(f"\nTask: {task_id} | {task_label}")
        print(task_summary.drop(columns=["task_id", "task_label"]).to_string(index=False))
    print(f"Saved to {output.resolve()} (overwriting existing evaluation files)")


if __name__ == "__main__":
    main()
