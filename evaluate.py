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
from src.utils import load_config, resolve_device, seed_everything

METRICS = ("r2", "mae", "rmse", "gaussian_nll", "interval_coverage", "mean_interval_width", "mean_predictive_std",
           "base_r2", "base_mae", "base_rmse")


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
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="True yield", ylabel="Sample mean")
            ax.set_title(f"{selected.task_label.iloc[0]}\nContext={percentage:g}% (K={int(scores.context_size.iloc[0])})", fontsize=8)
            ax.text(0.04, 0.96, f"Mean conditional R²={scores.r2.mean():.3f}\nMAE={scores.mae.mean():.3f}",
                    va="top", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "predicted_vs_true.png", dpi=160)
    plt.close(fig)
    summary = metrics.groupby("context_percentage", sort=False)[list(METRICS)].mean()
    for columns, ylabel, filename in (
        (["mae", "rmse"], "Error", "context_size_vs_error.png"),
        (["mean_predictive_std"], "Predictive standard deviation", "uncertainty_vs_context_size.png"),
    ):
        fig, ax = plt.subplots(figsize=(6, 4))
        for name in columns:
            ax.plot(summary.index, summary[name], "o-", label=name)
        ax.set(xlabel="Context (%)", ylabel=ylabel, xticks=percentages)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate R-DNP with optional model-side context adaptation")
    parser.add_argument("--config", default="configs/rdnp.yaml")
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
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Train joint or mean -> residual first.")
    seed_everything(int(config["seed"]))
    device = resolve_device("cpu" if args.cpu else settings.get("device", "auto"))
    model = NeuralDiffusionProcess.load_from_checkpoint(str(checkpoint), map_location=device).to(device).eval()
    if model.training_stage == "mean":
        raise ValueError("This checkpoint only trained the mean; train --stage residual before evaluating R-DNP samples")
    data = ReactionTaskDataModule(config)
    data.setup("test")
    for key, value in (("vocab_sizes", data.vocab_sizes), ("categorical_names", config["data"]["categorical_conditions"]),
                       ("continuous_dim", data.continuous_dim), ("rxnfp_dim", int(config["rxnfp"]["embedding_dim"]))):
        if model.hparams[key] != value:
            raise ValueError(f"Checkpoint {key} does not match the evaluation data; use its saved config.yaml")
    num_samples = args.num_samples if args.num_samples is not None else int(settings.get("num_samples", 50))
    sampling_steps = args.sampling_steps if args.sampling_steps is not None else int(settings.get("sampling_steps", model.diffusion.steps))
    repeats = int(settings.get("repeats", 5))
    interval = float(settings.get("interval_level", 0.95))
    variance_floor = float(settings.get("variance_floor", 1e-4))
    eta = float(model.hparams["diffusion_cfg"].get("ddim_eta", 0.0))
    percentages = model.validation_context_percentages
    output = Path(args.output_dir or config["paths"]["output_dir"])
    print(f"R-DNP checkpoint={checkpoint.resolve()}; stage={model.training_stage}; finetune={finetune}")
    if finetune:
        print(f"Model-side output-head adaptation: steps={finetune_steps}; lr={finetune_lr}; context labels only")
    print(f"Restored model: prediction_type={model.diffusion.prediction_type}; "
          f"context_y_scale={model.context_encoder.y_scale}")
    print(f"Context levels={percentages}; all levels enter the average R2, including 0%")
    predictions, contexts, metrics = [], [], []
    for original in data.tasks["test"]:
        task = move_task_to_device(original, device)
        rows = evaluate_task(
            model, task, percentages, repeats=repeats, num_samples=num_samples,
            sampling_steps=sampling_steps, eta=eta, seed=model.validation_seed,
            sample_batch_size=int(settings.get("sample_batch_size", num_samples)),
            interval_level=interval, variance_floor=variance_floor,
            finetune=finetune, finetune_steps=finetune_steps, finetune_lr=finetune_lr,
        )
        for row in rows:
            info = {"task_id": task["task_id"], "task_label": task["task_label"],
                    **{key: row[key] for key in ("context_repeat", "context_percentage", "context_size")}}
            samples, truth = row["samples"], row["truth"]
            mean, std = samples.mean(0), samples.std(0)
            alpha = (1 - interval) / 2
            lower, upper = np.quantile(samples, [alpha, 1 - alpha], axis=0)
            boundary = ((samples == 0) | (samples == 1)).mean(0)
            metrics.append({**info, "target_points": row["target_points"],
                            **{key: row[key] for key in METRICS}, "sample_boundary_fraction": float(boundary.mean())})
            for index, target in enumerate(row["target_indices"].tolist()):
                predictions.append({**info, "row_id": int(task["row_id"][target]),
                                    "condition": task["condition_labels"][target], "true_yield": float(truth[index]),
                                    "prediction_mean": float(mean[index]), "prediction_std": float(std[index]),
                                    "base_prediction_mean": float(row["base_mean"][index]),
                                    "lower": float(lower[index]), "upper": float(upper[index]),
                                    "sample_boundary_fraction": float(boundary[index])})
            for observed in row["context_indices"].tolist():
                contexts.append({**info, "row_id": int(task["row_id"][observed]),
                                 "condition": task["condition_labels"][observed],
                                 "observed_yield": float(task["y"][observed, 0])})
            print(f"{task['task_id']} repeat={row['context_repeat']} context={row['context_percentage']:g}% "
                  f"(K={row['context_size']}): R2={row['r2']:.4f} base_R2={row['base_r2']:.4f} "
                  f"MAE={row['mae']:.4f} RMSE={row['rmse']:.4f} boundary={row['sample_boundary_fraction']:.1%}")
    if not metrics:
        raise ValueError("No test tasks available for evaluation")
    per_task = pd.DataFrame(metrics)
    predictions = pd.DataFrame(predictions)
    summary = per_task.groupby("context_percentage", sort=False)[list(METRICS) + ["sample_boundary_fraction"]].mean().reset_index()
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
        "validation_context_percentages": percentages, "average_r2": average_r2,
        "aggregation": "macro mean over tasks, repeats and all context levels, including zero context",
        "fixed_targets": True, "finetune": finetune, "num_samples": num_samples, "repeats": repeats,
        "finetune_steps": finetune_steps, "finetune_lr": finetune_lr,
        "sampling_steps": sampling_steps, "eta": eta, "context_seed": model.validation_seed,
        "prediction_type": model.diffusion.prediction_type, "context_y_scale": model.context_encoder.y_scale,
        "training_task_shift_std": model.task_shift_std,
    }
    (output / "evaluation_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    _make_plots(predictions, per_task, output)
    print(summary.to_string(index=False))
    print(f"Average R2 (all context levels) = {average_r2:.6f}")
    print(f"Saved to {output.resolve()} (overwriting existing evaluation files)")


if __name__ == "__main__":
    main()
