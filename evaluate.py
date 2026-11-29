"""Evaluate direct diffusion with repeat aggregation and diagnostic plots."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from src.util.bootstrap import configure_cuda_from_cli
configure_cuda_from_cli("evaluation", "configs/ndp_yield_random.yaml")

import torch
import pandas as pd

from src.workflow import load_run, local_path, evaluate
from src.metrics.regression import regression_metrics_from_summary
from src.metrics.reporting import METRICS, make_plots
from src.models.adaptation import finetune_options
from src.util.utils import seed_everything, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--repeats", type=int, help="Number of Context draws to average before scoring")
    parser.add_argument("--finetune", action=argparse.BooleanOptionalAction, default=None,
                        help="Adapt a temporary yield head using only observed Context")
    parser.add_argument("--finetune-steps", type=int)
    parser.add_argument("--finetune-lr", type=float)
    parser.add_argument("--finetune-prior-strength", type=float)
    parser.add_argument("--finetune-objective", choices=["trajectory", "prediction", "denoising"])
    parser.add_argument("--gpu")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    config, data, model = load_run(args.config, args.checkpoint, device)
    for key in ("finetune", "finetune_steps", "finetune_lr", "finetune_prior_strength",
                "finetune_objective", "repeats", "num_samples", "sampling_steps"):
        value = getattr(args, key)
        if value is not None:
            config["evaluation"][key] = value
    settings = config["evaluation"]
    if not config["data"].get("use_context", True):
        settings["finetune"] = False
    adaptation = finetune_options(settings, model=model)
    checkpoint = Path(args.checkpoint or settings["checkpoint"])
    print(f"NDP checkpoint={checkpoint.resolve()}; mode={model.mode}")
    print("Context finetuning:", adaptation)
    print(f"Context levels={model.validation_context_percentages}; repeats={settings.get('repeats', 1)}; "
          "average repeat predictions per task/condition before scoring")
    seed_everything(int(config["seed"]))
    predictions, summary, per_task, contexts = evaluate(
        model, data.tasks[args.split], config, split=args.split, return_details=True, verbose=True,
    )
    output = local_path(args.output_dir or config["paths"]["output_dir"])
    if "run_version" not in config["paths"] or args.split != "test":
        output = output / args.split

    def artifact(name):
        return output / name

    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(artifact("predictions.csv"), index=False)
    contexts.to_csv(artifact("contexts.csv"), index=False)
    per_task.to_csv(artifact("metrics_by_task_context.csv"), index=False)
    summary.to_csv(artifact("metrics_summary.csv"), index=False)
    # Compatibility files use the same aggregated scoring as metrics_summary.
    summary.to_csv(artifact("metrics.csv"), index=False)
    mean = summary[list(METRICS)].mean().to_dict()
    pooled_by_context = {}
    for percentage, level in predictions.groupby("context_percentage", sort=False):
        pooled_by_context[str(percentage)] = regression_metrics_from_summary(
            level.true_yield, level.prediction_mean, level.prediction_std,
            level.lower, level.upper, float(settings.get("variance_floor", 1e-4)),
        )
    pooled = next(iter(pooled_by_context.values())) if len(pooled_by_context) == 1 else None
    split_info = data.summary()
    metadata = {
        "mode": model.mode, "prediction": "direct_y_diffusion_sample_mean", "split": args.split,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "mean_metrics": mean, "average_r2": mean["r2"],
        "per_repeat_mean_metrics": per_task[list(METRICS)].mean().to_dict(),
        "pooled_metrics": pooled, "pooled_metrics_by_context": pooled_by_context,
        "aggregation": "average predictions over available Context repeats per task/context/row_id, "
                       "then score per task/context",
        "uncertainty_aggregation": "empirical mixture of predictive samples over available Context repeats",
        "fixed_targets": True,
        "fixed_targets_scope": "across Context levels within each repeat; may differ across repeats",
        "validation_context_percentages": model.validation_context_percentages,
        "repeats": int(settings.get("repeats", 1)), "num_samples": int(settings.get("num_samples", 32)),
        "sampling_steps": int(settings.get("sampling_steps", 20)), "eta": 0,
        "context_seed": int(config["seed"]) + 10000,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "interval_level": float(settings.get("interval_level", .95)),
        "variance_floor": float(settings.get("variance_floor", 1e-4)),
        "config": config, "resolved_config": config,
        "prediction_mode": "direct_y_diffusion" if model.mode == "yield" else "joint_xy_diffusion_forward_y",
        "prediction_type": model.diffusion.prediction_type, "predictive_uncertainty": True,
        **adaptation,
        "context_adaptation": {**adaptation, "scope": f"diffusion_yield_output_{model.denoiser.yield_head_type}"},
        "data_split": {key: split_info[key] for key in (
            "validation_source", "validation_sampling_unit", "train_validation_overlap_rows",
            "train_test_overlap_rows", "validation_test_overlap_rows",
        )},
    }
    save_json(metadata, artifact("evaluation_metadata.json"))
    save_json(metadata, artifact("metrics.json"))
    make_plots(predictions, summary, output)
    for (task_id, task_label), task_summary in summary.groupby(["task_id", "task_label"], sort=False):
        print(f"\nTask: {task_id} | {task_label}")
        print(task_summary.drop(columns=["task_id", "task_label"]).to_string(index=False))
    print(f"\nAverage task/context R2 after repeat aggregation: {mean['r2']:.4f}")
    print("Pooled metrics by Context:")
    print(pd.DataFrame.from_dict(pooled_by_context, orient="index").rename_axis("context_percentage").to_string())
    print(f"Saved to {output.resolve()} (overwriting matching evaluation files)")


if __name__ == "__main__":
    main()
