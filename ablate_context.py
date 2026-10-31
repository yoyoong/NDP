"""Matched mean-stage ablations; selection uses validation tasks only.

Example: python ablate_context.py --config configs/rdnp.yaml --gpu 6 \
    --baseline-checkpoint checkpoints/rdnp/best-v2.ckpt --epochs 100 --seeds 42 43
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from src.bootstrap import configure_cuda_from_cli

configure_cuda_from_cli("training")

import numpy as np
import pandas as pd
import torch

from evaluate import _stable_seed, move_task_to_device
from src.data import ReactionTaskDataModule, resolve_dataset_config
from src.model import NeuralDiffusionProcess
from src.utils import lightning_imports, load_config, seed_everything


VARIANTS = {
    "legacy": {},
    "heldout": {"mean_loss_on_unobserved": True},
    "disjoint": {"mean_loss_on_unobserved": True, "include_context_in_target": False},
    "pointwise": {"mean_loss_on_unobserved": True, "mean_target_self_attention": False},
    "scaled_y": {"mean_loss_on_unobserved": True, "mean_target_self_attention": False, "context_y_scale": 10.0},
    "global_adapter": {"mean_loss_on_unobserved": True, "mean_target_self_attention": False,
                       "mean_mode": "context_residual", "adapter_local": False, "prior_loss_weight": 0.1},
    "residual_adapter": {"mean_loss_on_unobserved": True, "mean_target_self_attention": False,
                         "mean_mode": "context_residual", "adapter_local": True, "prior_loss_weight": 0.1},
    "augmented_adapter": {"mean_loss_on_unobserved": True, "mean_target_self_attention": False,
                          "mean_mode": "context_residual", "adapter_local": True, "prior_loss_weight": 0.1,
                          "task_shift_std": 0.1, "task_scale_std": 0.15},
    "pointwise_prior": {"mean_loss_on_unobserved": True, "mean_target_self_attention": False,
                        "prior_loss_weight": 0.1},
    "augmented_pointwise": {"mean_loss_on_unobserved": True, "mean_target_self_attention": False,
                            "prior_loss_weight": 0.1, "task_shift_std": 0.1, "task_scale_std": 0.15},
}
LEVELS = [0.0, 2.5, 5.0, 10.0, 20.0]


def make_model(config, data, variant):
    model_cfg, training = copy.deepcopy(config["model"]), copy.deepcopy(config["training"])
    # A new-architecture input YAML must not silently turn the "legacy" control
    # into another adapter model or carry augmentation into every experiment.
    model_cfg.update(mean_mode="attention", mean_target_self_attention=True, context_y_scale=1.0)
    training.update(stage="mean", validation_samples=0, validation_context_percentages=LEVELS,
                    mean_loss_on_unobserved=False, prior_loss_weight=0.0,
                    task_shift_std=0.0, task_scale_std=0.0)
    include = True
    for key, value in VARIANTS[variant].items():
        if key == "include_context_in_target":
            include = value
        elif key in {"mean_loss_on_unobserved", "prior_loss_weight", "task_shift_std", "task_scale_std"}:
            training[key] = value
        else:
            model_cfg[key] = value
    return NeuralDiffusionProcess(
        model_cfg, config["diffusion"], training, data.vocab_sizes,
        config["data"]["categorical_conditions"], data.continuous_dim,
        int(config["rxnfp"]["embedding_dim"]),
        [p / 100 for p in config["data"]["context_percentages"]],
        min_context=int(config["data"]["min_context"]), include_context_in_target=include,
    )


@torch.no_grad()
def probe(model, tasks, repeats=3, seed=42, interventions=True):
    """Same query grid and held-out scoring rows at EVERY context level."""
    model.eval()
    rows = []
    for task in tasks:
        n = len(task["y"])
        query = torch.arange(n, device=task["y"].device)
        for repeat in range(repeats):
            permutation = np.random.default_rng(_stable_seed(seed, task["task_id"], repeat)).permutation(n)
            probe_indices = torch.as_tensor(permutation[round(n * 0.2):], device=query.device)
            truth = task["y"][probe_indices, 0]
            empty = query[:0]
            prior = model.predict_task_mean(task, empty, query)
            for percentage in LEVELS:
                count = round(n * percentage / 100)
                indices = torch.as_tensor(permutation[:count], device=query.device)
                variants = ["true"]
                if count and interventions:
                    variants += ["shuffle", "mean_y", "shift_up", "global_only"]
                normal = None
                for intervention in variants:
                    changed = dict(task)
                    changed["y"] = task["y"].clone()
                    if intervention == "shuffle":
                        order = np.random.default_rng(seed + 9001 + repeat).permutation(count)
                        changed["y"][indices] = task["y"][indices[torch.as_tensor(order, device=query.device)]]
                    elif intervention == "mean_y":
                        changed["y"][indices] = task["y"][indices].mean()
                    elif intervention == "shift_up":
                        changed["y"][indices] = task["y"][indices] + 0.2
                    if intervention == "global_only":
                        bias = (task["y"][indices, 0] - prior[indices]).mean() * count / (count + 4)
                        prediction = (prior + bias).clamp(0, 1)[probe_indices]
                    else:
                        prediction = model.predict_task_mean(changed, indices, query)[probe_indices]
                    if intervention == "true":
                        normal = prediction
                    error = prediction - truth
                    r2 = 1 - error.square().sum() / (truth - truth.mean()).square().sum()
                    row = {"task_id": task["task_id"], "repeat": repeat, "context_percentage": percentage,
                           "context_size": count, "variant": intervention, "mse": error.square().mean().item(),
                           "mae": error.abs().mean().item(), "r2": r2.item(),
                           "delta_from_true": (prediction - normal).abs().mean().item()}
                    if intervention == "true" and percentage == 20 and interventions:
                        subset = model.predict_task_mean(task, indices, probe_indices)
                        row["query_set_max_delta"] = (subset - prediction).abs().max().item()
                    rows.append(row)
    return pd.DataFrame(rows)


def save_checkpoint(model, path, epoch, step):
    pl, _, _ = lightning_imports()
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"state_dict": state, "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": pl.__version__, "epoch": epoch, "global_step": step}, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rdnp.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--baseline-checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.eval_every) < 1:
        raise ValueError("epochs and eval-every must be positive")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    config = resolve_dataset_config(load_config(args.config))
    data = ReactionTaskDataModule(config)
    data.setup()
    tasks = {name: [move_task_to_device(task, device) for task in data.tasks[name]] for name in ("train", "val")}
    output = Path(args.output_dir or Path(config["paths"]["experiment_dir"]) / "ablations" / "context")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"args": vars(args), "device": str(device), "config": config,
                "task_counts": {name: len(value) for name, value in tasks.items()},
                "selection": "mean validation MSE over nonzero context levels; identical held-out points; no test selection",
                "variants": VARIANTS}
    if args.baseline_checkpoint:
        path = Path(args.baseline_checkpoint)
        metadata["baseline_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        baseline = NeuralDiffusionProcess.load_from_checkpoint(path, map_location=device).to(device).eval()
        probe(baseline, tasks["val"], repeats=5).to_csv(output / "original_checkpoint_probes.csv", index=False)
        del baseline
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    result_frames = []
    for seed in args.seeds:
        seed_everything(seed)
        reference = make_model(config, data, "legacy").state_dict()
        for variant in args.variants:
            destination = output / f"{variant}_seed{seed}"
            destination.mkdir(exist_ok=True)
            seed_everything(seed)
            model = make_model(config, data, variant).to(device)
            state = model.state_dict()
            shared = {key: value for key, value in reference.items() if key in state and value.shape == state[key].shape}
            model.load_state_dict(shared, strict=False)
            optimizer = model.configure_optimizers()
            best = float("inf")
            curves = []
            started = time.monotonic()
            for epoch in range(args.epochs):
                model.train()
                losses = []
                order = np.random.default_rng(seed + epoch).permutation(len(tasks["train"]))
                for index in order:
                    task = tasks["train"][index]
                    step_seed = seed * 100000 + epoch * 100 + int(index)
                    generator = torch.Generator(device=device).manual_seed(step_seed)
                    context, target = model._draw_context_target(len(task["y"]), device, generator)
                    torch.manual_seed(step_seed)
                    optimizer.zero_grad(set_to_none=True)
                    augmented = model._augment_training_task(task)
                    loss = model.loss_for_indices(augmented, context, target, torch.zeros(1, dtype=torch.long, device=device))["loss"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    losses.append(loss.item())
                if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
                    scores = probe(model, tasks["val"], repeats=3, interventions=False)
                    value = scores.loc[scores.context_percentage > 0, "mse"].mean()
                    curves.append({"epoch": epoch + 1, "train_loss": np.mean(losses), "val_context_mse": value})
                    if value < best:
                        best = value
                        save_checkpoint(model, destination / "best.ckpt", epoch, (epoch + 1) * len(order))
                    print(f"{variant} seed={seed} epoch={epoch+1} val_mse={value:.6f} best={best:.6f} seconds={time.monotonic()-started:.1f}", flush=True)
                    pd.DataFrame(curves).to_csv(destination / "curves.csv", index=False)
            model = NeuralDiffusionProcess.load_from_checkpoint(destination / "best.ckpt", map_location=device).to(device).eval()
            scores = probe(model, tasks["val"], repeats=5)
            scores["model_variant"], scores["seed"] = variant, seed
            scores.to_csv(destination / "validation_probes.csv", index=False)
            result_frames.append(scores)
            pd.concat(result_frames).to_csv(output / "validation_probes.csv", index=False)
            summary = pd.concat(result_frames).groupby(["model_variant", "seed", "context_percentage", "variant"])[["mse", "mae", "r2", "delta_from_true"]].mean()
            summary.to_csv(output / "summary.csv")
            del model, optimizer
    print("Saved matched ablations to", output, flush=True)


if __name__ == "__main__":
    main()
