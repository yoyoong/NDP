"""Benchmark yield predictors with shared index splits and R2/MAE/RMSE outputs.

Pass benchmark ratio JSONs or NDP prepared split.json files with --split-json,
and initialization assets with --checkpoint. Each split is trained independently.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.util import (
    CONDITION_COLUMNS, MODEL_DEFAULTS, MODEL_MODULES, fit_predictor, load_index_data, make_predictor, read_json,
    resolve_runs, sha256, summarize_metrics, write_json,
)
from src.util.artifacts import ROOT, local_path


def evaluate_run(run, args, device):
    import numpy as np
    import pandas as pd
    from src.metrics.regression import point_regression_metrics

    checkpoint, split_path = Path(run["checkpoint"]), Path(run["split_json"])
    spec, stages = load_index_data(split_path, run_name=run["name"],
                                   yield_units=args.yield_units, label_column=args.label_column,
                                   reaction_column=args.reaction_column, condition_columns=args.condition_columns)
    train, target = stages["train"], stages[args.split]
    if len(target.labels) < 2:
        raise ValueError(f"{args.split} has fewer than two rows in {split_path}; these splits have no validation set")
    output = local_path(Path(args.output_dir) / run["name"])
    if args.mode == "train-eval":
        evaluated_checkpoint = local_path(Path(args.checkpoint_dir) / run["name"])
        predictor = fit_predictor(
            run["model"], checkpoint, train, device=device, batch_size=args.batch_size,
            output_dir=evaluated_checkpoint, epochs=args.epochs, train_batch_size=args.train_batch_size,
            learning_rate=args.learning_rate, seed=args.seed, split_identity=spec["identity"],
        )
    else:
        checkpoint_metadata = checkpoint / "benchmark.json"
        metadata = read_json(checkpoint_metadata) if checkpoint_metadata.is_file() else {}
        if metadata.get("split_identity") != spec["identity"]:
            raise ValueError(f"Checkpoint was not trained on this index split: {split_path}; "
                             "use --mode train-eval with this model's initialization assets")
        predictor = make_predictor(run["model"], checkpoint, train, device=device, batch_size=args.batch_size)
        evaluated_checkpoint = checkpoint
    raw = np.asarray(predictor.predict(target.reactions), dtype=np.float64).reshape(-1)
    if raw.shape != target.labels.shape or not np.isfinite(raw).all():
        raise ValueError("The predictor must return one finite yield per reaction")
    prediction = np.clip(raw, 0, 100) if args.clip else raw
    scores = point_regression_metrics(target.labels, prediction)
    definition = spec["definition"]
    validation = definition.get("validation_source", "independent_split" if len(stages["val"].labels) else "none")
    row = {"model": run["model"], "run": run["name"], "split": args.split,
           "dataset": definition.get("dataset"), "split_method": definition.get("split_method", "random"),
           "ood_type": definition.get("ood_type"), "ood_tag": definition.get("ood_tag"),
           "validation_source": validation,
           "ratio": spec["ratio"], "repeat": spec.get("repeat"), "split_seed": definition["seed"],
           "mode": args.mode, "n_train": len(train.labels), "n_evaluated": len(target.labels),
           "yield_units": "percent", **scores}
    output.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({"model": run["model"], "run": run["name"], "split": args.split,
                                "row_id": target.frame["row_id"] if "row_id" in target.frame else np.arange(len(raw)),
                                "reaction_smiles": target.reactions, "true_yield": target.labels,
                                "predicted_yield": prediction, "unclipped_yield": raw})
    if "source_row" in target.frame:
        predictions["source_row"] = target.frame["source_row"].to_numpy()
    predictions.to_csv(output / "predictions.csv", index=False)
    write_json(output / "metrics.json", row)
    write_json(output / "metadata.json", {
        **row, "checkpoint": str(evaluated_checkpoint.resolve()), "input_checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": predictor.checkpoint_sha256,
        "split_json": str(split_path.resolve()), "split_json_sha256": sha256(split_path),
        "split_identity": spec["identity"], "source": spec["definition"]["source"],
        "ndp_split_identity": definition.get("ndp_split_identity"),
        "row_indices_sha256": definition.get("row_indices_sha256"),
        "input_yield_units": target.yield_units,
        "clip_predictions": args.clip, "prediction_bounds": [0, 100] if args.clip else None,
        "device": device, "batch_size": args.batch_size, "adapter": predictor.metadata,
    })
    print(f"{run['name']}: n={len(raw)} R2={scores['r2']:.6f} "
          f"MAE={scores['mae']:.6f} RMSE={scores['rmse']:.6f}", flush=True)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_MODULES, required=True)
    parser.add_argument("--checkpoint", required=True,
                        help="Initialization assets (YieldBERT/T5Chem/ReaMVP/HiCLR pretrained weights, AlignReact condition GIN or UA-GNN config), "
                             "or trained weights for evaluate; accepts {run}")
    parser.add_argument("--split-json", nargs="+", required=True,
                        help="Benchmark ratio JSONs or NDP prepared split.json files, including OOD splits")
    parser.add_argument("--mode", choices=["train-eval", "evaluate"], default="train-eval")
    parser.add_argument("--runs", nargs="+", help="Selected split run names only")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--yield-units", choices=["fraction", "percent"], help="Default: source units recorded in split JSON")
    parser.add_argument("--label-column", default="yield")
    parser.add_argument("--reaction-column", help="Default: reaction_smiles/reaction/rxn/text, or assemble components")
    parser.add_argument("--condition-columns", nargs="+", default=list(CONDITION_COLUMNS))
    parser.add_argument("--batch-size", type=int, help="Prediction batch size: YieldBERT/HiCLR 32, UA-GNN/ReaMVP/AlignReact 128, T5Chem 64")
    parser.add_argument("--train-batch-size", type=int, help="Training batch size: YieldBERT 16, UA-GNN/ReaMVP/AlignReact 128, T5Chem/HiCLR 32")
    parser.add_argument("--epochs", type=int, help="Fixed epochs: YieldBERT 10, UA-GNN 500, T5Chem 100, ReaMVP 50, HiCLR/AlignReact 200; no test-based selection")
    parser.add_argument("--learning-rate", type=float, help="Defaults: YieldBERT 9.659e-5, UA-GNN/ReaMVP/HiCLR 1e-3, T5Chem/AlignReact 5e-4; HiCLR backbone uses 0.1x")
    parser.add_argument("--seed", type=int, default=42, help="Model training seed; split seeds are in the JSON files")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--clip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", help="Default: outputs/benchmark/yield_prediction/<model> (OOD adds /ood)")
    parser.add_argument("--checkpoint-dir", help="Training destination; default: benchmark/models/<model>/checkpoints/random_splits or ood_splits")
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--gpu", help="CUDA visibility, set before importing PyTorch")
    devices.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    for name, default in MODEL_DEFAULTS[args.model].items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    # No imported module above imports torch. Honor CUDA visibility before its
    # first import, including when main(argv) is called programmatically.
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if min(args.batch_size, args.train_batch_size, args.epochs, args.cpu_threads) < 1:
        parser.error("batch-size, train-batch-size, epochs and cpu-threads must be positive")
    if not 0 <= args.seed < 2**32 or (args.learning_rate is not None and args.learning_rate <= 0):
        parser.error("seed must be in [0, 2**32), and learning-rate must be positive")
    try:
        runs = resolve_runs(split_json=args.split_json, model=args.model, checkpoint=args.checkpoint,
                            selected=args.runs)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    import importlib.metadata
    import torch
    import pandas as pd

    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.gpu is not None and not torch.cuda.is_available():
        raise RuntimeError("--gpu was requested but CUDA is unavailable; use --cpu")
    device = "cuda:0" if not args.cpu and torch.cuda.is_available() else "cpu"
    ood_only = all(run.get("split_method") == "ood" for run in runs)
    default_output = ROOT / "outputs/benchmark/yield_prediction" / args.model
    args.output_dir = args.output_dir or str(default_output / "ood" if ood_only else default_output)
    args.checkpoint_dir = args.checkpoint_dir or str(ROOT / "benchmark/models" / args.model / "checkpoints" /
                                                    ("ood_splits" if ood_only else "random_splits"))
    output = local_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        print(f"Evaluating {run['model']}/{run['name']} on {device}", flush=True)
        rows.append(evaluate_run(run, args, device))
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    summary = summarize_metrics(rows)
    pd.DataFrame(summary).to_csv(output / "metrics_summary.csv", index=False)
    versions = {}
    for name in ("torch", "torch-geometric", "transformers", "rxnfp", "rdkit", "numpy", "pandas", "scikit-learn"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    write_json(output / "metrics.json", {"runs": rows, "summary": summary,
        "aggregation": "macro mean and population standard deviation (ddof=0), separately per dataset, ratio and OOD definition",
        "yield_units": "percent", "versions": versions})
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print(f"Saved results: {output}", flush=True)


if __name__ == "__main__":
    main()
