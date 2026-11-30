"""Evaluate yield predictors with shared CSV inputs and R2/MAE/RMSE outputs.

Run a single checkpoint with --model, --checkpoint and --data-dir, or evaluate a
collection with --manifest. All output labels and errors use percentage points.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark.util import (
    CONDITION_COLUMNS, MODEL_MODULES, load_yield_data, make_predictor, read_json,
    resolve_runs, sha256, summarize_metrics, write_json,
)
from src.metrics.regression import point_regression_metrics
from src.util.artifacts import ROOT, local_path


def evaluate_run(run, args, device):
    import numpy as np
    import pandas as pd

    checkpoint, directory = Path(run["checkpoint"]), Path(run["data_dir"])
    checkpoint_metadata = checkpoint / "benchmark.json"
    metadata = read_json(checkpoint_metadata) if checkpoint_metadata.is_file() else {}
    units = args.yield_units or run.get("yield_units") or metadata.get("yield_units", "fraction")
    options = {"yield_units": units, "label_column": args.label_column,
               "reaction_column": args.reaction_column,
               "condition_columns": args.condition_columns}
    train_path, target_path = directory / "train.csv", directory / f"{args.split}.csv"
    expected = metadata.get("data_sha256", {})
    for stage, path in {"train": train_path, args.split: target_path}.items():
        if stage in expected and (not path.is_file() or sha256(path) != expected[stage]):
            raise ValueError(f"{stage} CSV does not match this official checkpoint: {path}. "
                             "Pair weights with their own original split.")
    train = load_yield_data(train_path, **options) if train_path.is_file() else None
    target = load_yield_data(target_path, **options)
    predictor = make_predictor(run["model"], checkpoint, train, device=device, batch_size=args.batch_size)
    raw = np.asarray(predictor.predict(target.reactions), dtype=np.float64).reshape(-1)
    if raw.shape != target.labels.shape or not np.isfinite(raw).all():
        raise ValueError("The predictor must return one finite yield per reaction")
    prediction = np.clip(raw, 0, 100) if args.clip else raw
    scores = point_regression_metrics(target.labels, prediction)
    row = {"model": run["model"], "run": run["name"], "split": args.split,
           "n_train": len(train.labels) if train else None, "n_evaluated": len(target.labels),
           "yield_units": "percent", **scores}
    output = local_path(Path(args.output_dir) / run["name"])
    output.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({"model": run["model"], "run": run["name"], "split": args.split,
                                "row_id": target.frame["row_id"] if "row_id" in target.frame else np.arange(len(raw)),
                                "reaction_smiles": target.reactions, "true_yield": target.labels,
                                "predicted_yield": prediction, "unclipped_yield": raw})
    predictions.to_csv(output / "predictions.csv", index=False)
    write_json(output / "metrics.json", row)
    write_json(output / "metadata.json", {
        **row, "checkpoint": str(checkpoint.resolve()), "data_dir": str(directory.resolve()),
        "checkpoint_sha256": predictor.checkpoint_sha256,
        "csv_sha256": {"train": sha256(train_path) if train else None, args.split: sha256(target_path)},
        "input_yield_units": units, "clip_predictions": args.clip, "prediction_bounds": [0, 100] if args.clip else None,
        "device": device, "batch_size": args.batch_size, "adapter": predictor.metadata,
    })
    print(f"{run['name']}: n={len(raw)} R2={scores['r2']:.6f} "
          f"MAE={scores['mae']:.6f} RMSE={scores['rmse']:.6f}", flush=True)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_MODULES)
    parser.add_argument("--checkpoint", help="Directory containing model weights and vocabulary")
    parser.add_argument("--data-dir", help="Directory containing train.csv and test.csv (val.csv optional)")
    parser.add_argument("--manifest", help="JSON describing multiple checkpoint/data pairs")
    parser.add_argument("--runs", nargs="+", help="Evaluate selected manifest run names only")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--yield-units", choices=["fraction", "percent"], help="CSV units; default: manifest/checkpoint, otherwise fraction")
    parser.add_argument("--label-column", default="yield")
    parser.add_argument("--reaction-column", help="Default: reaction_smiles/reaction/rxn/text, or assemble components")
    parser.add_argument("--condition-columns", nargs="+", default=list(CONDITION_COLUMNS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--clip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/benchmark/yield_prediction/yieldbert"))
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--gpu", help="CUDA visibility, set before importing PyTorch")
    devices.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    # No imported module above imports torch. Honor CUDA visibility before its
    # first import, including when main(argv) is called programmatically.
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch-size and cpu-threads must be positive")
    try:
        runs = resolve_runs(manifest=args.manifest, model=args.model, checkpoint=args.checkpoint,
                            data_dir=args.data_dir, selected=args.runs)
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
    for name in ("torch", "transformers", "rxnfp", "rdkit", "numpy", "pandas", "scikit-learn"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    write_json(output / "metrics.json", {"runs": rows, "summary": summary,
        "aggregation": "macro mean and population standard deviation (ddof=0) over runs",
        "yield_units": "percent", "versions": versions})
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print(f"Saved results: {output}", flush=True)


if __name__ == "__main__":
    main()
