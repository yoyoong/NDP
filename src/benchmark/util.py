"""Shared benchmark inputs, model dispatch, downloads and result helpers.

Model modules are imported only when constructing a predictor, after the task
entry point has configured CUDA visibility.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import import_module
import json
from pathlib import Path
import shutil
import urllib.request

import numpy as np
import pandas as pd


CONDITION_COLUMNS = ("reagent", "catalyst", "ligand", "base", "solvent", "additive", "agents")
REACTION_COLUMNS = ("reaction_smiles", "reaction", "rxn", "text")
METRICS = ("r2", "mae", "rmse")
MODEL_MODULES = {"yieldbert": "src.benchmark.yieldbert"}


def make_predictor(model, checkpoint, train_data, *, device, batch_size):
    """Call a model's factory; predictors expose predict, metadata and weight hash."""
    if model not in MODEL_MODULES:
        raise ValueError(f"Unsupported model {model!r}; available: {', '.join(MODEL_MODULES)}")
    module = import_module(MODEL_MODULES[model])
    return module.create_predictor(checkpoint, train_data, device=device, batch_size=batch_size)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url, path, previous=None):
    """Reuse hash-verified assets; publish complete downloads by atomic rename."""
    path = Path(path)
    if path.is_file() and previous and previous.get("url") == url and sha256(path) == previous.get("sha256"):
        return {"url": url, "sha256": previous["sha256"], "bytes": path.stat().st_size}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".download")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "NDP-benchmark"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target)
        if temporary.stat().st_size == 0:
            raise ValueError(f"Empty download: {url}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"url": url, "sha256": sha256(path), "bytes": path.stat().st_size}


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


@dataclass
class YieldData:
    path: Path
    frame: pd.DataFrame
    reactions: list[str]
    labels: np.ndarray  # Always percentage points, independent of CSV units.
    yield_units: str


def load_yield_data(path, *, yield_units, label_column="yield", reaction_column=None,
                    condition_columns=CONDITION_COLUMNS):
    """Use supplied reaction strings verbatim, or assemble component SMILES."""
    path = Path(path).resolve()
    frame = pd.read_csv(path, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"Empty evaluation/training table: {path}")
    if label_column not in frame:
        raise ValueError(f"Missing label column {label_column!r}: {path}")
    labels = pd.to_numeric(frame[label_column], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(labels).all():
        raise ValueError(f"Nonfinite yield labels: {path}")
    if yield_units == "fraction":
        if np.any((labels < 0) | (labels > 1)):
            raise ValueError(f"Fraction yields must be in [0,1]: {path}; use --yield-units percent if appropriate")
        labels = labels * 100.0
    elif yield_units != "percent":
        raise ValueError(f"Unknown yield units: {yield_units}")

    column = reaction_column or next((name for name in REACTION_COLUMNS if name in frame), None)
    if column:
        if column not in frame:
            raise ValueError(f"Missing reaction column {column!r}: {path}")
        reactions = frame[column].astype(str).str.strip().tolist()
    elif {"reactants", "product"}.issubset(frame):
        columns = [name for name in condition_columns if name in frame]
        missing = {"", "__NONE__", "nan", "None"}
        reactions = []
        for row in frame.to_dict("records"):
            components = [str(row["reactants"]).strip()]
            components.extend(str(row[name]).strip() for name in columns
                              if str(row[name]).strip() not in missing)
            reactions.append(".".join(components) + ">>" + str(row["product"]).strip())
    else:
        raise ValueError(f"Provide reaction_smiles or reactants/product columns: {path}")
    for index, reaction in enumerate(reactions):
        parts = reaction.split(">")
        if len(parts) != 3 or not parts[0] or not parts[2]:
            raise ValueError(f"Invalid reaction SMILES at row {index} of {path}: {reaction!r}")
    return YieldData(path, frame, reactions, labels, yield_units)


def resolve_runs(*, manifest=None, model=None, checkpoint=None, data_dir=None, selected=None):
    """A single checkpoint and a list of runs share the same evaluation pipeline."""
    if manifest:
        if checkpoint or data_dir:
            raise ValueError("Use either --manifest or --checkpoint with --data-dir")
        path = Path(manifest).resolve()
        spec = read_json(path)
        if spec.get("version") != 1 or not isinstance(spec.get("runs"), list) or not spec["runs"]:
            raise ValueError(f"Invalid benchmark manifest: {path}")
        result = []
        for entry in spec["runs"]:
            run = {**{k: v for k, v in spec.items() if k not in {"version", "runs"}}, **entry}
            for field in ("checkpoint", "data_dir"):
                value = Path(run[field])
                run[field] = str((path.parent / value).resolve() if not value.is_absolute() else value.resolve())
            if model and model != run.get("model"):
                raise ValueError("--model differs from the manifest model")
            result.append(run)
    else:
        if not model or not checkpoint or not data_dir:
            raise ValueError("Provide --manifest, or --model, --checkpoint and --data-dir")
        result = [{"model": model, "name": Path(data_dir).resolve().name,
                   "checkpoint": str(Path(checkpoint).resolve()), "data_dir": str(Path(data_dir).resolve())}]
    names = [run["name"] for run in result]
    if len(set(names)) != len(names) or any(not name or Path(name).name != name or name in {".", ".."}
                                          or "\\" in name for name in names):
        raise ValueError("Run names must be unique directory names")
    if selected:
        unknown = set(selected) - set(names)
        if unknown:
            raise ValueError(f"Unknown runs: {sorted(unknown)}")
        result = [run for run in result if run["name"] in selected]
    return result


def summarize_metrics(rows):
    """Macro averages over independently evaluated splits; population std (ddof=0)."""
    frame = pd.DataFrame(rows)
    result = []
    for (model, split), group in frame.groupby(["model", "split"], sort=False):
        row = {"model": model, "split": split, "n_runs": len(group), "yield_units": "percent"}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
        result.append(row)
    return result
