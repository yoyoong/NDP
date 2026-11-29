"""Read prepared CSVs and tensors without accessing original data or encoders."""
from __future__ import annotations

from copy import deepcopy
import fcntl
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.splits import STAGES, read_split_manifest


def save_prepared_metadata(config, frame, resolved, continuous):
    """Keep CSVs compact; save task labels and source alignment in split.json."""
    from src.features.extract_features import atomic_write

    directory = Path(config["paths"]["split_dir"])
    observed = {"product", "yield", "reagent", "catalyst", "ligand", "base", "solvent", "additive",
                "temperature", "time", *config["data"]["categorical_conditions"],
                *config["data"]["continuous_conditions"]}
    internal = frame.drop(columns=[*observed, "__feature_row"], errors="ignore")
    features = deepcopy(config["features"])
    features.pop("embedding_dim", None)
    prepared = {
        "version": 1, "features": features,
        "row_metadata": json.loads(internal.to_json(orient="split", index=False)),
        "resolved_columns": resolved, "continuous_columns": continuous,
        "frame_attrs": deepcopy(frame.attrs),
        "csv_sha256": {stage: hashlib.sha256((directory / f"{stage}.csv").read_bytes()).hexdigest()
                       for stage in STAGES},
    }
    with (directory / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = read_split_manifest(directory)
        if manifest.get("prepared") == prepared:
            return
        manifest["prepared"] = prepared
        atomic_write(directory / "split.json", lambda path: path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"))


def load_prepared_data(config):
    from src.data.dataset import MISSING_CATEGORY, SplitAssignment, resolve_split_ratios
    from src.features.extract_features import load_feature_caches

    directory = Path(config["data"]["data_dir"])
    manifest = read_split_manifest(directory)
    prepared = manifest["prepared"]
    metadata = prepared["row_metadata"]
    frame = pd.DataFrame(metadata["data"], columns=metadata["columns"])
    indices = manifest["row_indices"]
    if set(indices) != set(STAGES) or any(
        not isinstance(rows, list) or not rows or len(set(rows)) != len(rows)
        or any(type(i) is not int or not 0 <= i < len(frame) for i in rows)
        for rows in indices.values()
    ):
        raise ValueError(f"Invalid prepared row indices: {directory}")
    groups = {name: set(rows) for name, rows in indices.items()}
    requested, effective = resolve_split_ratios(config)
    fallback = not config["data"].get("predefined_split") and requested[1] == 0
    if (set.union(*groups.values()) != set(range(len(frame)))
            or groups["train"] & groups["test"] or groups["val"] & groups["test"]
            or (not groups["val"] <= groups["train"] if fallback else bool(groups["train"] & groups["val"]))):
        raise ValueError(f"Prepared rows violate train/val/test isolation: {directory}")
    stages = {}
    for stage in STAGES:
        path = directory / f"{stage}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run python -m src.data.prepare_data --config configs/data.yaml")
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != prepared["csv_sha256"][stage]:
            raise ValueError(f"Prepared CSV changed after feature preparation: {path}; restore it or prepare a new split")
        table = pd.read_csv(io.BytesIO(contents), keep_default_na=False)
        if len(table) != len(indices[stage]) or not {"reactants", "product", "yield"} <= set(table):
            raise ValueError(f"Prepared CSV row count or columns are invalid: {path}")
        stages[stage] = table
    if len({tuple(table.columns) for table in stages.values()}) != 1:
        raise ValueError(f"Prepared CSV stages have different columns: {directory}")
    for column in stages["train"].columns:
        values = [None] * len(frame)
        for stage, table in stages.items():
            for i, value in zip(indices[stage], table[column]):
                values[i] = value
        frame[column] = values
    for name in config["data"]["categorical_conditions"]:
        frame[name] = frame[name].replace("", MISSING_CATEGORY).fillna(MISSING_CATEGORY).astype(str)
    continuous = prepared["continuous_columns"]
    for name in ["yield", *continuous]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if not np.isfinite(frame["yield"]).all() or not frame["yield"].between(0, 1).all():
        raise ValueError(f"Prepared yields must be finite and within [0, 1]: {directory}")
    frame.attrs.update(prepared.get("frame_attrs", {}))
    if config["data"].get("predefined_split"):
        requested = effective = [len(indices[stage]) / len(frame) for stage in STAGES]
    assignment = SplitAssignment(indices,
        {name: sorted(frame.iloc[rows].task_id.unique()) for name, rows in indices.items()}, requested, effective)
    embeddings, _, reactions = load_feature_caches(config, frame, assignment, return_reactions=True)
    return frame, prepared["resolved_columns"], continuous, assignment, embeddings, reactions
