"""Idempotent data preparation shared by training and the optional data CLIs."""
from __future__ import annotations

import argparse
import fcntl
import os
import pickle
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pandas as pd
import numpy as np
import torch

from .data import (
    PROJECT_DIR, SPLIT_NAMES, create_data_split, extract_raw_split_frames,
    infer_reaction_cores, load_reaction_frame, load_split_embedding_caches,
    resolve_dataset_config, split_cache_metadata,
)
from .utils import load_config


CACHE_ERRORS = (FileNotFoundError, EOFError, ValueError, TypeError, RuntimeError, pickle.UnpicklingError)


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _generate_embeddings(reactions, settings) -> torch.Tensor:
    """Only called for structures absent from usable caches."""
    force_cpu = bool(settings.get("force_cpu", False))
    batch_size = int(settings.get("batch_size", 32))
    if batch_size < 1:
        raise ValueError("rxnfp.batch_size must be positive")
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if not force_cpu and torch.cuda.is_available() else []
    try:
        # A cold cache must not change model initialization or sampling RNG.
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            try:
                from rxnfp.transformer_fingerprints import (
                    RXNBERTFingerprintGenerator, get_default_model_and_tokenizer,
                )
            except ImportError as error:
                raise RuntimeError("RXNFP is needed for uncached structures. Install requirements.txt and retry training.") from error
            model, tokenizer = get_default_model_and_tokenizer(
                model=settings.get("model_name", "bert_ft"), force_no_cuda=force_cpu,
            )
            model.eval()
            generator = RXNBERTFingerprintGenerator(model, tokenizer, force_no_cuda=force_cpu)
            vectors = []
            for start in range(0, len(reactions), batch_size):
                vectors.extend(generator.convert_batch(reactions[start:start + batch_size]))
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return torch.as_tensor(vectors, dtype=torch.float32)


def _reusable_embeddings(config, cores, expected_dim):
    paths, settings = config["paths"], config["rxnfp"]
    candidates = [Path(paths["embedding_caches"][name]) for name in SPLIT_NAMES]
    # Import old artifacts by content, leaving old directories/checkpoints intact.
    dataset_dir = Path(paths.get("data_root", PROJECT_DIR / "data")) / config["data"]["dataset"]
    for directory in (dataset_dir, dataset_dir / config["data"]["split_method"]):
        candidates.extend(directory / f"rxnfp_embeddings_{name}.pt" for name in SPLIT_NAMES)
    candidates.extend(sorted(dataset_dir.glob("*/rxnfp_*_*.pt")))
    embeddings = {}
    for path in dict.fromkeys(candidates):
        if len(embeddings) == len(cores):
            break
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except CACHE_ERRORS:
            continue
        if (not isinstance(payload, dict) or payload.get("version") != 2
                or payload.get("dataset") != config["data"]["dataset"]
                or payload.get("model_name") != settings.get("model_name", "bert_ft")
                or payload.get("embedding_dim") != expected_dim):
            continue
        cached_cores = payload.get("reaction_cores", {})
        cached_vectors = payload.get("embeddings", {})
        if not isinstance(cached_cores, dict) or not isinstance(cached_vectors, dict):
            continue
        for task_id, values in cached_vectors.items():
            if task_id in embeddings or task_id not in cores or cached_cores.get(task_id) != cores[task_id]:
                continue
            try:
                vector = torch.as_tensor(values, dtype=torch.float32)
            except (TypeError, ValueError, RuntimeError):
                continue
            if vector.shape == (expected_dim,) and torch.isfinite(vector).all():
                embeddings[task_id] = vector
    return embeddings


def _write_csvs(config, frame, assignment, *, only_missing=False):
    outputs = {name: Path(config["paths"]["split_csvs"][name]) for name in SPLIT_NAMES}
    needed = [name for name, path in outputs.items() if not only_missing or not path.exists()]
    if needed:
        raw_splits = extract_raw_split_frames(config, frame, assignment)
        for name in needed:
            _atomic_write(outputs[name], lambda path, name=name: raw_splits[name].to_csv(path, index=False))


def prepare_split_data(
    config: Mapping[str, Any], *, frame: Optional[pd.DataFrame] = None,
    resolved: Optional[Mapping[str, str]] = None, cores: Optional[Mapping[str, str]] = None,
    overwrite: bool = False,
):
    """Return validated embeddings/membership; create only missing/stale artifacts.

    Split ratios and seed live in metadata, not directory names. Repartitioning
    reuses structure fingerprints; changing method selects a separate directory.
    """
    config = resolve_dataset_config(config)
    if frame is None:
        frame, resolved, _ = load_reaction_frame(config)
    if cores is None:
        cores = infer_reaction_cores(frame)
    assignment = create_data_split(frame, config)
    metadata = split_cache_metadata(config, frame, assignment)
    expected_dim = int(config["rxnfp"]["embedding_dim"])
    outputs = {name: Path(config["paths"]["embedding_caches"][name]) for name in SPLIT_NAMES}
    directory = outputs["train"].parent
    directory.mkdir(parents=True, exist_ok=True)
    # Serializes a cache set across jobs/ranks, so no process reads mixed splits.
    with (directory / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not overwrite:
            try:
                existing = load_split_embedding_caches(
                    config, frame, cores, expected_dim, assignment=assignment, metadata=metadata,
                )
            except CACHE_ERRORS as error:
                print(f"[data] Preparing split caches: {error}")
            else:
                _write_csvs(config, frame, assignment, only_missing=True)
                print(f"[data] Reusing split caches: {directory}")
                return existing

        embeddings = {} if overwrite else _reusable_embeddings(config, cores, expected_dim)
        missing = sorted(set(cores) - set(embeddings))
        reused = len(embeddings)
        if missing:
            vectors = _generate_embeddings([cores[task_id] for task_id in missing], config["rxnfp"])
            if vectors.shape != (len(missing), expected_dim) or not torch.isfinite(vectors).all():
                raise ValueError(f"Expected finite RXNFP vectors of shape {(len(missing), expected_dim)}, got {tuple(vectors.shape)}")
            embeddings.update({task_id: vectors[index].cpu() for index, task_id in enumerate(missing)})
        _write_csvs(config, frame, assignment)
        by_split = {}
        for name, output in outputs.items():
            task_ids = assignment.task_ids[name]
            by_split[name] = {task_id: embeddings[task_id] for task_id in task_ids}
            payload: Dict[str, Any] = {
                "version": 2, "split": name, **metadata, "embedding_dim": expected_dim,
                "row_indices": assignment.row_indices[name], "task_ids": task_ids,
                "embeddings": by_split[name], "reaction_cores": {key: cores[key] for key in task_ids},
                "resolved_columns": dict(resolved or {}), "data_csv": config["paths"]["split_csvs"][name],
            }
            _atomic_write(output, lambda path, payload=payload: torch.save(payload, path))
        print(f"[data] Prepared {directory}: reused {reused} task vectors, generated {len(missing)}")
        return by_split, assignment.row_indices


def precompute_rxnfp(config: Mapping[str, Any], overwrite: bool = False) -> Dict[str, Path]:
    """Compatibility entry point; valid caches are reused unless explicitly forced."""
    config = resolve_dataset_config(config)
    prepare_split_data(config, overwrite=overwrite)
    return {name: Path(config["paths"]["embedding_caches"][name]) for name in SPLIT_NAMES}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare or reuse split-specific RXNFP caches")
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--overwrite", action="store_true", help="Recompute all fingerprints and split files")
    args = parser.parse_args()
    precompute_rxnfp(load_config(args.config), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
