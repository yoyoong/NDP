from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Mapping

import torch

from .data import (
    SPLIT_NAMES,
    create_data_split,
    extract_raw_split_frames,
    infer_reaction_cores,
    load_reaction_frame,
    resolve_dataset_config,
    split_cache_metadata,
)
from .utils import ensure_parent, load_config


def precompute_rxnfp(
    config: Mapping[str, Any], overwrite: bool = False
) -> Dict[str, Path]:
    """Regenerate train/val/test RXNFP caches for the configured split.

    ``overwrite`` is retained for CLI/API compatibility; split caches are always
    rebuilt so changing the method, seed or ratios can never reuse an old split.
    """
    config = resolve_dataset_config(config)
    outputs = {
        name: Path(config["paths"]["embedding_caches"][name])
        for name in SPLIT_NAMES
    }
    csv_outputs = {
        name: Path(config["paths"]["split_csvs"][name])
        for name in SPLIT_NAMES
    }

    frame, resolved, _ = load_reaction_frame(config)
    cores = infer_reaction_cores(frame)
    task_ids = sorted(cores)
    assignment = create_data_split(frame, config)
    raw_split_frames = extract_raw_split_frames(config, frame, assignment)
    reactions = [cores[task_id] for task_id in task_ids]
    try:
        from rxnfp.transformer_fingerprints import (
            RXNBERTFingerprintGenerator,
            get_default_model_and_tokenizer,
        )
    except ImportError as error:
        raise RuntimeError(
            "RXNFP is not installed. Install the requirements (notably rxnfp and a compatible transformers), "
            "then rerun this command."
        ) from error

    settings = config["rxnfp"]
    force_cpu = bool(settings.get("force_cpu", False))
    model, tokenizer = get_default_model_and_tokenizer(
        model=settings.get("model_name", "bert_ft"), force_no_cuda=force_cpu
    )
    generator = RXNBERTFingerprintGenerator(model, tokenizer, force_no_cuda=force_cpu)
    batch_size = int(settings.get("batch_size", 32))
    vectors = []
    for start in range(0, len(reactions), batch_size):
        vectors.extend(generator.convert_batch(reactions[start : start + batch_size]))
    tensor = torch.as_tensor(vectors, dtype=torch.float32)
    expected_dim = int(settings["embedding_dim"])
    if tensor.shape != (len(task_ids), expected_dim):
        raise ValueError(
            f"RXNFP returned shape {tuple(tensor.shape)}, expected {(len(task_ids), expected_dim)}. "
            "Set rxnfp.embedding_dim to the model hidden size."
        )
    all_embeddings = {
        task_id: tensor[index].cpu() for index, task_id in enumerate(task_ids)
    }
    metadata = split_cache_metadata(config, frame, assignment)
    for name, output in outputs.items():
        split_tasks = assignment.task_ids[name]
        csv_output = csv_outputs[name]
        payload: Dict[str, Any] = {
            "version": 2,
            "split": name,
            **metadata,
            "model_name": settings.get("model_name", "bert_ft"),
            "embedding_dim": expected_dim,
            "row_indices": assignment.row_indices[name],
            "task_ids": split_tasks,
            "embeddings": {task_id: all_embeddings[task_id] for task_id in split_tasks},
            "reaction_cores": {task_id: cores[task_id] for task_id in split_tasks},
            "resolved_columns": resolved,
            "data_csv": str(csv_output),
        }
        ensure_parent(csv_output)
        raw_split_frames[name].to_csv(csv_output, index=False)
        ensure_parent(output)
        torch.save(payload, output)
        print(
            f"Saved {name}: {len(assignment.row_indices[name])} rows, "
            f"{len(split_tasks)} task embeddings -> {output}; raw rows -> {csv_output}"
        )
    if assignment.requested_ratios != assignment.effective_ratios:
        formatted_ratios = [
            round(value, 8) for value in assignment.effective_ratios
        ]
        print(
            "Validation ratio was 0; effective train/val/test ratios are "
            f"{formatted_ratios}. Validation is an overlapping random 10% "
            "subset of train; the train split is unchanged."
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate split-specific RXNFP vectors for NDP"
    )
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Deprecated compatibility flag; caches are always regenerated",
    )
    args = parser.parse_args()
    precompute_rxnfp(load_config(args.config), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
