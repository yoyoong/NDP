"""Prepare random or tagged OOD splits and three reaction representations."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == "__main__":
    from src.util.bootstrap import configure_cuda_from_cli
    configure_cuda_from_cli("preparation", "configs/data.yaml")

from src.data.dataset import (
    create_data_split, frame_fingerprint, load_reaction_frame, resolve_dataset_config, write_processed_splits,
)
from src.data.prepared import save_prepared_metadata
from src.data.splits import read_split_manifest, save_split_manifest, split_definition, split_ratio_directory
from src.features.extract_features import METHODS, build_reaction_inputs, prepare_features
from src.util.utils import load_config


def preparation_split_configs(config):
    """Expand random seeds; this function never starts model training."""
    base = resolve_dataset_config(config)
    count = base["data"]["random_split_num"] if base["data"]["split_method"] == "random" else 1
    if base["data"].get("predefined_split") and count != 1:
        raise ValueError("Source-provided USPTO splits require data.random_split_num: 1")
    for offset in range(count):
        current = deepcopy(base)
        current["seed"] = int(base["seed"]) + offset
        current["data"]["random_split_num"] = 1
        # min_task_size never filters random rows. Reuse older random profiles
        # which recorded a different (ineffective) task threshold.
        if current["data"]["split_method"] == "random":
            definition = split_definition(current)
            definition.pop("min_task_size")
            root = split_ratio_directory(current)
            for path in sorted(root.glob("Random*/split.json")):
                saved = deepcopy(read_split_manifest(path.parent)["definition"])
                minimum = saved.pop("min_task_size")
                if saved == definition:
                    current["data"]["min_task_size"] = minimum
                    break
        yield resolve_dataset_config(current)


def prepare_datasets(config, *, rebuild_features=False):
    """Prepare one or many datasets, methods and ratio triples with shared vectors."""
    if config.get("data", {}).get("data_dir"):
        raise ValueError("Preparation uses data.dataset and data.split_method; data.data_dir is for training/evaluation")
    names = config["data"]["dataset"]
    names = [names] if isinstance(names, str) else names
    methods = config["data"].get("split_method", "random")
    methods = [methods] if isinstance(methods, str) else methods
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError("data.dataset must be a dataset name or a nonempty list of dataset names")
    if not isinstance(methods, list) or not methods or not all(isinstance(name, str) for name in methods):
        raise ValueError("data.split_method must be a method name or a nonempty list of method names")
    if "split_ratios" in config["data"]:
        raise ValueError("Rename data.split_ratios to data.random_split_ratios")
    if any(method not in {"random", "ood"} for method in methods):
        raise ValueError("data.split_method must be random, ood, or [random, ood]")
    requested_ratios = config["data"].get("random_split_ratios", [.7, .15, .15])
    if "random" in methods and (not isinstance(requested_ratios, list) or not requested_ratios):
        raise ValueError("data.random_split_ratios must be one [train, val, test] triple or a list of triples")
    summaries = []
    for name in names:
        shared_cache = {}
        for method in methods:
            source = None
            ratio_sets = ([requested_ratios] if not isinstance(requested_ratios[0], list) else requested_ratios) if method == "random" else [None]
            for ratios in ratio_sets:
                base = deepcopy(config)
                base.setdefault("seed", 42)
                base["data"].update(dataset=name, split_method=method, representation=METHODS[0])
                if method == "random":
                    base["data"]["random_split_ratios"] = ratios
                # Keep every task; training can apply its own minimum task size later.
                base["data"].setdefault("min_task_size", 1)
                for current in preparation_split_configs(base):
                    if source is None:
                        frame, resolved, continuous = load_reaction_frame(current)
                        reactions = [record.smiles for record in build_reaction_inputs(frame, current)]
                        source = frame, resolved, continuous, reactions
                    frame, resolved, continuous, reactions = source
                    assignment = create_data_split(frame, current)
                    save_split_manifest(current, frame_fingerprint(frame), assignment)
                    current = resolve_dataset_config(current)
                    write_processed_splits(current, frame, assignment)
                    for representation in METHODS:
                        selected = deepcopy(current)
                        selected["data"]["representation"] = representation
                        selected = resolve_dataset_config(selected)
                        prepare_features(selected, frame=frame, assignment=assignment, overwrite=rebuild_features,
                                         reaction_inputs=reactions, shared_cache=shared_cache)
                    save_prepared_metadata(current, frame, resolved, continuous)
                    summary = {"dataset": current["data"]["dataset"], "split_id": current["data"]["split_id"],
                               "split_group": current["data"]["split_group"],
                               "random_split_ratios": current["data"].get("random_split_ratios") if method == "random" else None,
                               "ood_type": current["data"].get("ood_type") if method == "ood" else None,
                               "ood_tag": current["data"].get("ood_tag") if method == "ood" else None,
                               "seed": int(current["data"].get("split_seed", current["seed"])),
                               "data_dir": current["paths"]["split_dir"],
                               "rows": {stage: len(rows) for stage, rows in assignment.row_indices.items()},
                               "representations": list(METHODS)}
                    summaries.append(summary)
                    print(f"[data] Prepared {summary['dataset']}/{summary['split_group']}/{summary['split_id']}: "
                          f"{summary['rows']}", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--gpu", help="CUDA visibility, configured before PyTorch is imported")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--rebuild-features", action="store_true", help="Regenerate tensors; preserve existing CSVs")
    args = parser.parse_args()
    config = load_config(args.config)
    import torch
    threads = config.get("preparation", {}).get("cpu_threads", 4)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("preparation.cpu_threads must be a positive integer")
    torch.set_num_threads(threads)
    summaries = prepare_datasets(config, rebuild_features=args.rebuild_features)
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
