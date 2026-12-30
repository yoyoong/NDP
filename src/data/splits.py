"""Persistent identities and directories for independently trained data splits."""
from __future__ import annotations

from copy import deepcopy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re

from src.util.artifacts import ROOT, local_path


STAGES = ("train", "val", "test")
OOD_TASK_HOLDOUT = "training_task_holdout_10_percent"
LEGACY_ROW_HOLDOUT = "training_holdout_10_percent"
SOURCE_PATHS = ("raw_data", "processed_data", "reagent_dictionary", "predefined_split_files")


def artifact_stages(config):
    """OOD caches store train/test only. Yield validation rows come from train at runtime."""
    data = config["data"]
    return ("train", "test") if data["split_method"] == "ood" or data.get("split_name") else STAGES


def split_ratio_name(config):
    """Use train/test percentages for zero-val splits, otherwise all three."""
    data = config["data"]
    if data["split_method"] == "ood":
        return "OOD_split_" + data["ood_type"]
    prefix = data["split_method"].capitalize() + "_split_"
    if data.get("predefined_split"):
        return prefix + "predefined"
    ratios = data.get("random_split_ratios", data.get("split_ratios"))
    if (not isinstance(ratios, (list, tuple)) or len(ratios) != 3
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value < 0 for value in ratios)
            or not math.isclose(sum(ratios), 1, abs_tol=1e-9)
            or ratios[0] <= 0 or ratios[2] <= 0):
        raise ValueError("data.random_split_ratios must be [train, val, test], sum to 1, and allocate train and test")
    selected = [ratios[0], ratios[2]] if ratios[1] == 0 else ratios
    return prefix + "_".join(format(value * 100, ".12g") for value in selected)


def split_ratio_directory(config):
    root = Path(config["paths"].get("data_root", ROOT / "data")) / config["data"]["dataset"]
    if config["data"].get("split_name"):
        return root
    return root / split_ratio_name(config)


def dataset_split_directories(config):
    """Yield grouped numbered/tagged splits and historical flat directories."""
    root = Path(config["paths"].get("data_root", ROOT / "data")) / config["data"]["dataset"]
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_dir():
                continue
            if (path / "split.json").is_file():
                yield path
            elif "_split_" in path.name:
                for child in sorted(path.iterdir()):
                    if child.is_dir() and (child / "split.json").is_file():
                        yield child


def split_definition(config):
    data = config["data"]
    if data.get("data_dir"):
        return read_split_manifest(data["data_dir"])["definition"]
    definition = {
        "dataset": data["dataset"], "split_method": data["split_method"],
        "seed": int(config["seed"]) if data["split_method"] == "random" else 0,
        "task_fields": list(data["task_fields"]),
        "min_task_size": int(data.get("min_task_size", 1)),
        "categorical_conditions": list(data["categorical_conditions"]),
        "continuous_conditions": list(data["continuous_conditions"]),
        "processor": data["processor"], "sheet_name": data["sheet_name"],
        "columns": data["columns"],
        "source_paths": {key: config["paths"][key] for key in SOURCE_PATHS if key in config["paths"]},
    }
    if data["split_method"] == "ood":
        definition.update(ood_type=data["ood_type"], ood_tag=data["ood_tag"], ood_values=data["ood_values"])
    else:
        definition["random_split_ratios"] = None if data.get("predefined_split") else list(data["random_split_ratios"])
        if data.get("random_validation_from_train") and not data.get("predefined_split"):
            definition["random_validation_from_train"] = True
    if data.get("split_name"):
        definition.update(split_name=data["split_name"], split_protocol="ahneman_official_v1")
    return definition


def split_identity(config):
    return hashlib.sha256(json.dumps(split_definition(config), sort_keys=True).encode()).hexdigest()


def read_split_manifest(directory):
    path = Path(directory) / "split.json"
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (not isinstance(manifest, dict) or manifest.get("version") != 1
            or not isinstance(manifest.get("definition"), dict)):
        raise ValueError(f"Invalid split manifest: {path}")
    expected = hashlib.sha256(json.dumps(manifest["definition"], sort_keys=True).encode()).hexdigest()
    if manifest.get("identity") != expected:
        raise ValueError(f"Split identity does not match its definition: {path}")
    return manifest


def split_directory(config):
    """Use explicit OOD tags; assign random splits the next free number."""
    if config["data"].get("data_dir"):
        return Path(config["data"]["data_dir"])
    root = split_ratio_directory(config)
    identity = split_identity(config)
    data = config["data"]
    named = data.get("split_name")
    if named and (data["dataset"] != "buchwald_hartwig_ahneman" or not isinstance(named, str)
                  or not re.fullmatch(r"FullCV_(?:0[1-9]|10)|Test[1-4]|Plate[1-3]|Plate2_new|Halide_(?:Br|Cl|I)|Pyridyl|Nonpyridyl", named)):
        raise ValueError("data.split_name must select a supported official Buchwald-Hartwig Ahneman split")
    if named or data["split_method"] == "ood":
        tag = named or data["ood_tag"]
        label = "split_name" if named else "ood_tag"
        directory = root / tag
        if (directory / "split.json").is_file():
            if read_split_manifest(directory)["identity"] != identity:
                raise ValueError(f"data.{label}={directory.name!r} already belongs to a different split: {directory}. "
                                 f"Choose a different {label} for different OOD values or preparation settings")
        elif directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise ValueError(f"Split directory is occupied without a split manifest: {directory}")
        return directory
    prefix = "Random"
    selected = config["paths"].get("split_dir")
    if selected:
        candidate = Path(selected)
        if candidate.parent == root and (candidate / "split.json").is_file():
            if read_split_manifest(candidate)["identity"] == identity:
                return candidate
    numbers = []
    if root.is_dir():
        for path in sorted(root.iterdir()):
            match = re.fullmatch(re.escape(prefix) + r"([1-9]\d*)", path.name)
            if not match or not path.is_dir():
                continue
            numbers.append(int(match[1]))
            if (path / "split.json").is_file() and read_split_manifest(path)["identity"] == identity:
                return path
    return root / f"{prefix}{max(numbers, default=0) + 1}"


def saved_split_rows(config, frame_fingerprint):
    directory = split_directory(config)
    if not (directory / "split.json").is_file():
        return None
    manifest = read_split_manifest(directory)
    if manifest["frame_fingerprint"] != frame_fingerprint:
        raise ValueError(f"Source data changed for saved split {directory}; preserve it and use a new source path, "
                         "or remove this split directory to regenerate it")
    return manifest["row_indices"]


def save_split_manifest(config, frame_fingerprint, assignment):
    """Reserve the split directory under a lock before any CSV or tensor writes."""
    from src.features.extract_features import atomic_write

    root = local_path(split_ratio_directory(config))
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        directory = split_directory(config)
        path = directory / "split.json"
        if path.is_file():
            manifest = read_split_manifest(directory)
            if (manifest["frame_fingerprint"] != frame_fingerprint
                    or manifest["row_indices"] != assignment.row_indices):
                raise ValueError(f"Saved split does not match the current source rows: {directory}")
        else:
            manifest = {"version": 1, "identity": split_identity(config),
                        "definition": split_definition(config), "frame_fingerprint": frame_fingerprint,
                        "row_indices": assignment.row_indices}
            atomic_write(path, lambda temporary: temporary.write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"))
    config["paths"]["split_dir"] = str(directory)
    return directory


def select_data_directory(config):
    """Resolve a prepared split shared by training and evaluation."""
    if "embedding_dir" in config.get("evaluation", {}):
        raise ValueError("Replace evaluation.embedding_dir with data.data_dir pointing to the split directory")
    selected = config.get("data", {}).get("data_dir")
    if not selected:
        return config
    result = deepcopy(config)
    directory = Path(selected).expanduser()
    if not directory.is_absolute():
        directory = ROOT / directory
    directory = local_path(directory)
    if not (directory / "split.json").is_file():
        raise FileNotFoundError(f"Prepared split not found: {directory}/split.json. "
                                "Run python -m src.data.prepare_data --config configs/data.yaml first; "
                                "data.data_dir must stop at Random1 or the ood_tag directory, before the feature directory")
    manifest = read_split_manifest(directory)
    definition = manifest["definition"]
    prepared = manifest.get("prepared")
    if not prepared or prepared.get("version") != 1:
        raise ValueError(f"{directory} needs preparation metadata. "
                         "Run python -m src.data.prepare_data --config configs/data.yaml first")
    result["features"] = deepcopy(prepared["features"])
    result["data"]["dataset"] = definition["dataset"]
    if definition["split_method"] not in {"random", "ood"}:
        raise ValueError("Legacy task-ratio splits must be prepared again with split_method: ood, ood_type and ood_values")
    if definition.get("split_name") and definition["split_name"] != directory.name:
        raise ValueError(f"Prepared official directory name must match its data.split_name: {directory}")
    if definition["split_method"] == "ood" and definition.get("ood_tag", directory.name) != directory.name:
        raise ValueError(f"Prepared OOD directory name must match its data.ood_tag: {directory}")
    ratios = definition.get("random_split_ratios", definition.get("split_ratios"))
    result["data"].pop("split_ratios", None)
    result["data"].pop("legacy_validation_subset", None)
    result["data"].pop("random_validation_from_train", None)
    if definition.get("random_validation_from_train"):
        result["data"]["random_validation_from_train"] = True
    result["data"]["predefined_split"] = definition["split_method"] == "random" and ratios is None
    # Old prepared random splits intentionally reused 10% of train as validation.
    # Keep their membership/identity intact; new preparations never use this rule.
    if "split_ratios" in definition and ratios is not None and ratios[1] == 0:
        result["data"]["legacy_validation_subset"] = True
    result["data"]["split_seed"] = definition["seed"]
    result["data"]["split_min_task_size"] = definition["min_task_size"]
    if "split_name" in definition:
        result["data"]["split_name"] = definition["split_name"]
    else:
        result["data"].pop("split_name", None)
    for key in ("split_method", "task_fields", "categorical_conditions",
                "continuous_conditions", "processor", "sheet_name", "columns"):
        result["data"][key] = deepcopy(definition[key])
    if definition["split_method"] == "random":
        result["data"]["random_split_ratios"] = ratios
        result["data"].pop("ood_type", None)
        result["data"].pop("ood_tag", None)
        result["data"].pop("ood_values", None)
    else:
        result["data"].update(ood_type=definition["ood_type"], ood_tag=definition.get("ood_tag", directory.name),
                               ood_values=deepcopy(definition["ood_values"]))
    paths = result.setdefault("paths", {})
    for key in SOURCE_PATHS:
        paths.pop(key, None)
    paths.update(deepcopy(definition["source_paths"]))
    dataset_dir = directory.parent.parent if "_split_" in directory.parent.name else directory.parent
    result["paths"].update(data_root=str(dataset_dir.parent), split_dir=str(directory))
    result["data"]["data_dir"] = str(directory)
    return result
