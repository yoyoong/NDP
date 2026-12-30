from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

if __name__ == "__main__":
    from src.util.bootstrap import configure_cuda_from_cli
    configure_cuda_from_cli("preparation", "configs/data.yaml")

import torch
from torch.utils.data import DataLoader, Dataset
from src.data.context import configured_context
from src.data.splits import LEGACY_ROW_HOLDOUT, OOD_TASK_HOLDOUT

from ..util.artifacts import ROOT as PROJECT_DIR
from ..util.utils import lightning_imports
from ..features.extract_features import (
    CACHE_VERSION, feature_row_keys, feature_signature, resolve_feature_config,
)

pl, _, _ = lightning_imports()

MISSING_CATEGORY = "__NONE__"
GLOBAL_TASK_LABEL = "Global Task"
GLOBAL_TASK_ID = "task_" + hashlib.sha1(GLOBAL_TASK_LABEL.encode("utf-8")).hexdigest()[:12]
SPLIT_NAMES = ("train", "val", "test")
ZERO_VAL_TRAIN_SAMPLE_RATE = 0.10
PREDEFINED_SPLIT_COLUMN = "__predefined_split"
PREDEFINED_SOURCE_ROW_COLUMN = "__predefined_source_row"

DATASET_DIR = Path("/home/hongyuyang_cluster/dataset/")
HTE_DIR = Path("/home/hongyuyang_cluster/dataset/HTE")

COMMON_COLUMN_ALIASES: Dict[str, List[str]] = {
    "source_row": ["source_row", "row_id", "index", "Unnamed: 0", "Reaction_No"],
    "reaction": [
        "rxn",
        "reaction",
        "reaction_smiles",
        "reaction_smarts",
        "can_rxn_smiles",
    ],
    "electrophile": [
        "electrophile",
        "Reactant_1_Short_Hand",
        "Reactant_1_Name",
        "aryl_halide",
        "Aryl SMILES",
    ],
    "nucleophile": [
        "nucleophile",
        "Reactant_2_Name",
        "Reactant_2_Short_Hand",
        "boronic_acid",
        "Amine SMILES",
    ],
    "alcohol": ["alcohol", "alcohol_smiles", "substrate_SMILES"],
    "sulfonyl_fluoride": [
        "sulfonyl_fluoride",
        "sulfonyl_fluoride_smiles",
        "fluoride_SMILES",
    ],
    "product": ["product", "product_smiles"],
    "reagent": ["reagent", "reagent_smiles", "can_reagent_smi", "new_reagent_smi"],
    "catalyst": [
        "catalyst",
        "Catalyst SMILES",
        "Catalyst Name",
        "can_catalyst_smi",
        "new_catalyst_smi",
    ],
    "ligand": ["ligand", "Ligand_Short_Hand"],
    "base": [
        "base",
        "base_smiles",
        "Reagent_1_Short_Hand",
        "Base_Short_Hand",
        "Base SMILES",
    ],
    "solvent": [
        "solvent",
        "Solvent_1_Short_Hand",
        "Solvent SMILES",
        "can_solvent_smi",
        "new_solvent_smi",
    ],
    "additive": ["additive"],
    "yield": [
        "yield",
        "y",
        "output",
        "Product_Yield_PCT_Area_UV",
        "Yield (numerical)",
    ],
    "temperature": ["temperature", "temp", "Temperature_C", "new_temperature"],
    "time": ["time", "reaction_time", "Time_h", "new_time"],
}


DATASETS: Dict[str, Dict[str, Any]] = {
    **{
        name: {
            "aliases": [f"USPTO ({label})", f"uspto-{label}", label],
            "processor": "uspto_yield",
            "raw_data": DATASET_DIR / "USPTO_yields" / name / "train.csv",
            "predefined_split": True,
            "predefined_split_files": {
                split: DATASET_DIR / "USPTO_yields" / name / f"{split}.csv"
                for split in SPLIT_NAMES
            },
            "categorical_conditions": [],
            "continuous_conditions": [],
            "task_fields": ["reaction"],
            "yield_column": column,
            "invalid_smiles": "drop",
        }
        for name, label, column in [
            ("uspto_grams", "grams", "calc_yield_above"),
            ("uspto_subgrams", "subgrams", "calc_yield_below"),
        ]
    },
    "suzuki_miyaura_perera": {
        "aliases": ["suzuki", "perera"],
        "processor": "suzuki_perera",
        "raw_data": HTE_DIR / "Suzuki–Miyaura_Perera.xlsx",
        "processed_data": HTE_DIR / "Suzuki–Miyaura_Perera.processed.tsv",
        "categorical_conditions": ["ligand", "base", "solvent"],
        "continuous_conditions": ["temperature", "time"],
        "task_fields": ["electrophile", "nucleophile"],
    },
    "buchwald_hartwig_ahneman": {
        "aliases": ["buchwald", "ahneman", "buchwald_hartwig"],
        "processor": "buchwald_ahneman",
        "raw_data": HTE_DIR / "Buchwald–Hartwig_Ahneman.xlsx",
        "sheet_name": "FullCV_01",
        "categorical_conditions": ["ligand", "base", "additive"],
        "continuous_conditions": [],
        "task_fields": ["electrophile", "nucleophile"],
    },
    "buchwald_hartwig_rinehart": {
        "aliases": ["rinehart", "lucid_somnambulist", "roche_2023"],
        "processor": "buchwald_rinehart",
        "raw_data": HTE_DIR / "Buchwald-Hartwig_Rinehart.processed.csv",
        "categorical_conditions": ["catalyst", "base", "solvent"],
        "continuous_conditions": [],
        "task_fields": ["electrophile", "nucleophile"],
    },
    "buchwald_hartwig_neves": {
        "aliases": ["neves", "jnj_hte_2024"],
        "processor": "buchwald_neves",
        "raw_data": HTE_DIR / "BH_HTE_Curated_Dataset" / "BH_HTE_Curated_Dataset_v20260219.csv",
        "reagent_dictionary": HTE_DIR / "BH_HTE_Curated_Dataset" / "reagent_dictionary.csv",
        "categorical_conditions": ["catalyst", "base", "solvent"],
        "continuous_conditions": [],
        "task_fields": ["electrophile", "nucleophile"],
    },
    "deoxyfluorination_nielsen": {
        "aliases": ["deoxyf_nielsen", "deoxyfluorination", "nielsen"],
        "processor": "deoxyfluorination_nielsen",
        "raw_data": HTE_DIR / "Deoxyf_Nielsen.csv",
        "processed_data": HTE_DIR / "Deoxyf_Nielsen.processed.csv",
        "categorical_conditions": ["base"],
        "continuous_conditions": [],
        "task_fields": ["alcohol", "sulfonyl_fluoride"],
    },
    "reaxys_multicondi_yield": {
        "aliases": ["reaxys", "reaxys_multicondi", "reaxys-multicondi-yield"],
        "processor": "reaxys_multicondi_yield",
        "raw_data": DATASET_DIR / "Reaxys-MultiCondi-Yield" / "Reaxys-MultiCondi-Yield.csv",
        # Keep reaction-task and random-row artefacts separate.  This also
        # prevents checkpoints from the former predefined/pointwise workflow
        # from being picked up by the new reaction-task evaluation.
        "always_method_subdir": True,
        "train_only_categorical_vocab": True,
        "use_context": False,
        # Thousands of reaction tasks cannot be rendered as one subplot per
        # task. Evaluation pools their predictions by context percentage.
        "pooled_task_evaluation": True,
        "categorical_conditions": ["reagent", "catalyst", "solvent"],
        "continuous_conditions": [],
        "task_fields": ["reaction"],
        "task_core_strategy": "reaction",
    },
}


def _dataset_key(label: str) -> str:
    normalised = _normalise_name(label)
    for key, spec in DATASETS.items():
        if normalised in {_normalise_name(key), *(_normalise_name(a) for a in spec.get("aliases", []))}:
            return key
    raise KeyError(f"Unknown data.dataset={label!r}. Available datasets: {sorted(DATASETS)}")


def resolve_dataset_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Expand a dataset label into paths, columns and condition metadata.

    Explicit YAML values are retained as overrides, except that random splits
    always disable context and fine-tuning in training, validation and evaluation.
    Omitted Context settings select ordinary prediction; explicit Context
    settings retain the historical OOD opt-in behavior.
    """
    from src.data.splits import select_data_directory
    resolved = resolve_feature_config(select_data_directory(config))
    data = resolved.setdefault("data", {})
    dataset = _dataset_key(str(data.get("dataset")))
    spec = DATASETS[dataset]
    split_method = str(data.get("split_method", "random"))
    if split_method not in {"random", "ood"}:
        raise ValueError("data.split_method must be random or ood; use data.ood_type: reactants "
                         "instead of substrate and specify data.ood_values")
    if "split_ratios" in data:
        raise ValueError("Rename data.split_ratios to data.random_split_ratios (used only for random)")
    data.pop("task_axis", None)
    if split_method == "ood":
        from src.data.ood import resolve_ood_settings
        resolve_ood_settings(data)
        data["task_fields"] = (list(spec["task_fields"]) if data["ood_type"] == "reactants"
                               else [data["ood_type"]])
        data["split_seed"] = 0  # Explicit OOD membership is independent of RNG seeds.
    else:
        data.setdefault("random_split_ratios", [.7, .15, .15])
        data["task_fields"] = list(spec["task_fields"])
        if not data.get("data_dir"):
            data["split_seed"] = int(resolved["seed"])
    data["dataset"] = dataset
    data["split_method"] = split_method
    data.setdefault("random_split_num", 1)
    count = data["random_split_num"]
    if split_method == "random" and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
        raise ValueError("data.random_split_num must be a positive integer")
    if not isinstance(data.get("random_validation_from_train", False), bool):
        raise ValueError("data.random_validation_from_train must be true or false")
    if spec.get("predefined_split", False):
        if split_method != "random":
            raise ValueError(
                f"Dataset {dataset} has source-provided train/val/test files and only "
                "supports data.split_method='random'"
            )
        data["predefined_split"] = True
    else:
        data.setdefault("predefined_split", False)
    # Legacy row-level settings no longer control task construction.
    data.pop("pointwise_mode", None)
    data.pop("row_batch_size", None)
    data.setdefault(
        "train_only_categorical_vocab",
        bool(spec.get("train_only_categorical_vocab", False)),
    )
    data.setdefault(
        "pooled_task_evaluation",
        bool(spec.get("pooled_task_evaluation", False)),
    )
    if split_method == "random":
        data["use_context"] = False
        if data.get("random_validation_from_train") and not data["predefined_split"]:
            data["train_only_categorical_vocab"] = True
    else:
        data.setdefault("use_context", any(key in data for key in (
            "context_type", "context_num", "context_percentages", "context_ratios")))
    if not data["use_context"]:
        data["min_context"] = 0
        if not any(key in data for key in ("context_num", "context_percentages", "context_ratios")):
            data["context_num"] = [0]
    data.setdefault("processor", spec["processor"])
    if "yield_column" in spec:
        data.setdefault("yield_column", spec["yield_column"])
        data.setdefault("invalid_smiles", spec["invalid_smiles"])
    data.setdefault("sheet_name", spec.get("sheet_name", 0))
    data.setdefault("columns", copy.deepcopy(COMMON_COLUMN_ALIASES))
    for kind in ("categorical_conditions", "continuous_conditions"):
        if resolved["features"].get(kind) is not None:
            data.setdefault(kind, list(resolved["features"][kind]))
    data.setdefault(
        "categorical_conditions",
        list(spec["categorical_conditions"]),
    )
    data.setdefault("continuous_conditions", list(spec["continuous_conditions"]))
    data.setdefault(
        "task_core_strategy",
        spec.get("task_core_strategy", "reaction"),
    )
    if not data.get("task_fields") or isinstance(data["task_fields"], str):
        raise ValueError("data.task_fields must be a nonempty list of column names")
    data.setdefault("min_context", 1)
    kind, values = configured_context(resolved)
    _, validation_values = configured_context(resolved, validation=True)
    data.update(context_type=kind, context_num=values)
    training = resolved.setdefault("training", {})
    data.setdefault("task_batch_size", training.get("task_batch_size", 1))
    training["validation_context_num"] = validation_values
    for key in ("context_percentages", "context_ratios"):
        data.pop(key, None)
    training.pop("validation_context_percentages", None)
    paths = resolved.setdefault("paths", {})
    paths.setdefault("raw_data", str(spec["raw_data"]))
    if spec.get("predefined_split_files") is not None:
        # Older saved configs used generated-data directories for source files.
        # Those inputs now live with the other read-only original datasets.
        old_source_dir = PROJECT_DIR / "data" / dataset
        if Path(paths["raw_data"]) == old_source_dir / "train.csv":
            paths["raw_data"] = str(spec["raw_data"])
        old_split_files = {name: str(old_source_dir / f"{name}.csv") for name in SPLIT_NAMES}
        if paths.get("predefined_split_files") == old_split_files:
            paths.pop("predefined_split_files")
        paths.setdefault(
            "predefined_split_files",
            {
                name: str(path)
                for name, path in spec["predefined_split_files"].items()
            },
        )
    if spec.get("processed_data") is not None:
        paths.setdefault("processed_data", str(spec["processed_data"]))
    if spec.get("reagent_dictionary") is not None:
        paths.setdefault("reagent_dictionary", str(spec["reagent_dictionary"]))
    data_root = Path(paths.get("data_root", PROJECT_DIR / "data"))
    paths["data_root"] = str(data_root if data_root.is_absolute() else PROJECT_DIR / data_root)
    from src.data.splits import artifact_stages, split_directory
    previous_split_id = data.get("split_id", split_method)
    artifact_dir = split_directory(resolved)
    dataset_dir = Path(paths["data_root"]) / dataset
    relative_split = artifact_dir.relative_to(dataset_dir)
    previous_group = data.get("split_group")
    data["split_group"] = artifact_dir.parent.name if artifact_dir.parent != dataset_dir else None
    data["split_id"] = artifact_dir.name
    paths["split_dir"] = str(artifact_dir)
    for key, root in (("experiment_dir", "output_root"), ("output_dir", "output_root"),
                      ("checkpoint_dir", "checkpoint_root")):
        base = Path(paths.get(root, PROJECT_DIR / ("checkpoints" if root == "checkpoint_root" else "outputs"))) / dataset
        if "run_version" in paths and key in paths:
            continue
        previous_paths = {base / split_method, base / previous_split_id}
        if previous_group:
            previous_paths.add(base / previous_group / previous_split_id)
        if key not in paths or Path(paths[key]) in previous_paths:
            paths[key] = str(base / relative_split)
    paths.pop("embedding_cache", None)
    paths.pop("split_file", None)
    paths.pop("feature_bank", None)
    method = data["representation"]
    # Recompute derived paths even for saved configs using the former layout.
    paths["embedding_caches"] = {
        name: str(artifact_dir / method / f"{name}.pt")
        for name in artifact_stages(resolved)
    }
    paths["split_csvs"] = {
        name: str(artifact_dir / f"{name}.csv")
        for name in artifact_stages(resolved)
    }
    resolved.setdefault("evaluation", {}).setdefault(
        "checkpoint", str(Path(paths["checkpoint_dir"]) / "best.ckpt")
    )
    if "experiment_name" in resolved:
        from src.util.artifacts import validate_experiment_name, versioned_name
        experiment = validate_experiment_name(resolved["experiment_name"])
        paths.setdefault("split_output_dir", paths["output_dir"])
        if paths.get("run_version") != experiment:
            paths["output_dir"] = str(Path(paths["split_output_dir"]) / experiment)
            paths["experiment_dir"] = paths["output_dir"]
        checkpoint_dir = Path(paths["checkpoint_dir"])
        defaults = {None, str(checkpoint_dir / "best.ckpt"),
                    str(checkpoint_dir / versioned_name("best.ckpt", paths.get("run_version", "")))}
        if resolved["evaluation"]["checkpoint"] in defaults:
            resolved["evaluation"]["checkpoint"] = str(checkpoint_dir / versioned_name("best.ckpt", experiment))

    return resolved


def context_percentages(config: Mapping[str, Any], section: str = "data") -> List[float]:
    """Legacy percentage-only API; count callers use configured_context."""
    if config["data"].get("split_method") == "random" or not config["data"].get("use_context", True):
        return [0.0]
    kind, values = configured_context(config, validation=section == "training")
    if kind != "percentages":
        raise ValueError("Count-based Context cannot be represented by a task-independent percentage")
    return values


def _normalise_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def resolve_column(
    columns: Iterable[str], aliases: Sequence[str], required: bool = False
) -> Optional[str]:
    normalised = {_normalise_name(column): column for column in columns}
    for alias in aliases:
        if _normalise_name(alias) in normalised:
            return normalised[_normalise_name(alias)]
    if required:
        raise KeyError(f"None of {list(aliases)} found in columns: {list(columns)}")
    return None


def read_table(path: str | Path, sheet_name: str | int = 0) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if path.suffix.lower() in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def _merge_raw_metadata(processed: pd.DataFrame, raw: pd.DataFrame, aliases: Mapping[str, List[str]]) -> pd.DataFrame:
    """Restore condition columns when a processed file only contains rxn/y.

    The supplied Perera TSV stores the zero-based Excel row in ``Unnamed: 0``.
    A key-based fallback also supports already named source-row columns.
    """
    source_col = resolve_column(processed.columns, aliases.get("source_row", []))
    if source_col is not None:
        numeric = pd.to_numeric(processed[source_col], errors="coerce")
        if numeric.notna().all() and numeric.between(0, len(raw) - 1).all():
            aligned = raw.iloc[numeric.astype(int).to_numpy()].reset_index(drop=True)
            merged = processed.reset_index(drop=True).copy()
            for column in aligned.columns:
                if column not in merged.columns:
                    merged[column] = aligned[column].to_numpy()
            merged["source_row"] = numeric.astype(int).to_numpy()
            return merged

    raw_source = resolve_column(raw.columns, aliases.get("source_row", []))
    if source_col is None or raw_source is None:
        raise ValueError("Cannot align processed reactions to raw condition metadata: no source-row column")
    return processed.merge(raw, left_on=source_col, right_on=raw_source, validate="one_to_one")


def _buchwald_product(aryl_halide: str, aniline: str) -> str:
    """Build the C-N coupling product by replacing aryl Cl/Br/I with aniline N."""
    try:
        from rdkit import Chem
    except ImportError as error:
        raise RuntimeError("RDKit is required to construct Buchwald-Hartwig reaction products") from error

    aryl = Chem.MolFromSmiles(aryl_halide)
    amine = Chem.MolFromSmiles(aniline)
    if aryl is None or amine is None:
        raise ValueError(f"Invalid Buchwald reactants: {aryl_halide!r}, {aniline!r}")
    halogens = [atom for atom in aryl.GetAtoms() if atom.GetAtomicNum() in {17, 35, 53}]
    nitrogens = [atom for atom in amine.GetAtoms() if atom.GetAtomicNum() == 7 and atom.GetTotalNumHs() > 0]
    if len(halogens) != 1 or len(nitrogens) != 1 or halogens[0].GetDegree() != 1:
        raise ValueError(f"Expected one aryl halide and one reactive amine N: {aryl_halide!r}")
    halogen_index = halogens[0].GetIdx()
    aryl_carbon_index = halogens[0].GetNeighbors()[0].GetIdx()
    combined = Chem.CombineMols(aryl, amine)
    editable = Chem.RWMol(combined)
    nitrogen_index = aryl.GetNumAtoms() + nitrogens[0].GetIdx()
    editable.AddBond(aryl_carbon_index, nitrogen_index, Chem.BondType.SINGLE)
    editable.RemoveAtom(halogen_index)
    product = editable.GetMol()
    Chem.SanitizeMol(product)
    return Chem.MolToSmiles(product, canonical=True)


def _prepare_buchwald_ahneman(frame: pd.DataFrame, aliases: Mapping[str, List[str]]) -> pd.DataFrame:
    ligand = resolve_column(frame.columns, aliases["ligand"], required=True)
    additive = resolve_column(frame.columns, aliases["additive"], required=True)
    base = resolve_column(frame.columns, aliases["base"], required=True)
    aryl_halide = resolve_column(frame.columns, ["Aryl halide", *aliases["electrophile"]], required=True)
    output = resolve_column(frame.columns, aliases["yield"], required=True)
    aniline = "Cc1ccc(N)cc1"
    products = {
        value: _buchwald_product(str(value), aniline)
        for value in sorted(frame[aryl_halide].dropna().astype(str).unique())
    }
    prepared = pd.DataFrame({
        "source_row": np.arange(len(frame), dtype=np.int64),
        "electrophile": frame[aryl_halide].astype(str),
        "nucleophile": "4-methylaniline",
        # Constant catalyst in the authors' Ahneman reaction preprocessing.
        "catalyst": "O=S(=O)(O[Pd]1~[NH2]C2C=CC=CC=2C2C=CC=CC1=2)C(F)(F)F",
        "ligand": frame[ligand],
        "base": frame[base],
        "additive": frame[additive],
        "yield": frame[output],
    })
    prepared["product"] = prepared["electrophile"].map(products)
    prepared["reaction_core"] = (
        prepared["electrophile"] + "." + aniline + ">>" + prepared["product"]
    )
    prepared["reaction"] = prepared["reaction_core"]
    return prepared


def _canonicalize_smiles(values: pd.Series, semantic: str) -> pd.Series:
    """Canonicalize a SMILES column while preserving row order and multiplicity."""
    try:
        from rdkit import Chem
    except ImportError as error:
        raise RuntimeError("RDKit is required to canonicalize reaction SMILES") from error

    text = values.astype(str).str.strip()
    canonical: Dict[str, str] = {}
    invalid: List[str] = []
    for value in text.unique():
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            invalid.append(value)
        else:
            canonical[value] = Chem.MolToSmiles(molecule, canonical=True)
    if invalid:
        preview = invalid[:5]
        raise ValueError(f"Invalid {semantic} SMILES ({len(invalid)} unique): {preview}")
    return text.map(canonical)


def _prepare_buchwald_rinehart(
    frame: pd.DataFrame, aliases: Mapping[str, List[str]]
) -> pd.DataFrame:
    """Prepare the Roche/Rinehart Buchwald-Hartwig subset for task learning."""
    columns = {
        semantic: resolve_column(frame.columns, aliases[semantic], required=True)
        for semantic in [
            "electrophile",
            "nucleophile",
            "product",
            "catalyst",
            "base",
            "solvent",
            "yield",
        ]
    }
    prepared = pd.DataFrame({
        "source_row": np.arange(len(frame), dtype=np.int64),
        **{semantic: frame[column] for semantic, column in columns.items()},
    })
    for semantic in ["electrophile", "nucleophile", "product"]:
        prepared[semantic] = _canonicalize_smiles(prepared[semantic], semantic)
    for semantic in ["catalyst", "base", "solvent"]:
        prepared[semantic] = prepared[semantic].astype(str).str.strip()
    prepared["reaction_core"] = (
        prepared["electrophile"] + "." + prepared["nucleophile"] + ">>" + prepared["product"]
    )
    prepared["reaction"] = prepared["reaction_core"]
    return prepared


def _prepare_deoxyfluorination_nielsen(
    frame: pd.DataFrame, aliases: Mapping[str, List[str]]
) -> pd.DataFrame:
    """Prepare Nielsen alcohol/sulfonyl-fluoride pairs as four-base tasks."""
    columns = {
        semantic: resolve_column(frame.columns, aliases[semantic], required=True)
        for semantic in ["alcohol", "sulfonyl_fluoride", "product", "base", "yield"]
    }
    source_column = resolve_column(frame.columns, aliases["source_row"])
    source_rows = (
        frame[source_column]
        if source_column is not None
        else pd.Series(np.arange(len(frame), dtype=np.int64), index=frame.index)
    )
    prepared = pd.DataFrame({
        "source_row": source_rows,
        **{semantic: frame[column] for semantic, column in columns.items()},
    })
    for semantic in ["alcohol", "sulfonyl_fluoride", "product", "base"]:
        prepared[semantic] = _canonicalize_smiles(prepared[semantic], semantic)
    prepared["reaction_core"] = (
        prepared["alcohol"]
        + "."
        + prepared["sulfonyl_fluoride"]
        + ">>"
        + prepared["product"]
    )
    prepared["reaction"] = prepared["reaction_core"]
    return prepared


def _parse_continuous_condition(value: Any) -> float:
    """Convert scalar, range, or multi-stage condition text to one numeric value.

    Reaxys contains values such as ``"0 - 20"`` and ``"0; 20"``. Their
    arithmetic mean is a deterministic scalar representation; genuinely missing
    or non-numeric values remain NaN and are imputed from the training split.
    """
    if pd.isna(value):
        return float("nan")
    if isinstance(value, (int, float, np.number)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else float("nan")
    text = str(value).strip()
    if not text:
        return float("nan")
    # A spaced hyphen is a range separator, not the sign of the second value.
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", ";", text)
    numbers = re.findall(
        r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
        text,
    )
    if not numbers:
        return float("nan")
    values = np.asarray([float(number) for number in numbers], dtype=np.float64)
    return float(values.mean()) if np.isfinite(values).all() else float("nan")


def _prepare_reaxys_multicondi_yield(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare the merged Reaxys data for random or reaction-based OOD splitting."""
    required = {
        "reaction": "can_rxn_smiles",
        "reagent": "new_reagent_smi",
        "catalyst": "new_catalyst_smi",
        "solvent": "new_solvent_smi",
        "time": "new_time",
        "temperature": "new_temperature",
        "yield": "Yield (numerical)",
    }
    missing = [column for column in required.values() if column not in frame]
    if missing:
        raise KeyError(f"Reaxys-MultiCondi-Yield is missing required columns: {missing}")
    prepared = pd.DataFrame(
        {
            "source_row": np.arange(len(frame), dtype=np.int64),
            **{semantic: frame[column] for semantic, column in required.items()},
        }
    )
    prepared["reaction"] = prepared["reaction"].astype(str).str.strip()
    if prepared["reaction"].eq("").any():
        raise ValueError("Reaxys-MultiCondi-Yield contains empty can_rxn_smiles values")
    prepared["time"] = prepared["time"].map(_parse_continuous_condition)
    prepared["temperature"] = prepared["temperature"].map(_parse_continuous_condition)
    prepared["reaction_core"] = prepared["reaction"]
    return prepared


def _assign_task_cores(
    frame: pd.DataFrame, task_fields: Sequence[str], strategy: str
) -> pd.DataFrame:
    """Attach one structural embedding source to every configurable task."""
    frame = frame.copy()
    if strategy == "reaction":
        if "reaction_core" in frame:
            frame["task_core"] = frame["reaction_core"]
        return frame
    if strategy != "identity_smiles":
        raise ValueError(f"Unknown data.task_core_strategy={strategy!r}")
    if not task_fields:
        raise ValueError("identity_smiles task cores require at least one task field")

    components: List[pd.Series] = []
    for semantic in task_fields:
        if semantic not in frame:
            raise KeyError(f"Task-core field {semantic!r} is not present in the prepared data")
        canonical = _canonicalize_smiles(frame[semantic], semantic)
        frame[semantic] = canonical
        components.append(canonical)
    task_smiles = pd.concat(components, axis=1).agg(".".join, axis=1)
    # RXNFP expects reaction syntax. An identity reaction preserves the unseen
    # reagent structure as the task-level input without exposing its yields.
    frame["task_core"] = task_smiles + ">>" + task_smiles
    return frame


def load_reaction_frame(
    config: Mapping[str, Any], *, for_features: bool = False, source_frame: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, str], List[str]]:
    """Load source chemistry; feature preparation bypasses task grouping/filtering."""
    config = resolve_dataset_config(config)
    paths = config["paths"]
    aliases = config["data"]["columns"]
    processed_path = Path(paths["processed_data"]) if paths.get("processed_data") else None
    raw_path = Path(paths["raw_data"])
    sheet_name = config["data"].get("sheet_name", 0)
    if config["data"].get("predefined_split", False):
        if source_frame is not None:
            raise ValueError("source_frame cannot replace source-provided train/val/test files")
        split_files = paths.get("predefined_split_files", {})
        missing_splits = [name for name in SPLIT_NAMES if name not in split_files]
        if missing_splits:
            raise KeyError(f"paths.predefined_split_files is missing entries: {missing_splits}")
        split_frames = []
        for name in SPLIT_NAMES:
            split_frame = read_table(split_files[name], sheet_name=sheet_name)
            split_frame[PREDEFINED_SPLIT_COLUMN] = name
            split_frame[PREDEFINED_SOURCE_ROW_COLUMN] = np.arange(
                len(split_frame), dtype=np.int64
            )
            split_frames.append(split_frame)
        frame = pd.concat(split_frames, ignore_index=True)
    elif source_frame is not None:
        frame = source_frame.copy()
    else:
        frame = (
            read_table(processed_path)
            if processed_path is not None and processed_path.exists()
            else read_table(raw_path, sheet_name=sheet_name)
        )

    if config["data"].get("processor") == "buchwald_ahneman":
        frame = _prepare_buchwald_ahneman(frame, aliases)
    elif config["data"].get("processor") == "buchwald_rinehart":
        frame = _prepare_buchwald_rinehart(frame, aliases)
    elif config["data"].get("processor") == "buchwald_neves":
        from src.data.buchwald_neves import prepare_buchwald_neves
        frame = prepare_buchwald_neves(frame, read_table(paths["reagent_dictionary"]))
    elif config["data"].get("processor") == "deoxyfluorination_nielsen":
        frame = _prepare_deoxyfluorination_nielsen(frame, aliases)
    elif config["data"].get("processor") == "reaxys_multicondi_yield":
        frame = _prepare_reaxys_multicondi_yield(frame)
    elif config["data"].get("processor") == "uspto_yield":
        from .uspto import prepare_uspto_yield
        frame = prepare_uspto_yield(frame, config["data"]["yield_column"],
                                    config["data"]["invalid_smiles"])

    task_fields = config["data"].get("task_fields", ["electrophile", "nucleophile"])
    required_semantics = [*task_fields, *config["data"]["categorical_conditions"]]
    if raw_path.exists() and any(resolve_column(frame.columns, aliases.get(key, [key])) is None for key in required_semantics):
        frame = _merge_raw_metadata(frame, read_table(raw_path, sheet_name=sheet_name), aliases)

    resolved: Dict[str, str] = {}
    for semantic in dict.fromkeys([
        "source_row", "source_id", "reaction", "electrophile", "nucleophile", "alcohol",
        "sulfonyl_fluoride", "product",
        "reagent", "catalyst", "ligand", "base", "solvent", "additive", "yield", "temperature", "time",
        *task_fields,
    ]):
        column = resolve_column(frame.columns, aliases.get(semantic, [semantic]))
        if column is not None:
            resolved[semantic] = column

    required = ["reaction"] if for_features else ["reaction", "yield", *task_fields, *config["data"]["categorical_conditions"]]
    for semantic in required:
        if semantic not in resolved:
            raise KeyError(f"Required semantic column '{semantic}' was not detected. Resolved: {resolved}")

    clean = pd.DataFrame(index=frame.index)
    clean.attrs.update(copy.deepcopy(frame.attrs))
    for semantic, column in resolved.items():
        clean[semantic] = frame[column]
    if "reaction_core" in frame:
        clean["reaction_core"] = frame["reaction_core"]
    if "task_core" in frame:
        clean["task_core"] = frame["task_core"]
    for marker in [PREDEFINED_SPLIT_COLUMN, PREDEFINED_SOURCE_ROW_COLUMN]:
        if marker in frame:
            clean[marker] = frame[marker].to_numpy()
    clean["source_row"] = clean.get("source_row", pd.Series(frame.index, index=frame.index))
    clean["reaction"] = clean["reaction"].astype(str)
    if "product" not in clean:
        clean["product"] = clean["reaction"].str.rsplit(">", n=1).str[-1]

    # Record source chemistry before task-specific canonicalization or filtering.
    # Labels, numerical conditions and grouping settings do not enter these IDs.
    clean["__feature_row_key"] = feature_row_keys(clean, config)
    if for_features:
        if clean.empty:
            raise ValueError("Cannot extract features from an empty dataset")
        return clean.reset_index(drop=True), resolved, []

    clean = _assign_task_cores(
        clean, task_fields, str(config["data"].get("task_core_strategy", "reaction")),
    )

    for column in [*task_fields, *config["data"]["categorical_conditions"]]:
        clean[column] = clean[column].fillna(MISSING_CATEGORY).astype(str)

    raw_y = pd.to_numeric(clean["yield"], errors="coerce")
    if raw_y.isna().any():
        raise ValueError(f"Yield contains {int(raw_y.isna().sum())} non-numeric/missing values")
    scale = 100.0 if float(raw_y.max()) > 1.5 else 1.0
    clean["yield"] = (raw_y / scale).clip(0.0, 1.0)

    requested_continuous = config["data"].get("continuous_conditions", [])
    continuous = [name for name in requested_continuous if name in clean]
    for name in continuous:
        clean[name] = clean[name].map(_parse_continuous_condition)

    clean["task_label"] = clean[task_fields].astype(str).agg(" || ".join, axis=1)
    clean["task_id"] = clean["task_label"].map(
        lambda text: "task_" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    )
    min_size = int(config["data"].get("min_task_size", 1))
    if config["data"]["split_method"] != "random":
        sizes = clean.groupby("task_id")["task_id"].transform("size")
        clean = clean.loc[sizes >= min_size]
    clean = clean.reset_index(drop=True)
    if clean.empty:
        raise ValueError(f"No tasks have at least min_task_size={min_size} observations")
    return clean, resolved, continuous


def _lhs_components(reaction: str) -> set[str]:
    return {part for part in reaction.split(">>", 1)[0].split(".") if part}


def _heavy_atom_count(smiles: str) -> int:
    try:
        from rdkit import Chem
        molecule = Chem.MolFromSmiles(smiles)
        return molecule.GetNumHeavyAtoms() if molecule is not None else 0
    except ImportError:
        return sum(character.isalpha() and character.isupper() for character in smiles)


def _substrate_for_label(
    frame: pd.DataFrame, semantic: str, label: str, global_common: set[str]
) -> str:
    component_sets = [_lhs_components(rxn) for rxn in frame.loc[frame[semantic] == label, "reaction"]]
    common = reduce(set.intersection, component_sets) - global_common
    # A substrate label that occurs in only one task has both substrates in its
    # intersection. Its own molecule is more specific to this semantic label,
    # whereas the partner is shared by several labels (e.g. the common bromide in
    # the three reverse-orientation Perera tasks).
    def specificity(value: str) -> int:
        present = frame["reaction"].map(lambda reaction: value in _lhs_components(reaction))
        return int(frame.loc[present, semantic].nunique())

    candidates = sorted(
        common,
        key=lambda value: (specificity(value), -_heavy_atom_count(value), -len(value)),
    )
    if not candidates:
        raise ValueError(f"Could not infer substrate SMILES for {semantic}={label!r}")
    return candidates[0]


def infer_reaction_cores(frame: pd.DataFrame) -> Dict[str, str]:
    """Resolve legacy task-level RXNFP inputs or Perera substrate cores.

    Modern task datasets use per-row feature-bank cores instead: a group such
    as a catalyst task need not have a unique substrate/product structure.

    Components invariant over the complete dataset (catalyst, water and internal
    standard in this dataset) are removed. Intersections by substrate label then
    isolate the corresponding substrate molecule independent of conditions.
    """
    core_column = "task_core" if "task_core" in frame else "reaction_core"
    if core_column in frame:
        cores: Dict[str, str] = {}
        for task_id, group in frame.groupby("task_id", sort=True):
            values = group[core_column].dropna().astype(str).unique()
            if len(values) != 1:
                raise ValueError(
                    f"Task {task_id} has {len(values)} structural cores; expected one"
                )
            cores[task_id] = values[0]
        return cores

    all_sets = [_lhs_components(rxn) for rxn in frame["reaction"]]
    global_common = reduce(set.intersection, all_sets)
    electrophiles = {
        label: _substrate_for_label(frame, "electrophile", label, global_common)
        for label in sorted(frame["electrophile"].unique())
    }
    nucleophiles = {
        label: _substrate_for_label(frame, "nucleophile", label, global_common)
        for label in sorted(frame["nucleophile"].unique())
    }
    cores: Dict[str, str] = {}
    for task_id, group in frame.groupby("task_id", sort=True):
        first = group.iloc[0]
        product = str(first["product"])
        if group["product"].nunique() != 1:
            raise ValueError(f"Task {task_id} has multiple products; cannot define one reaction core")
        cores[task_id] = f"{electrophiles[first['electrophile']]}.{nucleophiles[first['nucleophile']]}>>{product}"
    return cores


def resolve_split_ratios(config: Mapping[str, Any]) -> Tuple[List[float], List[float]]:
    """New random splits are disjoint; preserve old prepared memberships on read."""
    data = config["data"]
    if data.get("predefined_split", False) or data["split_method"] == "ood":
        return [], []
    from src.data.splits import split_ratio_name
    split_ratio_name(config)  # Validate types, finite values and allocation.
    requested = [float(value) for value in data["random_split_ratios"]]
    effective = list(requested)
    if data.get("random_validation_from_train"):
        if requested[1] != 0:
            raise ValueError("Use random_validation_from_train only with a zero middle ratio")
        effective[1] = requested[0] * ZERO_VAL_TRAIN_SAMPLE_RATE
        effective[0] -= effective[1]
    elif data.get("legacy_validation_subset"):
        effective[1] = effective[0] * ZERO_VAL_TRAIN_SAMPLE_RATE
    return requested, effective


def _partition_indices(count: int, ratios: Sequence[float], seed: int) -> Dict[str, List[int]]:
    positive_splits = sum(value > 0.0 for value in ratios)
    if count < positive_splits:
        raise ValueError(
            f"Cannot create {positive_splits} non-empty splits from only {count} items"
        )

    raw_counts = np.asarray(ratios, dtype=np.float64) * count
    counts = np.floor(raw_counts).astype(np.int64)
    for index in np.argsort(-(raw_counts - counts), kind="stable")[: count - int(counts.sum())]:
        counts[index] += 1

    # Rounding can leave a small positive split empty. Move one item from the
    # largest viable donor while preserving the total exactly.
    for index, ratio in enumerate(ratios):
        if ratio > 0.0 and counts[index] == 0:
            donors = [i for i, value in enumerate(counts) if value > 1]
            if not donors:
                raise ValueError(f"Not enough items for split ratios {list(ratios)}")
            donor = max(donors, key=lambda i: counts[i])
            counts[donor] -= 1
            counts[index] += 1

    order = np.random.default_rng(seed).permutation(count)
    result: Dict[str, List[int]] = {}
    start = 0
    for name, size in zip(SPLIT_NAMES, counts):
        stop = start + int(size)
        result[name] = order[start:stop].astype(int).tolist()
        start = stop
    return result


@dataclass(frozen=True)
class SplitAssignment:
    row_indices: Dict[str, List[int]]
    task_ids: Dict[str, List[str]]
    requested_ratios: List[float]
    effective_ratios: List[float]
    holdout_source: Optional[str] = None


def yield_validation_holdout(indices, task_ids, seed):
    """Reserve ceil(10% of eligible training tasks) and keep their rows together."""
    train = indices["train"]
    labels = np.asarray(task_ids)[train]
    # Sorted IDs give each task the same chance, independent of row order or size.
    tasks, sizes = np.unique(labels, return_counts=True)
    if len(tasks) < 2:
        raise ValueError("OOD yield validation needs at least two training tasks after min_task_size filtering")
    count = (len(tasks) + 9) // 10
    # A single validation task must contain enough rows for pooled R².
    candidates = tasks[sizes >= 2] if count == 1 else tasks
    if not len(candidates):
        raise ValueError("OOD yield validation needs a task with at least two validation rows for R²")
    held = set(np.random.default_rng(seed).choice(candidates, size=count, replace=False))
    return {"train": [i for i, task in zip(train, labels) if task not in held],
            "val": [i for i, task in zip(train, labels) if task in held],
            "test": list(indices["test"])}


def _legacy_row_holdout(indices, seed):
    """Reconstruct validation membership only when evaluating a row-selected checkpoint."""
    train = indices["train"]
    if len(train) < 3:
        raise ValueError("Yield holdout needs at least one training row and two validation rows for R²")
    count = max(2, (len(train) + 9) // 10)
    held = set(np.random.default_rng(seed).choice(train, size=count, replace=False))
    return {"train": [i for i in train if i not in held],
            "val": [i for i in train if i in held], "test": list(indices["test"])}


def split_metadata(config: Mapping[str, Any], assignment: SplitAssignment) -> Dict[str, Any]:
    """Report whether validation is independent, absent, legacy, or aliases test."""
    data = config["data"]
    rows = {name: set(indices) for name, indices in assignment.row_indices.items()}
    holdout = assignment.holdout_source
    source = holdout or (
        "none" if not rows["val"] else
        "test" if data["split_method"] == "ood" else
        "training_subset_10_percent" if data.get("legacy_validation_subset") else
        "independent_split"
    )
    metadata = {
        "validation_source": source,
        "validation_sampling_unit": "task" if source in {"test", OOD_TASK_HOLDOUT} else "row",
        "train_validation_overlap_rows": len(rows["train"] & rows["val"]),
        "train_test_overlap_rows": len(rows["train"] & rows["test"]),
        "validation_test_overlap_rows": len(rows["val"] & rows["test"]),
    }
    if holdout:
        metadata["validation_split_seed"] = int(config["seed"])
    if holdout == OOD_TASK_HOLDOUT:
        tasks = assignment.task_ids
        metadata["validation_task_ids"] = tasks["val"]
        metadata["train_validation_overlap_tasks"] = len(set(tasks["train"]).intersection(tasks["val"]))
    return metadata


def validate_split_rows(config, indices, count):
    """Check physical train/test isolation and the declared validation policy."""
    if set(indices) != set(SPLIT_NAMES) or any(
        not isinstance(rows, list) or len(set(rows)) != len(rows)
        or any(type(i) is not int or not 0 <= i < count for i in rows)
        for rows in indices.values()
    ):
        raise ValueError("Invalid split row indices")
    groups = {name: set(rows) for name, rows in indices.items()}
    if (not groups["train"] or not groups["test"]
            or set.union(*groups.values()) != set(range(count))
            or groups["train"] & groups["test"]):
        raise ValueError("Split violates train/validation/test membership rules")
    if config["data"]["split_method"] == "ood":
        valid = indices["val"] == indices["test"]
    elif config["data"].get("legacy_validation_subset"):
        valid = bool(groups["val"]) and groups["val"] <= groups["train"]
    else:
        _, effective = resolve_split_ratios(config)
        valid = (not groups["train"] & groups["val"]
                 and (bool(groups["val"]) if not effective or effective[1] else not groups["val"]))
    if not valid or (config["data"]["split_method"] != "ood" and groups["val"] & groups["test"]):
        raise ValueError("Split violates train/validation/test membership rules")


def create_data_split(frame: pd.DataFrame, config: Mapping[str, Any]) -> SplitAssignment:
    """Reuse saved membership, or create a split for a new seed/grouping."""
    from src.data.splits import saved_split_rows
    saved = saved_split_rows(config, frame_fingerprint(frame))
    if saved is not None:
        validate_split_rows(config, saved, len(frame))
        requested, effective = resolve_split_ratios(config)
        if config["data"].get("predefined_split"):
            requested = effective = [len(saved[name]) / len(frame) for name in SPLIT_NAMES]
        tasks = {name: sorted(frame.iloc[rows].task_id.unique()) for name, rows in saved.items()}
        return SplitAssignment(saved, tasks, requested, effective)
    if config["data"].get("split_name"):
        raise ValueError("Prepare official Ahneman splits with python -m src.data.prepare_buchwald_hartwig_ahneman "
                         "--split-name " + config["data"]["split_name"])
    if config["data"].get("predefined_split", False):
        if PREDEFINED_SPLIT_COLUMN not in frame:
            raise ValueError(
                f"Predefined data is missing the internal {PREDEFINED_SPLIT_COLUMN!r} marker"
            )
        observed = set(frame[PREDEFINED_SPLIT_COLUMN].astype(str).unique())
        if observed != set(SPLIT_NAMES):
            raise ValueError(
                f"Expected predefined splits {list(SPLIT_NAMES)}, found {sorted(observed)}"
            )
        row_indices = {
            name: np.flatnonzero(
                frame[PREDEFINED_SPLIT_COLUMN].eq(name).to_numpy()
            ).astype(int).tolist()
            for name in SPLIT_NAMES
        }
        split_task_ids = {
            name: sorted(frame.iloc[indices]["task_id"].unique())
            for name, indices in row_indices.items()
        }
        total = float(len(frame))
        actual_ratios = [len(row_indices[name]) / total for name in SPLIT_NAMES]
        return SplitAssignment(row_indices, split_task_ids, actual_ratios, actual_ratios)

    requested, effective = resolve_split_ratios(config)
    split_method = str(config["data"]["split_method"])
    seed = int(config["seed"])
    if split_method == "random":
        row_indices = _partition_indices(len(frame), requested, seed)
        if config["data"].get("random_validation_from_train"):
            # Preserve the outer test split and the original seeded validation draw.
            pool = row_indices["train"]
            if len(pool) < 3:
                raise ValueError("Random holdout needs one training row and two validation rows for R²")
            n_val = max(2, round(len(pool) * ZERO_VAL_TRAIN_SAMPLE_RATE))
            val = np.random.default_rng(seed + 1).permutation(pool)[:n_val].tolist()
            held = set(val)
            row_indices["train"] = [i for i in pool if i not in held]
            row_indices["val"] = val
    else:
        from src.data.ood import ood_test_mask
        test_mask = ood_test_mask(frame, config)
        row_indices = {
            "train": np.flatnonzero(~test_mask).astype(int).tolist(),
            "test": np.flatnonzero(test_mask).astype(int).tolist(),
        }
        row_indices["val"] = list(row_indices["test"])
    validate_split_rows(config, row_indices, len(frame))

    split_task_ids = {
        name: sorted(frame.iloc[indices]["task_id"].unique())
        for name, indices in row_indices.items()
    }
    return SplitAssignment(row_indices, split_task_ids, requested, effective)


def extract_processed_split_frames(
    config: Mapping[str, Any],
    frame: pd.DataFrame,
    assignment: SplitAssignment,
) -> Dict[str, pd.DataFrame]:
    """Export only molecular inputs, observed conditions and normalized yield.

    Always retain observed chemistry, including when joint fingerprints omit
    conditions. Source IDs, task IDs, source features and split metadata stay
    internal. CSV row order matches the corresponding embedding cache exactly.
    """
    from src.features.extract_features import build_reaction_inputs, canonical_components

    condition_names = [name for name in dict.fromkeys([
        "reagent", "catalyst", "ligand", "base", "solvent", "additive",
        *config["data"]["categorical_conditions"],
        "temperature", "time", *config["data"]["continuous_conditions"],
    ]) if name in frame and name not in {"electrophile", "nucleophile", "reaction", "product"}]
    export_config = copy.deepcopy(config)
    inputs = export_config["features"]["inputs"]
    inputs["include_conditions"] = True
    inputs["agent_columns"] = list(dict.fromkeys([
        *inputs.get("agent_columns", []),
        "reagent", "catalyst", "ligand", "base", "solvent", "additive",
    ]))
    records = build_reaction_inputs(frame, export_config)
    result = pd.DataFrame({
        "reactants": [".".join(record.reactants) for record in records],
        "product": [".".join(record.products) for record in records],
    })
    # Some sources keep unannotated constants in the reaction mixture. Preserve
    # those agents, without duplicating molecules already in condition columns.
    remaining_agents = []
    mappings = inputs.get("smiles_mappings", {})
    for (_, row), record in zip(frame.iterrows(), records):
        agents = list(record.agents)
        for name in inputs["agent_columns"]:
            value = row.get(name)
            if pd.isna(value) or str(value).strip() in {"", MISSING_CATEGORY, "nan", "None"}:
                continue
            value = str(value).strip()
            try:
                molecules = canonical_components(mappings.get(name, {}).get(value, value))
            except ValueError:
                continue
            for molecule in molecules:
                if molecule in agents:
                    agents.remove(molecule)
        remaining_agents.append(".".join(agents))
    if any(remaining_agents):
        result["agents"] = remaining_agents
    for name in condition_names:
        result[name] = frame[name].reset_index(drop=True).replace(MISSING_CATEGORY, np.nan)
    result["yield"] = frame["yield"].to_numpy()
    return {
        name: result.iloc[assignment.row_indices[name]].reset_index(drop=True)
        for name in SPLIT_NAMES
    }


def write_processed_splits(config: Mapping[str, Any], frame: pd.DataFrame,
                           assignment: SplitAssignment) -> None:
    """Keep existing CSVs and export only stages that have not been saved yet."""
    import fcntl

    from src.features.extract_features import atomic_write
    from src.util.artifacts import local_path

    paths = {name: local_path(path) for name, path in config["paths"]["split_csvs"].items()}
    if all(path.is_file() for path in paths.values()):
        return
    directory = paths["train"].parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Another loader may have generated these files while we waited.
        missing = {name: path for name, path in paths.items() if not path.is_file()}
        if not missing:
            return
        frames = extract_processed_split_frames(config, frame, assignment)
        for name, path in missing.items():
            atomic_write(path, lambda temporary, rows=frames[name]: rows.to_csv(temporary, index=False))


def frame_fingerprint(frame: pd.DataFrame) -> str:
    """Include conditions as well as labels so exported split rows stay current."""
    columns = sorted(column for column in frame.columns if column not in {"__feature_row_key", "__feature_row"})
    digest = hashlib.sha256(json.dumps(columns).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame[columns], index=False).to_numpy().tobytes())
    return digest.hexdigest()


def split_cache_metadata(
    config: Mapping[str, Any], frame: pd.DataFrame, assignment: SplitAssignment
) -> Dict[str, Any]:
    return {
        "dataset": str(config["data"].get("dataset", "")),
        "split_method": str(config["data"]["split_method"]),
        "task_fields": list(config["data"].get("task_fields", [])),
        "min_task_size": int(config["data"].get("min_task_size", 1)),
        "seed": int(config["seed"]),
        "model_name": str(config["features"]["rxnfp"].get("model_name", "bert_ft")),
        "requested_ratios": assignment.requested_ratios,
        "effective_ratios": assignment.effective_ratios,
        "frame_fingerprint": frame_fingerprint(frame),
    }


def load_split_embedding_caches(
    config: Mapping[str, Any],
    frame: pd.DataFrame,
    cores: Mapping[str, str],
    expected_dim: int,
    *,
    assignment: Optional[SplitAssignment] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, List[int]]]:
    """Load split membership and RXNFP vectors from the three cache files."""
    expected_assignment = assignment if assignment is not None else create_data_split(frame, config)
    expected_metadata = metadata if metadata is not None else split_cache_metadata(config, frame, expected_assignment)
    embeddings_by_split: Dict[str, Dict[str, torch.Tensor]] = {}
    row_indices: Dict[str, List[int]] = {}

    for name in SPLIT_NAMES:
        path = Path(config["paths"]["embedding_caches"][name])
        if not path.exists():
            raise FileNotFoundError(
                f"RXNFP {name} cache not found: {path}. Start training again to prepare the current features."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("version") != 2:
            raise ValueError(f"Invalid RXNFP split-cache format: {path}")

        stale = [
            key
            for key, value in expected_metadata.items()
            if payload.get(key) != value
        ]
        if payload.get("split") != name:
            stale.append("split")
        if int(payload.get("embedding_dim", -1)) != expected_dim:
            stale.append("embedding_dim")
        if stale:
            raise ValueError(
                f"Stale RXNFP {name} cache {path}; changed fields: {sorted(set(stale))}"
            )

        indices = payload.get("row_indices")
        if not isinstance(indices, list) or any(
            not isinstance(index, int) or index < 0 or index >= len(frame) for index in indices
        ):
            raise ValueError(f"Invalid row_indices in RXNFP cache: {path}")
        expected_indices = expected_assignment.row_indices[name]
        if indices != expected_indices:
            raise ValueError(
                f"Stale RXNFP {name} cache {path}; split membership changed"
            )
        expected_tasks = expected_assignment.task_ids[name]
        if payload.get("task_ids") != expected_tasks:
            raise ValueError(f"Stale RXNFP {name} cache {path}; task membership changed")

        raw_embeddings = payload.get("embeddings")
        cached_cores = payload.get("reaction_cores")
        if not isinstance(raw_embeddings, dict) or not isinstance(cached_cores, dict):
            raise ValueError(f"Invalid embeddings/reaction_cores in RXNFP cache: {path}")
        missing = sorted(set(expected_tasks) - set(raw_embeddings))
        changed = sorted(
            task_id for task_id in expected_tasks if cached_cores.get(task_id) != cores[task_id]
        )
        if missing or changed:
            raise ValueError(
                f"Stale RXNFP {name} cache. Missing tasks={missing}; changed cores={changed}"
            )
        embeddings = {
            task_id: torch.as_tensor(raw_embeddings[task_id], dtype=torch.float32)
            for task_id in expected_tasks
        }
        bad = {
            task_id: tuple(value.shape)
            for task_id, value in embeddings.items()
            if value.shape != (expected_dim,) or not torch.isfinite(value).all()
        }
        if bad:
            raise ValueError(f"Expected {expected_dim}-d RXNFP vectors in {path}, found: {bad}")
        embeddings_by_split[name] = embeddings
        row_indices[name] = indices

    validate_split_rows(config, row_indices, len(frame))
    return embeddings_by_split, row_indices


class TaskDataset(Dataset):
    def __init__(self, tasks: List[Dict[str, Any]]):
        self.tasks = tasks

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.tasks[index]


def collate_tasks(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return batch


class ReactionTaskDataModule(pl.LightningDataModule):
    def __init__(self, config: Mapping[str, Any], rebuild_cache: bool = False, *, allow_legacy_features: bool = False,
                 preprocessing: Optional[Mapping[str, Any]] = None):
        super().__init__()
        self.config = resolve_dataset_config(config)
        self.rebuild_cache = rebuild_cache
        self.allow_legacy_features = allow_legacy_features
        self.saved_preprocessing = preprocessing
        self.frame: Optional[pd.DataFrame] = None
        self.resolved_columns: Dict[str, str] = {}
        self.continuous_columns: List[str] = []
        self.vocabs: Dict[str, Dict[str, int]] = {}
        self.continuous_stats: Dict[str, Dict[str, float]] = {}
        self.split: Dict[str, List[str]] = {}
        self.split_row_counts: Dict[str, int] = {}
        self.tasks: Dict[str, List[Dict[str, Any]]] = {}
        self.feature_cache_version: Optional[int] = None

    @property
    def vocab_sizes(self) -> Dict[str, int]:
        return {name: len(vocab) for name, vocab in self.vocabs.items()}

    @property
    def continuous_dim(self) -> int:
        return len(self.continuous_columns)

    @property
    def feature_dim(self) -> int:
        return int(self.config["features"]["embedding_dim"])

    @property
    def feature_metadata(self) -> Dict[str, Any]:
        return {"representation": self.config["data"]["representation"],
                "signature": feature_signature(self.config), "cache_version": self.feature_cache_version}

    @property
    def batch_size_setting(self) -> str:
        return "task_batch_size"

    @property
    def batch_size(self) -> int:
        setting = self.batch_size_setting
        if setting not in self.config["data"]:
            raise KeyError(f"data.{setting} is required for the selected split_method")
        value = int(self.config["data"][setting])
        if value <= 0:
            raise ValueError(f"data.{setting} must be a positive integer")
        return value

    def setup(self, stage: Optional[str] = None, *, legacy_row_holdout: bool = False) -> None:
        if self.frame is not None:
            return
        if self.config["data"].get("data_dir"):
            if self.rebuild_cache:
                raise ValueError("Rebuild features with python -m src.data.prepare_data --rebuild-features")
            from src.data.prepared import load_prepared_data
            frame, resolved, continuous, assignment, embeddings, row_cores = load_prepared_data(self.config)
            row_indices = assignment.row_indices
            legacy = False
        else:
            frame, resolved, continuous, assignment, embeddings, row_indices, row_cores, legacy = self._prepare_source()
        self.feature_cache_version = 2 if legacy else CACHE_VERSION
        frame["__feature_row"] = np.arange(len(frame))
        if self.config["data"].get("data_dir") and self.config["data"]["split_method"] != "random":
            minimum = int(self.config["data"].get("min_task_size", 1))
            filtered = {}
            for name, indices in row_indices.items():
                sizes = frame.iloc[indices].groupby("task_id").size()
                valid = set(sizes[sizes >= minimum].index)
                filtered[name] = [i for i in indices if frame.at[i, "task_id"] in valid]
            row_indices = filtered
            if any(not row_indices[name] for name in ("train", "test")):
                raise ValueError(f"A prepared stage has no tasks with min_task_size={minimum}; lower data.min_task_size")
        # Prepared OOD caches contain train/test only. Sample after checking cache
        # membership and minimum task size, before fitting vocabularies or scaling.
        holdout_source = None
        if (self.config["data"]["split_method"] == "ood"
                and self.config.get("diffusion", {}).get("mode") == "yield"):
            seed = int(self.config["seed"])
            if legacy_row_holdout and self.saved_preprocessing is not None:
                row_indices = _legacy_row_holdout(row_indices, seed)
                holdout_source = LEGACY_ROW_HOLDOUT
            else:
                row_indices = yield_validation_holdout(row_indices, frame["task_id"], seed)
                holdout_source = OOD_TASK_HOLDOUT
            embeddings = dict(embeddings, val=embeddings["train"])
            self.config["data"]["train_only_categorical_vocab"] = True
        if row_indices is not assignment.row_indices:
            assignment = SplitAssignment(row_indices,
                {name: sorted(frame.iloc[indices].task_id.unique()) for name, indices in row_indices.items()},
                assignment.requested_ratios, assignment.effective_ratios, holdout_source)
        split_frames = {
            name: frame.iloc[indices].copy()
            for name, indices in row_indices.items()
        }
        self._build_tasks(frame, resolved, continuous, assignment, embeddings, row_indices, row_cores, legacy,
                          split_frames)

    def _prepare_source(self):
        """Legacy Python API; public training/evaluation only read prepared data."""
        frame, resolved, continuous = load_reaction_frame(self.config)
        from ..features.extract_features import load_feature_caches, prepare_features
        assignment = create_data_split(frame, self.config)
        from src.data.splits import save_split_manifest
        save_split_manifest(self.config, frame_fingerprint(frame), assignment)
        self.config = resolve_dataset_config(self.config)
        write_processed_splits(self.config, frame, assignment)
        caches = self.config["paths"].get("embedding_caches", {})
        cache_path = Path(caches["train"]) if "train" in caches else None
        # Legacy task-core features are only allowed for explicitly requested
        # old-checkpoint evaluation. New training always prepares complete rows.
        legacy = (
            self.allow_legacy_features and not self.rebuild_cache
            and self.config["data"]["representation"] == "rxnfp"
            and cache_path is not None and cache_path.is_file()
            and torch.load(cache_path, map_location="cpu", weights_only=False).get("version") == 2
        )
        if legacy:
            cores = infer_reaction_cores(frame)
            embeddings, row_indices = load_split_embedding_caches(
                self.config, frame, cores, self.feature_dim, assignment=assignment,
            )
            row_cores = [cores[task_id] for task_id in frame["task_id"]]
        else:
            payload = prepare_features(self.config, frame=frame, assignment=assignment, overwrite=self.rebuild_cache)
            embeddings, row_indices = load_feature_caches(self.config, frame, assignment, payload=payload)
            feature_ids = dict(zip(payload["row_keys"], payload["row_feature_ids"]))
            row_cores = [payload["reaction_smiles"][feature_ids[key]] for key in frame["__feature_row_key"]]
        return frame, resolved, continuous, assignment, embeddings, row_indices, row_cores, legacy

    def _build_tasks(self, frame, resolved, continuous, assignment, embeddings, row_indices, row_cores,
                     legacy, split_frames):
        cores = dict(zip(frame["task_id"], row_cores)) if legacy else None
        categorical = self.config["data"]["categorical_conditions"]
        train_rows = split_frames["train"]
        vocabulary_rows = (
            train_rows
            if self.config["data"].get("train_only_categorical_vocab", False)
            else frame
        )
        self.vocabs = {
            name: {
                value: index
                for index, value in enumerate(sorted(set(vocabulary_rows[name].unique()) | {MISSING_CATEGORY}))
            }
            for name in categorical
        }
        if self.saved_preprocessing is not None:
            self.vocabs = {name: dict(vocab) for name, vocab in self.saved_preprocessing["vocabs"].items()}
            if set(self.vocabs) != set(categorical):
                raise ValueError("Checkpoint condition schema differs from this dataset")
        missing_fallbacks = {
            name: self.vocabs[name].get(MISSING_CATEGORY) for name in categorical
        }
        if self.config["data"].get("train_only_categorical_vocab", False):
            unavailable = [name for name, index in missing_fallbacks.items() if index is None]
            if unavailable:
                raise ValueError(
                    "Training-only categorical vocabularies require a missing-category "
                    f"fallback in the training split; unavailable for {unavailable}"
                )

        def categorical_index(name: str, value: str) -> int:
            index = self.vocabs[name].get(value)
            if index is not None:
                return index
            fallback = missing_fallbacks[name]
            if fallback is None:
                raise KeyError(f"Unknown {name} category without fallback: {value!r}")
            return fallback

        self.continuous_stats = {}
        for name in continuous:
            train_values = pd.to_numeric(train_rows[name], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            if not train_values.notna().any():
                raise ValueError(f"Continuous condition {name!r} has no numeric training values")
            median = float(train_values.median())
            filled = train_values.fillna(median)
            mean = float(filled.mean())
            std = float(filled.std(ddof=0))
            self.continuous_stats[name] = {
                "median": median,
                "mean": mean,
                "std": std if std > 1e-12 else 1.0,
                "min": float(filled.min()), "max": float(filled.max()),
            }
        if self.saved_preprocessing is not None:
            if list(continuous) != list(self.saved_preprocessing["continuous_columns"]):
                raise ValueError("Checkpoint continuous-condition schema differs from this dataset")
            self.continuous_stats = dict(self.saved_preprocessing["continuous_stats"])

        by_split: Dict[str, List[Dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
        global_task = self.config["data"]["split_method"] == "random"
        for split_name, split_frame in split_frames.items():
            # Keep structural task IDs in the frame/cache for RXNFP lookup,
            # but pool all rows of each random split into the same model task.
            groups = (
                [(GLOBAL_TASK_ID, split_frame)]
                if global_task
                else split_frame.groupby("task_id", sort=True)
            )
            for task_id, group in groups:
                if group.empty:
                    continue
                group = group.sort_values("source_row").reset_index(drop=True)
                categorical_indices = {
                    name: torch.tensor(
                        [categorical_index(name, value) for value in group[name]],
                        dtype=torch.long,
                    )
                    for name in categorical
                }
                if continuous:
                    continuous_values = np.stack(
                        [
                            (
                                group[name]
                                .fillna(self.continuous_stats[name]["median"])
                                .to_numpy(np.float32)
                                - self.continuous_stats[name]["mean"]
                            )
                            / self.continuous_stats[name]["std"]
                            for name in continuous
                        ],
                        axis=1,
                    )
                else:
                    continuous_values = np.zeros((len(group), 0), dtype=np.float32)
                first = group.iloc[0]
                task = {
                    "task_id": task_id,
                    "task_label": GLOBAL_TASK_LABEL if global_task else first["task_label"],
                    # Historical field name retained for checkpoint/model compatibility.
                    "rxnfp": (embeddings[split_name][task_id] if legacy and not global_task else torch.stack(
                        [embeddings[split_name][row_task_id] for row_task_id in group["task_id"]] if legacy else
                        [embeddings[split_name][int(index)] for index in group["__feature_row"]]
                    )),
                    "categorical": categorical_indices,
                    "continuous": torch.tensor(continuous_values, dtype=torch.float32),
                    "y": torch.tensor(group["yield"].to_numpy(np.float32)).unsqueeze(-1),
                    "row_id": torch.tensor(
                        pd.to_numeric(group["source_row"]).to_numpy(np.int64)
                    ),
                    "condition_labels": (
                        group[categorical].astype(str).agg(" | ".join, axis=1).tolist()
                        if categorical else
                        group["source_id" if "source_id" in group else "reaction"].astype(str).tolist()
                    ),
                }
                if "source_id" in group:
                    task["source_ids"] = group["source_id"].astype(str).tolist()
                # A random row split is pooled for prediction but recommendation
                # still has to restrict each query to its fixed reaction core.
                task["group_ids"] = group["task_id"].astype(str).tolist()
                task["reaction_cores"] = (
                    [cores[row_task_id] for row_task_id in group["task_id"]] if legacy else
                    [row_cores[int(index)] for index in group["__feature_row"]]
                )
                task["reaction_ids"] = [
                    "reaction_" + hashlib.sha1(core.encode()).hexdigest()[:12]
                    for core in task["reaction_cores"]
                ]
                if len(set(task["reaction_cores"])) == 1:
                    task["reaction_core"] = task["reaction_cores"][0]
                by_split[split_name].append(task)

        self.frame = frame
        self.resolved_columns = resolved
        self.continuous_columns = continuous
        self.split = {
            name: [task["task_id"] for task in tasks]
            for name, tasks in by_split.items()
        }
        self.split_row_counts = {name: len(indices) for name, indices in row_indices.items()}
        self.tasks = by_split
        self.split_assignment = assignment

    def _loader(self, name: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            TaskDataset(self.tasks[name]),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=int(self.config["data"].get("num_workers", 0)),
            collate_fn=collate_tasks,
            persistent_workers=int(self.config["data"].get("num_workers", 0)) > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("val", False)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", False)

    def summary(self) -> Dict[str, Any]:
        if self.frame is None:
            self.setup()
        assert self.frame is not None
        requested_ratios, effective_ratios = resolve_split_ratios(self.config)
        if self.config["data"].get("predefined_split", False):
            total_rows = float(sum(self.split_row_counts.values()))
            requested_ratios = [
                self.split_row_counts[name] / total_rows for name in SPLIT_NAMES
            ]
            effective_ratios = list(requested_ratios)
        global_task = self.config["data"]["split_method"] == "random"
        task_sizes = (
            pd.Series([len(self.frame)])
            if global_task
            else self.frame.groupby("task_id").size()
        )
        metadata = split_metadata(self.config, self.split_assignment)
        if self.split_assignment.holdout_source == OOD_TASK_HOLDOUT:
            metadata["validation_task_labels"] = [task["task_label"] for task in self.tasks["val"]]
        return {
            "dataset": self.config["data"]["dataset"],
            "split_method": self.config["data"]["split_method"],
            "ood_type": self.config["data"].get("ood_type") if not global_task else None,
            "ood_tag": self.config["data"].get("ood_tag") if not global_task else None,
            "split_id": self.config["data"]["split_id"],
            "split_group": self.config["data"].get("split_group"),
            "split_seed": int(self.config["data"].get("split_seed", self.config["seed"])),
            "split_dir": self.config["paths"]["split_dir"],
            "training_unit": "global_task" if global_task else "task",
            "use_context": bool(self.config["data"].get("use_context", True)),
            "batch_size_setting": self.batch_size_setting,
            "batch_size": self.batch_size,
            "requested_split_ratios": requested_ratios,
            "effective_split_ratios": effective_ratios,
            **metadata,
            "rows": len(self.frame),
            "tasks": int(len(task_sizes)),
            "task_size": task_sizes.describe().to_dict(),
            "split_task_counts": {name: len(ids) for name, ids in self.split.items()},
            "split_row_counts": self.split_row_counts,
            "split_training_item_counts": {
                name: len(items) for name, items in self.tasks.items()
            },
            "resolved_columns": self.resolved_columns,
            "continuous_conditions_used": self.continuous_columns,
            "categorical_vocab_sizes": self.vocab_sizes,
            **({"source_preprocessing": self.frame.attrs["source_preprocessing"]}
               if "source_preprocessing" in self.frame.attrs else {}),
        }


def inspect_data(config: Mapping[str, Any], require_embeddings: bool = False) -> Dict[str, Any]:
    config = resolve_dataset_config(config)
    frame, resolved, continuous = load_reaction_frame(config)
    from ..features.extract_features import build_reaction_inputs
    records = build_reaction_inputs(frame, config)
    row_cores = pd.Series([record.smiles for record in records], index=frame.index)
    cores = {}
    for task_id, group in frame.groupby("task_id", sort=True):
        values = row_cores.loc[group.index].unique().tolist()
        cores[task_id] = values[0] if len(values) == 1 else values
    assignment = create_data_split(frame, config)
    if require_embeddings:
        caches = config["paths"].get("embedding_caches", {})
        path = Path(caches["train"]) if "train" in caches else None
        if (config["data"]["representation"] == "rxnfp" and path is not None and path.is_file()
                and torch.load(path, map_location="cpu", weights_only=False).get("version") == 2):
            load_split_embedding_caches(config, frame, infer_reaction_cores(frame), int(config["features"]["embedding_dim"]), assignment=assignment)
        else:
            from ..features.extract_features import load_feature_caches
            load_feature_caches(config, frame, assignment)
    global_task = config["data"]["split_method"] == "random"
    task_sizes = (
        pd.Series([len(frame)]) if global_task else frame.groupby("task_id").size()
    )
    return {
        "dataset": config["data"]["dataset"],
        "split_method": config["data"]["split_method"],
        "use_context": bool(config["data"].get("use_context", True)),
        "requested_split_ratios": assignment.requested_ratios,
        "effective_split_ratios": assignment.effective_ratios,
        **split_metadata(config, assignment),
        "rows": len(frame),
        "tasks": int(len(task_sizes)),
        "task_sizes": task_sizes.describe().to_dict(),
        "resolved_columns": resolved,
        "continuous_conditions_used": continuous,
        "split_task_counts": {
            name: (
                int(bool(assignment.row_indices[name]))
                if global_task
                else len(assignment.task_ids[name])
            )
            for name in SPLIT_NAMES
        },
        "split_row_counts": {
            name: len(assignment.row_indices[name]) for name in SPLIT_NAMES
        },
        "reaction_cores": cores,
        "embedding_caches_checked": require_embeddings,
        **({"source_preprocessing": frame.attrs["source_preprocessing"]}
           if "source_preprocessing" in frame.attrs else {}),
    }


def main() -> None:
    from src.data.prepare_data import main as prepare_main
    prepare_main()


if __name__ == "__main__":
    main()


# Backwards-compatible import for existing user code.
SuzukiTaskDataModule = ReactionTaskDataModule
