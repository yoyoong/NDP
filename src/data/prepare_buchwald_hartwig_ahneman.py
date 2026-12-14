"""Prepare the official Ahneman train/test splits and RXNFP/DRFP/Morgan features.

FullCV follows Yield-BERT's actual iloc[:2767]/iloc[2767:] boundary, rather
than ReaMVP's floor(3955 * .7) = 2768 random-training rows. OOD boundaries
follow ReaMVP; its reactant split names describe the held-out test group.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == "__main__":
    from src.util.bootstrap import configure_cuda_from_cli
    configure_cuda_from_cli("preparation", "configs/data.yaml")

import numpy as np
import pandas as pd
import torch

from src.data.dataset import (
    DATASETS, SplitAssignment, frame_fingerprint, load_reaction_frame,
    resolve_dataset_config, resolve_split_ratios, validate_split_rows, write_processed_splits,
)
from src.data.prepared import save_prepared_metadata
from src.data.splits import save_split_manifest
from src.features.extract_features import METHODS, build_reaction_inputs, canonical_components, prepare_features
from src.util.utils import load_config


DATASET = "buchwald_hartwig_ahneman"
COLUMNS = ("Ligand", "Additive", "Base", "Aryl halide", "Output")
FULLCV_NAMES = tuple(f"FullCV_{i:02d}" for i in range(1, 11))
# Zero-based, half-open TEST ranges in the source sheet, excluding its header.
TEST_RANGES = {
    "Test1": (3057, 3955), "Test2": (3055, 3955),
    "Test3": (3058, 3955), "Test4": (3055, 3955),
    "Plate1": (0, 1075), "Plate2": (1075, 2515),
    "Plate3": (2515, 3955), "Plate2_new": (1075, 2515),
}
REACTANT_COUNTS = {"Halide_Br": 1319, "Halide_Cl": 1318, "Halide_I": 1318,
                   "Pyridyl": 1583, "Nonpyridyl": 2372}
SPLIT_NAMES = (*FULLCV_NAMES, *TEST_RANGES, *REACTANT_COUNTS)
PYRIDYL = tuple(f"{halide}{ring}" for halide in ("Br", "Cl", "I")
                for ring in ("C1=NC=CC=C1", "C1=CN=CC=C1"))
PROTOCOL_SOURCES = {
    "fullcv": "https://github.com/rxn4chemistry/rxn_yields/blob/master/training_scripts/launch_buchwald_hartwig_training.py",
    "ood": "https://github.com/Meteor-han/ReaMVP/blob/main/downstream/training.py",
    "reactants": "https://github.com/Meteor-han/ReaMVP/blob/main/downstream/reactant_split.png",
}


def expand_split_names(split_names):
    """A workbook's Plates1-3 tab defines three separate held-out plates."""
    requested = [split_names] if isinstance(split_names, str) else list(split_names)
    if not requested:
        raise ValueError("Provide at least one split_name")
    if any(isinstance(name, str) and name.lower().replace(" ", "") == "all" for name in requested) and len(requested) != 1:
        raise ValueError("Use --split-name all alone; it cannot be combined with individual split names")
    aliases = {name.lower().replace("_", "").replace(" ", ""): name for name in SPLIT_NAMES}
    selected = []
    for name in requested:
        if not isinstance(name, str):
            raise ValueError("split_name must be a string")
        key = name.lower().replace("_", "").replace(" ", "")
        if key == "all":
            selected.extend(SPLIT_NAMES)
        elif key == "plates1-3":
            selected.extend(("Plate1", "Plate2", "Plate3"))
        elif key in aliases:
            selected.append(aliases[key])
        else:
            raise ValueError(f"Unknown split_name {name!r}; choose from {', '.join(SPLIT_NAMES)}, Plates1-3, all")
    return list(dict.fromkeys(selected))


def source_sheet(split_name):
    if split_name in REACTANT_COUNTS:
        return "FullCV_01"
    return "Plates1-3" if split_name in {"Plate1", "Plate2", "Plate3"} else split_name


def _chemistry_rows(table):
    return Counter((*row[:4], float(row[4])) for row in table[list(COLUMNS)].itertuples(index=False, name=None))


def validate_source_table(table, reference):
    """Check the published population and identical chemistry/yields across tabs."""
    if len(table) != 3955 or not set(COLUMNS) <= set(table):
        raise ValueError("An official Ahneman tab must contain 3955 rows and Ligand/Additive/Base/Aryl halide/Output")
    if table[list(COLUMNS)].isna().any().any():
        raise ValueError("Official Ahneman source contains missing chemistry or yields")
    yields = pd.to_numeric(table["Output"], errors="coerce")
    if not np.isfinite(yields).all() or not yields.between(0, 100).all():
        raise ValueError("Official Ahneman yields must be finite percentages in [0, 100]")
    if [table[name].nunique() for name in COLUMNS[:4]] != [4, 22, 3, 15]:
        raise ValueError("Official Ahneman population must have 4 ligands, 22 additives, 3 bases and 15 aryl halides")
    if _chemistry_rows(table) != _chemistry_rows(reference):
        raise ValueError("Tab chemistry or yields differ from FullCV_01; official tabs must only reorder the same experiments")


def official_split_rows(table, split_name):
    """Return verified source positions and the actual held-out molecular values."""
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split_name: {split_name}")
    if len(table) != 3955:
        raise ValueError("Official split boundaries require exactly 3955 source rows")
    if split_name in FULLCV_NAMES:
        test = list(range(2767, 3955))
        ood_type = None
    elif split_name in TEST_RANGES:
        start, stop = TEST_RANGES[split_name]
        test = list(range(start, stop))
        ood_type = "additive"
    else:
        from rdkit import Chem
        molecules = {value: Chem.MolFromSmiles(value) for value in table["Aryl halide"].unique()}
        if any(molecule is None for molecule in molecules.values()):
            raise ValueError("Invalid aryl-halide SMILES in Ahneman source")
        if split_name.startswith("Halide_"):
            symbol = split_name.split("_")[1]
            held_out = {value for value, molecule in molecules.items()
                        if any(atom.GetSymbol() == symbol for atom in molecule.GetAtoms())}
        else:
            pyridyl = {canonical_components(value)[0] for value in PYRIDYL}
            if not pyridyl <= {canonical_components(value)[0] for value in molecules}:
                raise ValueError("The six expected halopyridine substrates are not all present")
            held_out = {value for value in molecules
                        if (canonical_components(value)[0] in pyridyl) == (split_name == "Pyridyl")}
        test = np.flatnonzero(table["Aryl halide"].isin(held_out).to_numpy()).astype(int).tolist()
        if len(test) != REACTANT_COUNTS[split_name]:
            raise ValueError(f"Unexpected {split_name} test count: {len(test)}; expected {REACTANT_COUNTS[split_name]}")
        ood_type = "reactants"
    test_set = set(test)
    train = [i for i in range(len(table)) if i not in test_set]
    column = "Additive" if ood_type == "additive" else "Aryl halide"
    values = sorted(table.iloc[test][column].unique().tolist()) if ood_type else []
    if ood_type:
        shared = set(table.iloc[train][column]) & set(values)
        if shared:
            raise ValueError(f"{split_name} leaks held-out {column} values into training: {sorted(shared)}")
        if split_name.startswith("Test") or split_name.startswith("Halide_"):
            expected = 5
        else:
            expected = {"Plate1": 6, "Plate2": 8, "Plate3": 8, "Plate2_new": 8,
                        "Pyridyl": 6, "Nonpyridyl": 9}[split_name]
        if len(values) != expected:
            raise ValueError(f"{split_name} must hold out {expected} {column} values, found {len(values)}")
    indices = {"train": train, "val": list(test) if ood_type else [], "test": test}
    audit = {"split_name": split_name, "source_sheet": source_sheet(split_name),
             "train_rows": len(train), "test_rows": len(test), "ood_type": ood_type,
             "task_fields": ["additive"] if ood_type == "additive" else list(DATASETS[DATASET]["task_fields"]),
             "test_values": values, "validation_source": "test" if ood_type else "none",
             "train_test_overlap_rows": 0, "source_population_matches_FullCV_01": True,
             "protocol_sources": PROTOCOL_SOURCES}
    return indices, audit


def prepare_ahneman(config, split_names, *, workbook=None, check_only=False, rebuild_features=False):
    """Validate every requested split before writing; reuse compatible feature banks."""
    selected = expand_split_names(split_names)
    print(f"[ahneman] Selected {len(selected)} split(s): {', '.join(selected)}", flush=True)
    path = Path(workbook or config.get("paths", {}).get("raw_data") or DATASETS[DATASET]["raw_data"])
    plans = []
    with pd.ExcelFile(path) as excel:
        tables = {"FullCV_01": excel.parse("FullCV_01")}
        validate_source_table(tables["FullCV_01"], tables["FullCV_01"])
        for name in selected:
            sheet = source_sheet(name)
            if sheet not in tables:
                tables[sheet] = excel.parse(sheet)
                validate_source_table(tables[sheet], tables["FullCV_01"])
            indices, audit = official_split_rows(tables[sheet], name)
            current = {"seed": 0, "data": {"dataset": DATASET, "split_name": name, "sheet_name": sheet,
                       "split_method": "ood" if audit["ood_type"] else "random", "min_task_size": 1,
                       "task_fields": list(audit["task_fields"]),
                       "random_split_num": 1, "random_split_ratios": [.7, 0, .3], "representation": METHODS[0]},
                       "paths": {"raw_data": str(path.resolve())}}
            if "features" in config:
                current["features"] = deepcopy(config["features"])
            for key in ("data_root", "checkpoint_root", "output_root"):
                if key in config.get("paths", {}):
                    current["paths"][key] = config["paths"][key]
            if audit["ood_type"]:
                current["data"].update(ood_type=audit["ood_type"], ood_tag=name,
                                       ood_values={"test": audit["test_values"]})
            current = resolve_dataset_config(current)
            if current["data"]["task_fields"] != audit["task_fields"]:
                raise ValueError(f"Unexpected task grouping for official Ahneman split {name}")
            validate_split_rows(current, indices, 3955)
            plans.append((current, indices, audit))
    # All source sheets and cut points have passed before creating any artifacts.
    shared_cache = {}
    summaries = []
    for current, indices, audit in plans:
        summary = {**audit, "data_dir": current["paths"]["split_dir"],
                   "representations": [] if check_only else list(METHODS)}
        if not check_only:
            frame, resolved, continuous = load_reaction_frame(current, source_frame=tables[audit["source_sheet"]])
            if len(frame) != 3955 or frame.source_row.tolist() != list(range(3955)):
                raise ValueError("Chemistry processing changed official source-row alignment")
            if audit["ood_type"]:
                from src.data.ood import ood_test_mask
                actual = np.flatnonzero(ood_test_mask(frame, current)).astype(int).tolist()
                if actual != indices["test"]:
                    raise ValueError("Processed molecular holdouts differ from the official source-row split")
            frame.attrs["official_split"] = audit
            requested, effective = resolve_split_ratios(current)
            assignment = SplitAssignment(indices,
                {stage: sorted(frame.iloc[rows].task_id.unique()) for stage, rows in indices.items()},
                requested, effective)
            save_split_manifest(current, frame_fingerprint(frame), assignment)
            current = resolve_dataset_config(current)
            write_processed_splits(current, frame, assignment)
            reactions = [record.smiles for record in build_reaction_inputs(frame, current)]
            for representation in METHODS:
                feature_config = deepcopy(current)
                feature_config["data"]["representation"] = representation
                feature_config = resolve_dataset_config(feature_config)
                prepare_features(feature_config, frame=frame, assignment=assignment,
                                 overwrite=rebuild_features, reaction_inputs=reactions, shared_cache=shared_cache)
            save_prepared_metadata(current, frame, resolved, continuous)
        summaries.append(summary)
        print(f"[ahneman] {'Checked' if check_only else 'Prepared'} {audit['split_name']}: "
              f"train={audit['train_rows']}, test={audit['test_rows']}; {summary['data_dir']}", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml", help="Read feature settings from this YAML")
    parser.add_argument("--split-name", "--split_name", nargs="+", action="extend", required=True,
                        help="Tab/split names, Plates1-3 (three splits), or all (23 splits)")
    parser.add_argument("--json", action="store_true", help="Also print the detailed JSON report")
    parser.add_argument("--workbook", help="Override the original Ahneman workbook")
    parser.add_argument("--check-only", action="store_true", help="Validate splits without writing data or features")
    parser.add_argument("--rebuild-features", action="store_true", help="Regenerate tensors; preserve existing CSVs")
    parser.add_argument("--gpu", help="CUDA visibility, configured before importing PyTorch")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    threads = config.get("preparation", {}).get("cpu_threads", 4)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("preparation.cpu_threads must be a positive integer")
    torch.set_num_threads(threads)
    summaries = prepare_ahneman(config, args.split_name, workbook=args.workbook,
                               check_only=args.check_only, rebuild_features=args.rebuild_features)
    print(f"[ahneman] {'Checked' if args.check_only else 'Completed'} {len(summaries)} selected split(s).", flush=True)
    if args.json:
        print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
