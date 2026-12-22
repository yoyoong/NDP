"""Shared benchmark sources, index splits, model dispatch and result helpers.

Model modules are imported only when constructing a predictor, after the task
entry point has configured CUDA visibility.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import import_module
import json
from math import isclose
import os
from pathlib import Path
import shutil
import tempfile
from typing import TYPE_CHECKING
import urllib.request

from src.util.artifacts import ROOT

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

CONDITION_COLUMNS = ("reagent", "catalyst", "ligand", "base", "solvent", "additive", "agents")
REACTION_COLUMNS = ("reaction_smiles", "reaction", "rxn", "text")
METRICS = ("r2", "mae", "rmse")
BH_DATASET = "Buchwald-Hartwig_Ahneman"
MODEL_MODULES = {
    "metarf": "benchmark.models.metarf.yield_prediction",
    "yieldbert": "benchmark.models.yieldbert.yield_prediction",
    "ua_gnn": "benchmark.models.ua_gnn.yield_prediction",
    "t5chem": "benchmark.models.t5chem.yield_prediction",
    "reamvp": "benchmark.models.reamvp.yield_prediction",
    "hiclr": "benchmark.models.hiclr.yield_prediction",
    "alignreact": "benchmark.models.alignreact.yield_prediction",
}
MODEL_DEFAULTS = {
    "metarf": {"epochs": 20, "train_batch_size": 20, "batch_size": 128},
    "yieldbert": {"epochs": 10, "train_batch_size": 16, "batch_size": 32},
    "ua_gnn": {"epochs": 500, "train_batch_size": 128, "batch_size": 128},
    "t5chem": {"epochs": 100, "train_batch_size": 32, "batch_size": 64},
    "reamvp": {"epochs": 50, "train_batch_size": 128, "batch_size": 128},
    "hiclr": {"epochs": 200, "train_batch_size": 32, "batch_size": 32},
    "alignreact": {"epochs": 200, "train_batch_size": 128, "batch_size": 128},
}


def dataset_directory(name=BH_DATASET):
    """One shared dataset directory, named <reaction>_<source/author>."""
    if (not isinstance(name, str) or "_" not in name or name.startswith("_")
            or name.endswith("_") or Path(name).name != name or "\\" in name):
        raise ValueError("Dataset names must use <reaction>_<source>, e.g. Buchwald-Hartwig_Ahneman")
    return ROOT / "benchmark/data" / name


def model_data_directory(model, dataset=BH_DATASET):
    """Keep model-specific processed inputs below the shared dataset."""
    if model not in MODEL_MODULES:
        raise ValueError(f"Unknown benchmark model: {model}")
    return dataset_directory(dataset) / model


def asset_path(path, model_root):
    """Relative asset paths may reach shared data outside a model directory."""
    return Path(os.path.relpath(Path(path).resolve(), Path(model_root).resolve())).as_posix()


def prepare_buchwald_hartwig_splits(*, repeats=5, seed=42):
    """All models prepare the same source and the same six split collections."""
    directory = dataset_directory()
    workbook = directory / "Dreher_and_Doyle_input_data.xlsx"
    frozen = directory / "bh_smiles_reference.json"
    reference = read_json(frozen)
    if sha256(workbook) != reference["source_workbook_sha256"]:
        raise ValueError("Shared BH workbook differs from the frozen reaction reference")
    source = {"path": workbook.name, "format": "buchwald_hartwig", "sheet_name": "FullCV_01",
              "sha256": sha256(workbook), "yield_units": "percent", "reaction_reference": frozen.name,
              "reaction_reference_sha256": sha256(frozen)}
    return generate_random_splits(directory, source, 3955, repeats=repeats, seed=seed,
                                  dataset="buchwald_hartwig_ahneman")


def make_predictor(model, checkpoint, train_data, *, device, batch_size):
    """Call a model's factory; predictors expose predict, metadata and weight hash."""
    if model not in MODEL_MODULES:
        raise ValueError(f"Unsupported model {model!r}; available: {', '.join(MODEL_MODULES)}")
    module = import_module(MODEL_MODULES[model])
    return module.create_predictor(checkpoint, train_data, device=device, batch_size=batch_size)


def fit_predictor(model, checkpoint, train_data, *, device, batch_size, output_dir,
                  epochs=None, train_batch_size=None, learning_rate=None, seed=42,
                  split_identity=None):
    """Fit one model on this split's training rows, without passing test labels."""
    if model not in MODEL_MODULES:
        raise ValueError(f"Unsupported model {model!r}; available: {', '.join(MODEL_MODULES)}")
    module = import_module(MODEL_MODULES[model])
    return module.train_predictor(
        checkpoint, train_data, device=device, batch_size=batch_size, output_dir=output_dir,
        epochs=MODEL_DEFAULTS[model]["epochs"] if epochs is None else epochs,
        train_batch_size=MODEL_DEFAULTS[model]["train_batch_size"] if train_batch_size is None else train_batch_size,
        learning_rate=learning_rate,
        seed=seed, split_identity=split_identity,
    )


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
    # Different model preparation jobs can request the same shared workbook.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".download", delete=False) as handle:
        temporary = Path(handle.name)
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
    import pandas as pd

    path = Path(path).resolve()
    frame = pd.read_csv(path, keep_default_na=False)
    return yield_data_from_frame(frame, path, yield_units=yield_units, label_column=label_column,
                                 reaction_column=reaction_column, condition_columns=condition_columns)


def yield_data_from_frame(frame, path, *, yield_units, label_column="yield", reaction_column=None,
                          condition_columns=CONDITION_COLUMNS):
    """Normalize one source table; its rows retain their source positions."""
    import numpy as np
    import pandas as pd

    path = Path(path).resolve()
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


def definition_identity(definition):
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


def build_official_reactions(frame, reference):
    """Serialize the BH reaction space with the frozen upstream RDKit catalog.

    This dataset conversion is shared by every model evaluating these index files.
    """
    canonical = reference["canonical_smiles"]
    return [".".join([canonical[row["Aryl halide"]], reference["amine"], reference["catalyst"],
                     canonical[row["Ligand"]], canonical[row["Base"]], canonical[row["Additive"]]])
            + ">>" + reference["product_by_aryl_halide"][row["Aryl halide"]]
            for row in frame.to_dict("records")]


def generate_random_splits(directory, source, n_rows, *, train_percentages=(70, 50, 30, 20, 10, 5),
                           repeats=5, seed=42, dataset):
    """Save one JSON per ratio, containing every repetition's indices.

    Each repetition uses the same permutation across ratios, making training sets
    nested for comparisons of sample efficiency. Repetitions use different seeds.
    """
    import numpy as np

    directory = Path(directory)
    if n_rows < 3 or repeats < 1 or seed < 0:
        raise ValueError("Need at least three rows, positive repeats and a nonnegative seed")
    paths = []
    for percent in train_percentages:
        if not 0 < percent < 100:
            raise ValueError("Training percentages must be between 0 and 100")
        n_train = n_rows * percent // 100
        if n_train < 2 or n_rows - n_train < 2:
            raise ValueError("Each split needs at least two training and two test rows")
        ratio = f"{percent:02d}_{100 - percent:02d}"
        splits = []
        for repeat in range(1, repeats + 1):
            actual_seed = seed + repeat - 1
            order = np.random.default_rng(actual_seed).permutation(n_rows).tolist()
            indices = {"train": order[:n_train], "val": [], "test": order[n_train:]}
            definition = {"dataset": dataset, "split_method": "random", "seed": actual_seed,
                          "split_ratios": [percent / 100, 0.0, (100 - percent) / 100],
                          "source": source, "row_indices_sha256": definition_identity(indices)}
            splits.append({"version": 1, "name": f"{ratio}_Random{repeat}",
                           "identity": definition_identity(definition), "definition": definition,
                           "n_rows": n_rows, "ratio": ratio, "repeat": repeat,
                           "row_indices": indices})
        path = directory / f"split_{ratio}_random_{repeats}.json"
        write_index_splits(path, splits)
        for previous in directory.glob(f"split_{ratio}_random_*.json"):
            if previous != path:
                previous.unlink()
        paths.append(path)
    return paths


def write_index_splits(path, splits):
    """Store common source/ratio metadata once and all repetitions in one file."""
    if not splits:
        raise ValueError("A split collection must contain at least one repetition")
    first = splits[0]
    common = {k: v for k, v in first["definition"].items() if k not in {"seed", "row_indices_sha256"}}
    entries = []
    for spec in splits:
        _validate_index_split(spec, path)
        definition = spec["definition"]
        if (spec["ratio"] != first["ratio"] or spec["n_rows"] != first["n_rows"]
                or {k: v for k, v in definition.items() if k not in {"seed", "row_indices_sha256"}} != common):
            raise ValueError("A split collection must share the same source, row count and ratio")
        entries.append({"name": spec["name"], "repeat": spec["repeat"], "seed": definition["seed"],
                        "identity": spec["identity"], "row_indices_sha256": definition["row_indices_sha256"],
                        "row_indices": spec["row_indices"]})
    collection = {"version": 2, "ratio": first["ratio"], "n_rows": first["n_rows"],
                  "n_repeats": len(entries), "definition": common, "splits": entries}
    _expand_index_splits(collection, path)
    write_json(path, collection)


def _validate_index_split(spec, path):
    if (spec.get("version") != 1 or not isinstance(spec.get("definition"), dict)
            or spec.get("identity") != definition_identity(spec["definition"])):
        raise ValueError(f"Invalid split definition or identity: {path}")
    n_rows, indices = spec.get("n_rows"), spec.get("row_indices", {})
    if spec["definition"].get("row_indices_sha256") != definition_identity(indices):
        raise ValueError(f"Split row indices checksum does not match its definition: {path}")
    if (type(n_rows) is not int or n_rows < 3 or set(indices) != {"train", "val", "test"}
            or any(not isinstance(rows, list) or any(type(i) is not int or not 0 <= i < n_rows for i in rows)
                   or len(set(rows)) != len(rows) for rows in indices.values())
            or len(indices["train"]) < 2 or len(indices["test"]) < 2):
        raise ValueError(f"Invalid split row indices: {path}")
    groups = [set(indices[stage]) for stage in ("train", "val", "test")]
    if (any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2)))
            or set.union(*groups) != set(range(n_rows))):
        raise ValueError(f"Split indices overlap or do not cover the source: {path}")
    ratios = spec["definition"]["split_ratios"]
    if len(ratios) != 3 or not isclose(sum(ratios), 1, rel_tol=1e-5, abs_tol=1e-8) or any(r < 0 or r > 1 for r in ratios):
        raise ValueError(f"Invalid split ratios: {path}")
    expected_counts = [int(round(n_rows * r)) for r in ratios]
    if any(abs(len(indices[stage]) - count) > 1 for stage, count in zip(("train", "val", "test"), expected_counts)):
        raise ValueError(f"Split counts do not match its declared ratios: {path}")
    expected_ratio = f"{round(ratios[0] * 100):02d}_{round(ratios[2] * 100):02d}"
    if spec.get("ratio", expected_ratio) != expected_ratio:
        raise ValueError(f"Split ratio label differs from its definition: {path}")
    spec["ratio"] = expected_ratio
    return spec


def _expand_index_splits(collection, path):
    if collection.get("version") == 1 and "prepared" in collection:
        return [_ndp_index_split(collection, Path(path))]
    if collection.get("version") == 1:
        spec = _validate_index_split(collection, path)
        spec.setdefault("name", f"{Path(path).parent.name}_{Path(path).stem}")
        return [spec]
    entries, count = collection.get("splits"), collection.get("n_repeats")
    if (collection.get("version") != 2 or not isinstance(collection.get("definition"), dict)
            or not isinstance(entries, list) or type(count) is not int or count < 1 or len(entries) != count
            or any(not isinstance(entry, dict) for entry in entries)):
        raise ValueError(f"Invalid split collection or repetition count: {path}")
    if (any(type(entry.get("repeat")) is not int for entry in entries)
            or {entry["repeat"] for entry in entries} != set(range(1, count + 1))
            or any(type(entry.get("seed")) is not int or entry["seed"] < 0 for entry in entries)
            or len({entry["seed"] for entry in entries}) != count
            or any(not isinstance(entry.get("name"), str) or not entry["name"] for entry in entries)
            or len({entry["name"] for entry in entries}) != count):
        raise ValueError(f"Split repetitions, seeds and names must be unique and valid: {path}")
    specs = []
    for entry in entries:
        definition = {**collection["definition"], "seed": entry["seed"],
                      "row_indices_sha256": entry.get("row_indices_sha256")}
        spec = {"version": 1, "name": entry["name"], "repeat": entry["repeat"],
                "identity": entry.get("identity"), "definition": definition,
                "n_rows": collection.get("n_rows"), "ratio": collection.get("ratio"),
                "row_indices": entry.get("row_indices", {})}
        specs.append(_validate_index_split(spec, f"{path} ({entry['name']})"))
    return specs


def _ndp_index_split(manifest, path):
    """Adapt NDP's prepared manifest without rewriting it or changing membership."""
    definition = manifest.get("definition")
    prepared = manifest.get("prepared", {})
    metadata = prepared.get("row_metadata", {})
    columns, rows = metadata.get("columns"), metadata.get("data")
    if (not isinstance(definition, dict) or manifest.get("identity") != definition_identity(definition)
            or definition.get("split_method") not in {"random", "ood"}
            or prepared.get("version") != 1 or not isinstance(columns, list)
            or any(not isinstance(column, str) for column in columns) or len(set(columns)) != len(columns)
            or not isinstance(rows, list) or len(rows) < 3
            or any(not isinstance(row, list) or len(row) != len(columns) for row in rows)):
        raise ValueError(f"Invalid NDP prepared split definition or row metadata: {path}")
    n_rows = len(rows)
    indices = manifest.get("row_indices", {})
    if (set(indices) != {"train", "val", "test"}
            or any(not isinstance(values, list) or any(type(i) is not int or not 0 <= i < n_rows for i in values)
                   or len(set(values)) != len(values) for values in indices.values())
            or len(indices["train"]) < 2 or len(indices["test"]) < 2):
        raise ValueError(f"Invalid NDP split row indices: {path}")
    train, val, test = (set(indices[stage]) for stage in ("train", "val", "test"))
    method = definition["split_method"]
    validation = "independent_split" if val else "none"
    if val and method == "ood" and indices["val"] == indices["test"]:
        validation = "test"
    elif (val and method == "random" and val <= train
          and isinstance(definition.get("split_ratios"), list) and len(definition["split_ratios"]) == 3
          and definition["split_ratios"][1] == 0):
        validation = "training_subset_10_percent"
    if (train & test or (val & (train | test) and validation == "independent_split")
            or train | val | test != set(range(n_rows))):
        raise ValueError(f"NDP split indices overlap or do not cover the prepared rows: {path}")
    stages = ["train", "test"] if validation in {"test", "training_subset_10_percent"} else [
        stage for stage in ("train", "val", "test") if indices[stage]]
    hashes = prepared.get("csv_sha256", {})
    if any(not isinstance(hashes.get(stage), str) or len(hashes[stage]) != 64 for stage in stages):
        raise ValueError(f"Missing NDP prepared CSV checksums: {path}")
    source = {"format": "ndp_prepared", "path": ".", "yield_units": "fraction",
              "csv_sha256": {stage: hashes[stage] for stage in stages},
              "row_metadata_sha256": definition_identity(metadata),
              "frame_fingerprint": manifest.get("frame_fingerprint"),
              "reaction_representation": "prepared_components"}
    if definition.get("dataset") == "buchwald_hartwig_ahneman":
        if definition.get("processor") != "buchwald_ahneman":
            raise ValueError(f"BH NDP splits require the buchwald_ahneman processor: {path}")
        reference = dataset_directory() / "bh_smiles_reference.json"
        workbook = dataset_directory() / "Dreher_and_Doyle_input_data.xlsx"
        source.update(reaction_representation="official_buchwald_hartwig",
                      reaction_reference=asset_path(reference, path.parent), reaction_reference_sha256=sha256(reference),
                      benchmark_workbook=asset_path(workbook, path.parent), benchmark_workbook_sha256=sha256(workbook))
    counts = [len(train), len(val) if validation == "independent_split" else 0, len(test)]
    if method == "ood":
        name = f"OOD_{definition['ood_type']}_{definition.get('ood_tag', path.parent.name)}"
        ratio = name  # Distinct held-out chemistries are not random repetitions.
    else:
        name = f"{path.parent.parent.name}_{path.parent.name}"
        ratio = f"{round(counts[0] / n_rows * 100):02d}_{round(counts[2] / n_rows * 100):02d}"
    adapted = {**definition, "ndp_split_identity": manifest["identity"], "source": source,
               "row_indices_sha256": definition_identity(indices),
               "validation_source": validation, "split_ratios": [n / n_rows for n in counts]}
    return {"version": 1, "name": name, "identity": definition_identity(adapted), "definition": adapted,
            "n_rows": n_rows, "ratio": ratio, "row_indices": indices}


def read_index_splits(path):
    """Read benchmark collections, legacy splits and NDP prepared manifests."""
    return _expand_index_splits(read_json(path), Path(path).resolve())


def read_index_split(path, *, run_name=None):
    specs = read_index_splits(path)
    if run_name is not None:
        matches = [spec for spec in specs if spec["name"] == run_name]
        if not matches:
            raise ValueError(f"Unknown run {run_name!r} in {path}")
        return matches[0]
    if len(specs) != 1:
        raise ValueError(f"Multiple random splits in {path}; select a run_name")
    return specs[0]


def _ndp_buchwald_reactions(frame, spec, path):
    """Match NDP source rows and chemistry before using the frozen BH strings.

    Prepared NDP labels remain authoritative, including their original clipping.
    Source labels are checked for alignment and never substituted for them.
    """
    import numpy as np
    import pandas as pd
    from rdkit import Chem

    source = spec["definition"]["source"]
    workbook = (path.parent / source["benchmark_workbook"]).resolve()
    reference_path = (path.parent / source["reaction_reference"]).resolve()
    reference = read_json(reference_path)
    if (sha256(workbook) != source["benchmark_workbook_sha256"]
            or sha256(reference_path) != source["reaction_reference_sha256"]
            or reference["source_workbook_sha256"] != sha256(workbook)):
        raise ValueError("Shared BH workbook/reference changed during NDP split loading")
    required = {"source_row", "reactants", "product", "catalyst", "ligand", "base", "additive", "yield"}
    if not required <= set(frame):
        raise ValueError(f"NDP BH rows lack required chemistry/source columns: {sorted(required - set(frame))}")
    original = pd.read_excel(workbook, sheet_name=spec["definition"].get("sheet_name", "FullCV_01"))
    positions = pd.to_numeric(frame["source_row"], errors="raise").to_numpy(dtype=np.float64)
    if (not np.isfinite(positions).all() or np.any(positions != np.floor(positions))
            or np.any(positions < 0) or np.any(positions >= len(original)) or len(set(positions)) != len(positions)):
        raise ValueError(f"Invalid NDP BH source_row alignment: {path}")
    expected = original.iloc[positions.astype(np.int64)].reset_index(drop=True)

    @lru_cache(maxsize=None)
    def molecules(text):
        result = []
        for piece in str(text).strip().split("."):
            mol = Chem.MolFromSmiles(piece)
            if mol is None:
                raise ValueError(f"Invalid molecule in NDP BH chemistry: {piece}")
            result.append(Chem.MolToSmiles(mol, canonical=True))
        return tuple(sorted(result))

    # NDP preserves the raw fixed precatalyst; upstream RXNFP uses its older
    # RDKit representation. Both are explicitly known BH input conventions.
    catalysts = {molecules(reference["catalyst"]),
                 molecules("O=S(=O)(O[Pd]1~[NH2]C2C=CC=CC=2C2C=CC=CC1=2)C(F)(F)F")}
    missing = {"", "__NONE__", "nan", "None"}
    for column in ("reagent", "solvent", "agents"):
        if column in frame and any(str(value).strip() not in missing for value in frame[column]):
            raise ValueError(f"NDP BH has additional {column} molecules outside the official input convention")
    reactions = build_official_reactions(expected, reference)
    for index, (row, raw, reaction) in enumerate(zip(frame.to_dict("records"), expected.to_dict("records"), reactions)):
        aryl, amine = reaction.split(">>")[0].split(".")[:2]
        aligned = (molecules(row["reactants"]) == molecules(aryl + "." + amine)
                   and molecules(row["product"]) == molecules(reaction.split(">>")[1])
                   and molecules(row["catalyst"]) in catalysts
                   and all(molecules(row[key]) == molecules(raw[column]) for key, column in
                           (("ligand", "Ligand"), ("base", "Base"), ("additive", "Additive"))))
        if not aligned:
            raise ValueError(f"NDP BH chemistry differs from its source_row at prepared row {index}: {path}")
    labels = pd.to_numeric(frame["yield"], errors="raise").to_numpy(dtype=np.float64) * 100
    if not np.allclose(labels, np.clip(expected["Output"].to_numpy(), 0, 100), rtol=0, atol=1e-7):
        raise ValueError(f"NDP BH yield labels differ from their source_row alignment: {path}")
    return reactions


def _load_ndp_index_data(spec, path, *, yield_units, label_column, reaction_column, condition_columns):
    import numpy as np
    import pandas as pd

    if yield_units not in {None, "fraction"}:
        raise ValueError("NDP prepared CSV yields are fractions; omit --yield-units or use fraction")
    source = spec["definition"]["source"]
    manifest = read_json(path)
    metadata = manifest["prepared"]["row_metadata"]
    if definition_identity(metadata) != source["row_metadata_sha256"]:
        raise ValueError(f"NDP row metadata changed while reading the split: {path}")
    tables = []
    for stage, expected_hash in source["csv_sha256"].items():
        csv = path.parent / f"{stage}.csv"
        if sha256(csv) != expected_hash:
            raise ValueError(f"NDP prepared CSV checksum does not match the split: {csv}")
        table = pd.read_csv(csv, keep_default_na=False)
        if (len(table) != len(spec["row_indices"][stage])
                or not {"reactants", "product", "yield"} <= set(table)
                or (tables and list(table.columns) != list(tables[0].columns))):
            raise ValueError(f"NDP prepared CSV row count or columns are invalid: {csv}")
        table.index = spec["row_indices"][stage]
        tables.append(table)
    table = pd.concat(tables).sort_index()
    # Build reactions from the exported molecular roles, not the internal
    # metadata's condition-free `reaction`/`reaction_core` strings.
    data = yield_data_from_frame(table, path, yield_units="fraction", label_column=label_column,
                                 reaction_column=reaction_column, condition_columns=condition_columns)
    frame = pd.DataFrame(metadata["data"], columns=metadata["columns"])
    frame = pd.concat([frame.drop(columns=table.columns, errors="ignore"), table], axis=1)
    frame["row_id"] = np.arange(len(frame))
    if source["reaction_representation"] == "official_buchwald_hartwig":
        data.reactions = _ndp_buchwald_reactions(frame, spec, path)
    frame["reaction_smiles"] = data.reactions
    stages = {stage: YieldData(path, frame.iloc[rows].reset_index(drop=True),
                              [data.reactions[i] for i in rows], data.labels[rows], "fraction")
              for stage, rows in spec["row_indices"].items()}
    return spec, stages


def load_index_data(path, *, run_name=None, yield_units=None, label_column="yield", reaction_column=None,
                    condition_columns=CONDITION_COLUMNS):
    """Read a shared source once per run and select train/val/test by iloc indices."""
    import numpy as np
    import pandas as pd

    path = Path(path).resolve()
    spec = read_index_split(path, run_name=run_name)
    source = spec["definition"]["source"]
    if source.get("format") == "ndp_prepared":
        return _load_ndp_index_data(spec, path, yield_units=yield_units, label_column=label_column,
                                    reaction_column=reaction_column, condition_columns=condition_columns)
    source_path = (path.parent / source["path"]).resolve()
    if sha256(source_path) != source["sha256"]:
        raise ValueError(f"Source checksum does not match the split: {source_path}")
    kind = source.get("format", "csv")
    if kind in {"xlsx", "buchwald_hartwig"}:
        frame = pd.read_excel(source_path, sheet_name=source.get("sheet_name", 0), keep_default_na=False)
    elif kind == "csv":
        frame = pd.read_csv(source_path, keep_default_na=False)
    else:
        raise ValueError(f"Unsupported source format: {kind}")
    if len(frame) != spec["n_rows"]:
        raise ValueError(f"Source row count differs from split: {source_path}")
    if kind == "buchwald_hartwig":
        reference_path = (path.parent / source["reaction_reference"]).resolve()
        reference = read_json(reference_path)
        if (sha256(reference_path) != source["reaction_reference_sha256"]
                or reference["source_workbook_sha256"] != source["sha256"]):
            raise ValueError(f"Reaction reference does not match the split: {reference_path}")
        frame["reaction_smiles"] = build_official_reactions(frame, reference)
        frame["yield"] = frame["Output"]
    frame = frame.rename(columns=source.get("columns", {}))
    frame["row_id"] = np.arange(len(frame))
    units = yield_units or source.get("yield_units", "fraction")
    data = yield_data_from_frame(frame, source_path, yield_units=units, label_column=label_column,
                                reaction_column=reaction_column, condition_columns=condition_columns)
    stages = {}
    for stage, rows in spec["row_indices"].items():
        stages[stage] = YieldData(data.path, data.frame.iloc[rows].reset_index(drop=True),
                                 [data.reactions[i] for i in rows], data.labels[rows], units)
    return spec, stages


def resolve_runs(*, split_json, model, checkpoint, selected=None):
    """Split JSONs describe data only; model weights stay CLI arguments."""
    if model not in MODEL_MODULES:
        raise ValueError(f"Unsupported model {model!r}; available: {', '.join(MODEL_MODULES)}")
    result = []
    for filename in split_json:
        path = Path(filename).resolve()
        for spec in read_index_splits(path):
            name = spec["name"]
            weights = str(checkpoint).format(run=name)
            result.append({"model": model, "name": name, "checkpoint": str(Path(weights).resolve()),
                           "split_json": str(path), "ratio": spec["ratio"],
                           "split_method": spec["definition"].get("split_method", "random")})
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
    import pandas as pd

    frame = pd.DataFrame(rows)
    result = []
    keys = ["model", "split", *[key for key in ("dataset", "split_method", "ood_type", "ood_tag")
                                if key in frame and frame[key].notna().any()], "ratio"]
    for values, group in frame.groupby(keys, sort=False, dropna=False):
        row = {key: None if pd.isna(value) else value for key, value in zip(keys, values)}
        row.update(n_runs=len(group), yield_units="percent")
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
        result.append(row)
    return result
