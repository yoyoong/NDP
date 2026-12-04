"""Feature settings, reaction inputs and cache preparation used by prepare_data."""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import pickle
import tempfile
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch
import yaml

from ..util.artifacts import ROOT

DEFAULT_CONFIG = ROOT / "configs" / "data.yaml"
METHODS = ("rxnfp", "drfp", "role_aware_morgan")
CACHE_VERSION = 4


def resolve_feature_config(config):
    result = copy.deepcopy(dict(config))
    # Resolved configs are self-contained, including when evaluating checkpoints.
    if "features" not in result:
        # Older input configs omitted features; use the current default template.
        with DEFAULT_CONFIG.open(encoding="utf-8") as handle:
            result["features"] = yaml.safe_load(handle)["features"]
    features = result["features"]
    method = result.setdefault("data", {}).setdefault("representation", "rxnfp")
    if method not in METHODS:
        raise ValueError(f"Unknown data.representation={method!r}; choose from {METHODS}")
    # Read old run YAMLs/checkpoints without requiring users to rewrite them.
    if "rxnfp" in result:
        features["rxnfp"].update(result.pop("rxnfp"))
    settings = features[method]
    if method == "rxnfp":
        dimension = int(settings["embedding_dim"])
        if settings.get("input_format", "role_separated") not in {"precursors", "role_separated"}:
            raise ValueError("rxnfp.input_format must be 'precursors' or 'role_separated'")
    else:
        bits = int(settings["n_bits"])
        radius = int(settings["radius"])
        if bits < 1 or radius < 0:
            raise ValueError(f"{method}: n_bits must be positive and radius nonnegative")
        dimension = bits if method == "drfp" else 6 * bits + 6
        if method == "drfp" and not 0 <= int(settings.get("min_radius", 0)) <= radius:
            raise ValueError("drfp.min_radius must lie between 0 and radius")
        if method == "role_aware_morgan" and float(settings["count_clip"]) <= 0:
            raise ValueError("role_aware_morgan.count_clip must be positive")
    if dimension < 1:
        raise ValueError("Feature dimension must be positive")
    features["embedding_dim"] = dimension
    # The model constructor retains this field for checkpoint compatibility.
    result.setdefault("model", {}).setdefault(
        "condition_embedding_dims", copy.deepcopy(features["condition_embedding_dims"]),
    )
    return result


def feature_signature(config):
    method = config["data"]["representation"]
    settings = dict(config["features"][method])
    # Device and batching do not change the mathematical representation.
    for name in ("batch_size", "force_cpu"):
        settings.pop(name, None)
    definition = {"schema": CACHE_VERSION, "method": method, "settings": settings,
                  "inputs": config["features"]["inputs"]}
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


def extraction_hint(config):
    return "Run python -m src.data.prepare_data --config configs/data.yaml to prepare or repair the data."


def feature_row_keys(frame, config):
    """Identify source chemistry independently of labels, tasks and partitions."""
    columns = ["source_row", "__predefined_split", "__predefined_source_row",
               "reaction", "reaction_core", "product",
               *config["features"]["inputs"].get("agent_columns", [])]
    columns = list(dict.fromkeys(name for name in columns if name in frame))
    keys = []
    for values in frame[columns].itertuples(index=False, name=None):
        normalized = [None if pd.isna(value) or str(value).strip() in {"", "__NONE__", "nan", "None"}
                      else str(value).strip() for value in values]
        keys.append(hashlib.sha256(json.dumps(list(zip(columns, normalized))).encode()).hexdigest())
    return keys


def _cache_header(config):
    return {
        "version": CACHE_VERSION, "layout": "stage_embeddings_v1",
        "dataset": config["data"]["dataset"],
        "representation": config["data"]["representation"],
        "feature_signature": feature_signature(config),
        "embedding_dim": int(config["features"]["embedding_dim"]),
    }


def _split_metadata(config, assignment):
    return {
        "split_method": config["data"]["split_method"],
        "task_fields": list(config["data"]["task_fields"]),
        "min_task_size": int(config["data"].get("split_min_task_size", config["data"].get("min_task_size", 1))),
        "seed": int(config["data"].get("split_seed", config["seed"])),
        "requested_ratios": assignment.requested_ratios,
        "effective_ratios": assignment.effective_ratios,
    }


def _load_bank(config, split, *, path=None):
    path = Path(config["paths"]["embedding_caches"][split] if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f"{split} feature cache not found: {path}. {extraction_hint(config)}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid feature cache: {path}. {extraction_hint(config)}")
    expected = {**_cache_header(config), "split": split}
    changed = [key for key, value in expected.items() if payload.get(key) != value]
    if changed:
        raise ValueError(f"Stale feature cache {path}; changed: {changed}. {extraction_hint(config)}")
    keys, ids = payload.get("row_keys"), payload.get("row_feature_ids")
    if (not isinstance(keys, list) or not isinstance(ids, list) or len(keys) != len(ids)
            or any(not isinstance(value, str) for value in [*keys, *ids])
            or not isinstance(payload.get("embeddings"), dict)
            or not isinstance(payload.get("reaction_smiles"), dict)):
        raise ValueError(f"Invalid row alignment in {path}. {extraction_hint(config)}")
    return payload


def load_feature_caches(config, frame, assignment, *, payload=None, return_reactions=False):
    """Validate stage membership and align cached vectors with model rows."""
    keys = frame["__feature_row_key"].tolist()
    if payload is None:
        from src.data.splits import artifact_stages
        lookup, embeddings = {}, {}
        reactions = [None] * len(frame)
        for name in artifact_stages(config):
            indices = assignment.row_indices[name]
            bank = _load_bank(config, name)
            if (bank.get("split_metadata") != _split_metadata(config, assignment)
                    or bank.get("row_indices") != indices
                    or bank["row_keys"] != [keys[index] for index in indices]):
                raise ValueError(f"Stale {name} feature cache; split membership changed. {extraction_hint(config)}")
            lookup.update(zip(bank["row_keys"], bank["row_feature_ids"]))
            embeddings.update(bank["embeddings"])
            if return_reactions:
                for index, key in zip(indices, bank["row_feature_ids"]):
                    reactions[index] = bank["reaction_smiles"].get(key)
    else:
        lookup = dict(zip(payload["row_keys"], payload["row_feature_ids"]))
        embeddings = payload["embeddings"]
    missing = set(keys) - set(lookup)
    if missing:
        raise ValueError(f"Stale feature cache: {len(missing)} source rows have missing/changed molecular inputs. "
                         f"{extraction_hint(config)}")
    checked = {}
    for key in {lookup[row] for row in keys}:
        value = embeddings.get(key)
        if (not isinstance(value, torch.Tensor) or value.shape != (int(config["features"]["embedding_dim"]),)
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid feature vector {key}. {extraction_hint(config)}")
        checked[key] = value.float()
    vectors = {name: {index: checked[lookup[keys[index]]] for index in indices}
               for name, indices in assignment.row_indices.items()}
    if return_reactions:
        if payload is not None:
            reactions = [payload["reaction_smiles"].get(lookup[key]) for key in keys]
        if any(not isinstance(value, str) or not value for value in reactions):
            raise ValueError(f"Feature caches lack reaction inputs. {extraction_hint(config)}")
        return vectors, assignment.row_indices, reactions
    return vectors, assignment.row_indices


@dataclass(frozen=True)
class ReactionComponents:
    reactants: tuple[str, ...]
    agents: tuple[str, ...]
    products: tuple[str, ...]

    @property
    def smiles(self):
        return ">".join(".".join(role) for role in (self.reactants, self.agents, self.products))


@lru_cache(maxsize=100000)
def canonical_components(value):
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(value)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid molecular SMILES: {value!r}")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return tuple(sorted(Chem.MolToSmiles(molecule, canonical=True).split(".")))


def parse_reaction(value):
    sections = str(value).split(">")
    if len(sections) != 3 or not sections[0] or not sections[2]:
        raise ValueError(f"Expected reactants>agents>products with nonempty endpoints: {value!r}")
    return ReactionComponents(*(canonical_components(section) if section else () for section in sections))


def build_reaction_inputs(frame, config):
    settings = config["features"]["inputs"]
    mappings = settings.get("smiles_mappings", {})
    inferred = None
    # Perera's public TSV puts substrates, catalysts and conditions on the left.
    # The existing dataset-specific substrate inference isolates the coupling pair.
    if config["data"]["processor"] == "suzuki_perera" and "reaction_core" not in frame:
        from ..data.dataset import infer_reaction_cores
        substrates = frame.copy()
        substrates["task_id"] = substrates[["electrophile", "nucleophile"]].astype(str).agg(" || ".join, axis=1)
        inferred = infer_reaction_cores(substrates.drop(columns=["task_core"], errors="ignore"))
    records, unresolved = [], set()
    for index, row in frame.iterrows():
        try:
            original = parse_reaction(row["reaction"])
            core_value = row.get("reaction_core")
            if inferred is not None:
                core_value = inferred[substrates.loc[index, "task_id"]]
            core = parse_reaction(core_value) if pd.notna(core_value) else original
            reactants = list(core.reactants)
            # Keep original constants and middle-field agents, even if absent
            # from the categorical-condition configuration.
            agents = list(original.agents)
            remaining = list(original.reactants)
            for molecule in reactants:
                if molecule in remaining:
                    remaining.remove(molecule)
            agents.extend(remaining)
            if core is original:
                agents = list(original.agents)
            for column in settings.get("agent_columns", []):
                value = row.get(column)
                if pd.isna(value) or str(value).strip() in {"", "__NONE__", "nan", "None"}:
                    continue
                value = str(value).strip()
                mapped = mappings.get(column, {}).get(value, value)
                try:
                    molecules = canonical_components(mapped)
                except ValueError:
                    if value in mappings.get(column, {}):
                        raise
                    unresolved.add((column, value))
                    continue
                # Merge duplicate source fields without doubling stoichiometry.
                for molecule in set(molecules):
                    while molecule in reactants:
                        reactants.remove(molecule)
                        agents.append(molecule)
                    missing = molecules.count(molecule) - agents.count(molecule)
                    agents.extend([molecule] * max(0, missing))
            if not reactants:
                raise ValueError("No reactants remain after assigning condition molecules")
            # Joint generation must not condition on the clean values of the
            # variables it is supposed to generate. Keep only substrate/product
            # chemistry in the fixed representation in this mode.
            if not settings.get("include_conditions", True):
                agents = []
            records.append(ReactionComponents(tuple(sorted(reactants)), tuple(sorted(agents)), core.products))
        except ValueError as error:
            raise ValueError(f"Reaction row {index}, source_row={row['source_row']}: {error}") from error
    if unresolved:
        examples = ", ".join(f"{key}={value!r}" for key, value in sorted(unresolved)[:5])
        warnings.warn(
            f"{len(unresolved)} condition labels are not SMILES ({examples}). "
            "They remain categorical inputs; molecules already in reaction SMILES are retained. "
            "To add their molecular structures, set features.inputs.smiles_mappings in configs/data.yaml.",
            stacklevel=2,
        )
    return records


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_features(method, reactions, settings):
    if method == "rxnfp":
        from .rxnfp_features import generate_rxnfp
        return generate_rxnfp(reactions, settings)
    if method == "drfp":
        from .drfp_features import generate_drfp
        return generate_drfp(reactions, settings)
    if method == "role_aware_morgan":
        from .morgan_features import generate_role_aware_morgan
        return generate_role_aware_morgan(reactions, settings)
    raise ValueError(f"Unknown representation: {method}")


def prepare_features(config, *, frame=None, assignment=None, overwrite=False,
                     reaction_inputs=None, shared_cache=None):
    """Prepare three stage caches, reusing fingerprints across changed splits.

    File names are stable. Feature settings, row keys and split membership are
    validated inside each file, so changing grouping, seed or molecular inputs
    cannot silently reuse an incompatible cache.
    """
    from src.data.dataset import load_reaction_frame, resolve_dataset_config, create_data_split
    from src.util.artifacts import local_path

    config = resolve_dataset_config(config)
    if frame is None:
        frame, _, _ = load_reaction_frame(config)
    if assignment is None:
        assignment = create_data_split(frame, config)
    reactions = (reaction_inputs if reaction_inputs is not None else
                 [record.smiles for record in build_reaction_inputs(frame, config)])
    if len(reactions) != len(frame):
        raise ValueError("Reaction inputs must align with the prepared frame")
    ids = [hashlib.sha256(value.encode()).hexdigest() for value in reactions]
    unique = dict(zip(ids, reactions))
    row_keys = frame["__feature_row_key"].tolist()
    method = config["data"]["representation"]
    dimension = int(config["features"]["embedding_dim"])
    paths = {name: local_path(path) for name, path in config["paths"]["embedding_caches"].items()}
    directory = paths["train"].parent
    directory.mkdir(parents=True, exist_ok=True)
    metadata = _split_metadata(config, assignment)
    shared = shared_cache.setdefault(feature_signature(config), {}) if shared_cache is not None else {}
    with (directory / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        banks, embeddings, damaged = {}, {}, set()
        if not overwrite:
            embeddings.update({key: shared[key] for key in unique if key in shared})
        for name, path in paths.items():
            if path.is_file() and not overwrite:
                try:
                    bank = _load_bank(config, name)
                except (EOFError, OSError, ValueError, TypeError, RuntimeError, pickle.UnpicklingError) as error:
                    print(f"[features] Rebuilding unusable {method}/{name} cache: {error}", flush=True)
                    continue
                banks[name] = bank
                cached_reactions = bank["reaction_smiles"]
                if not set(bank["row_feature_ids"]).issubset(bank["embeddings"]):
                    damaged.add(name)
                for key, value in bank["embeddings"].items():
                    if (key in unique and cached_reactions.get(key) == unique[key]
                            and isinstance(value, torch.Tensor) and value.shape == (dimension,)
                            and torch.isfinite(value).all()):
                        embeddings[key] = value
                    elif key in unique:
                        damaged.add(name)
        # Different partitions can share molecular vectors. Reuse compatible
        # siblings so Random2 does not encode the whole dataset a second time.
        if not overwrite and set(unique) - set(embeddings):
            from src.data.splits import dataset_split_directories
            for sibling in dataset_split_directories(config):
                if sibling == directory.parent:
                    continue
                for name in paths:
                    path = sibling / method / f"{name}.pt"
                    if not path.is_file():
                        continue
                    try:
                        bank = _load_bank(config, name, path=path)
                    except (EOFError, OSError, ValueError, TypeError, RuntimeError, pickle.UnpicklingError):
                        continue
                    for key, value in bank["embeddings"].items():
                        if (key in unique and bank["reaction_smiles"].get(key) == unique[key]
                                and isinstance(value, torch.Tensor) and value.shape == (dimension,)
                                and torch.isfinite(value).all()):
                            embeddings[key] = value
                if not set(unique) - set(embeddings):
                    break
        missing = sorted(set(unique) - set(embeddings))
        if missing:
            print(f"[features] {method}: extracting {len(missing)} current reaction fingerprints", flush=True)
            values = generate_features(method, [unique[key] for key in missing], config["features"][method])
            if values.shape != (len(missing), dimension) or not torch.isfinite(values).all():
                raise ValueError(f"Expected finite {method} features {(len(missing), dimension)}, got {tuple(values.shape)}")
            embeddings.update({key: values[i].detach().cpu().float().clone() for i, key in enumerate(missing)})
        if shared_cache is not None:
            shared.update(embeddings)
        for name in paths:
            indices = assignment.row_indices[name]
            keys = [row_keys[index] for index in indices]
            feature_ids = [ids[index] for index in indices]
            stage_ids = set(feature_ids)
            old = banks.get(name, {})
            # Rewriting also repairs a corrupt/missing vector in an otherwise
            # valid file. A label change alone never requires re-encoding.
            repair = name in damaged or bool(stage_ids.intersection(missing))
            if (overwrite or repair or old.get("row_keys") != keys
                    or old.get("row_feature_ids") != feature_ids
                    or old.get("row_indices") != indices
                    or old.get("split_metadata") != metadata):
                stage = {**_cache_header(config), "split": name,
                         "split_metadata": metadata, "row_indices": indices,
                         "source_rows": frame.iloc[indices]["source_row"].tolist(),
                         "row_keys": keys, "row_feature_ids": feature_ids,
                         "embeddings": {key: embeddings[key] for key in stage_ids},
                         "reaction_smiles": {key: unique[key] for key in stage_ids}}
                atomic_write(paths[name], lambda temporary, stage=stage: torch.save(stage, temporary))
    print(f"[features] {method}: dim={dimension}, rows={len(frame)}, "
          f"generated={len(missing)}, caches={directory}", flush=True)
    return {**_cache_header(config), "row_keys": row_keys, "row_feature_ids": ids,
            "embeddings": embeddings, "reaction_smiles": unique}
