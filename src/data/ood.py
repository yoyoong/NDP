"""Dataset-independent field names and explicit value selection for OOD splits."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.features.extract_features import build_reaction_inputs, canonical_components


OOD_TYPES = (
    "reactants", "reaction", "product", "catalyst", "ligand", "base", "solvent",
    "additive", "reagent", "electrophile", "nucleophile", "alcohol", "sulfonyl_fluoride",
    "temperature", "time",
)


def normalize_value(value, *, molecular=False, numeric=False):
    text = str(value).strip()
    if not text or text in {"__NONE__", "nan", "None"}:
        raise ValueError("OOD values must be nonempty observed values")
    if numeric:
        number = float(text)
        if not math.isfinite(number):
            raise ValueError("OOD numeric values must be finite")
        return format(number, ".12g")
    try:
        return ".".join(canonical_components(text))
    except ValueError:
        if molecular:
            raise ValueError(f"data.ood_type=reactants requires molecular SMILES, got {value!r}") from None
        return text


def resolve_ood_settings(data):
    tag = data.get("ood_tag")
    if (not isinstance(tag, str) or not tag or tag != tag.strip()
            or tag in {".", "..", ".prepare.lock"}
            or any(character in tag for character in ("/", "\\"))
            or any(ord(character) < 32 or ord(character) == 127 for character in tag)):
        raise ValueError("data.ood_tag must be a nonempty single folder name, e.g. Halide_Br")
    kind = data.setdefault("ood_type", "reactants")
    if kind not in OOD_TYPES:
        raise ValueError(f"Unknown data.ood_type={kind!r}; choose from {OOD_TYPES}. Use reactants for substrates")
    selection = data.get("ood_values")
    if not isinstance(selection, dict) or set(selection) - {"train", "test"}:
        raise ValueError("data.ood_values must contain train or test; set exactly one nonempty list")
    for stage, values in selection.items():
        if values is not None and (not isinstance(values, list) or any(
            isinstance(value, bool) or not isinstance(value, (str, int, float)) for value in values
        )):
            raise ValueError(f"data.ood_values.{stage} must be a list of field values or null")
    active = [stage for stage in ("train", "test") if selection.get(stage)]
    if len(active) != 1:
        raise ValueError("Set exactly one of data.ood_values.train or data.ood_values.test to a nonempty list")
    stage = active[0]
    data["ood_values"] = {stage: sorted(set(normalize_value(
        value, molecular=kind == "reactants", numeric=kind in {"temperature", "time"},
    ) for value in selection[stage]))}


def ood_test_mask(frame, config):
    """Match any listed molecule for reactants, or the complete value of a field."""
    data = config["data"]
    kind = data["ood_type"]
    stage, values = next(iter(data["ood_values"].items()))
    wanted = set(values)
    if kind == "reactants":
        candidates = [set(record.reactants) for record in build_reaction_inputs(frame, config)]
    else:
        if kind not in frame:
            raise ValueError(f"data.ood_type={kind!r} is unavailable in {data['dataset']}")
        candidates = []
        for value in frame[kind]:
            if pd.isna(value) or str(value).strip() in {"", "__NONE__", "nan", "None"}:
                candidates.append(set())
            else:
                candidates.append({normalize_value(value, numeric=kind in {"temperature", "time"})})
    observed = set().union(*candidates)
    missing = wanted - observed
    if missing:
        raise ValueError(f"Unknown data.ood_values.{stage} for {data['dataset']}/{kind}: {sorted(missing)}; "
                         f"observed examples: {sorted(observed)[:10]}")
    selected = np.asarray([bool(wanted & row) for row in candidates], dtype=bool)
    test = selected if stage == "test" else ~selected
    if not test.any() or test.all():
        raise ValueError("OOD value selection must leave both train and test nonempty")
    return test
