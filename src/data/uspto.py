"""Normalize the supplied USPTO grams/subgrams yield-prediction tables."""
from __future__ import annotations

from functools import lru_cache
import warnings

import numpy as np
import pandas as pd


@lru_cache(maxsize=100000)
def _valid_smiles(value: str) -> bool:
    from rdkit import Chem, rdBase

    if not value or ">" in value:
        return False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(value)
    return molecule is not None and molecule.GetNumAtoms() > 0


def prepare_uspto_yield(frame: pd.DataFrame, yield_column: str,
                       invalid_smiles: str = "error") -> pd.DataFrame:
    """Restore reaction SMILES and normalize percentage labels explicitly.

    The reactant mixture includes unspecified reagent/solvent roles. Keep it
    intact as observed molecular input rather than inventing categorical fields.
    Product mass and patent metadata never become model input features.
    Invalid structures may be dropped with an explicit, traceable audit; source
    positions are assigned before filtering so row IDs never shift silently.
    """
    if invalid_smiles not in {"drop", "error"}:
        raise ValueError("data.invalid_smiles must be 'drop' or 'error'")
    required = ["tokenized_reactants_inputs", yield_column]
    missing = [name for name in required if name not in frame]
    if missing:
        raise KeyError(f"USPTO data is missing required columns: {missing}")
    product_column = next((name for name in ["products", "tokenized_products_inputs"]
                           if name in frame), None)
    if product_column is None:
        raise KeyError("USPTO data requires products or tokenized_products_inputs")

    chemistry = {}
    for name, column in [("reactants", "tokenized_reactants_inputs"), ("product", product_column)]:
        values = frame[column].fillna("").astype(str).str.replace(r"\s+", "", regex=True)
        chemistry[name] = values

    percentages = pd.to_numeric(frame[yield_column], errors="coerce")
    invalid = ~np.isfinite(percentages) | ~percentages.between(0, 100)
    if invalid.any():
        raise ValueError(f"USPTO {yield_column} contains {int(invalid.sum())} missing/invalid percentage yields")
    source_column = next((name for name in ["source_id", "Unnamed: 0"] if name in frame), None)
    source_ids = (frame[source_column].astype(str) if source_column is not None
                  else pd.Series(frame.index.astype(str), index=frame.index))
    prepared = pd.DataFrame({
        # A unique integer across the concatenated files is required by row_id
        # tensors; keep the original grants_... identifier separately.
        "source_row": np.arange(len(frame), dtype=np.int64),
        "source_id": source_ids,
        "reaction": chemistry["reactants"] + ">>" + chemistry["product"],
        "product": chemistry["product"],
        "yield": percentages / 100.0,
    }, index=frame.index)
    for name in ["__predefined_split", "__predefined_source_row"]:
        if name in frame:
            prepared[name] = frame[name].to_numpy()
    bad_fields = {}
    for name, values in chemistry.items():
        validity = {value: _valid_smiles(value) for value in values.unique()}
        bad_fields[name] = ~values.map(validity)
    bad = pd.DataFrame(bad_fields).any(axis=1).to_numpy()
    excluded = []
    for position in np.flatnonzero(bad):
        row = prepared.iloc[position]
        excluded.append({"source_row": int(row["source_row"]), "source_id": str(row["source_id"]),
                         "split": str(row.get("__predefined_split", "unknown")),
                         "invalid_fields": [name for name, mask in bad_fields.items() if mask.iloc[position]]})
    if excluded and invalid_smiles == "error":
        raise ValueError(f"USPTO has {len(excluded)} invalid SMILES rows; example IDs: "
                         f"{[row['source_id'] for row in excluded[:5]]}. "
                         "Set data.invalid_smiles: drop to exclude them with an audit.")
    prepared = prepared.iloc[np.flatnonzero(~bad)].copy()
    if prepared.empty:
        raise ValueError("USPTO contains no valid reaction SMILES rows")
    prepared.attrs["source_preprocessing"] = {
        "source_rows": len(frame), "retained_rows": len(prepared),
        "invalid_smiles_policy": invalid_smiles, "invalid_smiles_rows": len(excluded),
        "invalid_smiles_by_split": {name: sum(row["split"] == name for row in excluded)
                                    for name in ("train", "val", "test")},
        "excluded_rows": excluded,
    }
    if excluded:
        warnings.warn(f"USPTO: dropped {len(excluded)} rows with invalid SMILES; original IDs and "
                      "split counts are available in source_preprocessing "
                      "(training saves this audit in data_summary.json)",
                      UserWarning, stacklevel=2)
    return prepared
