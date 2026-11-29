"""Adapt the JNJ campaign from Neves et al.'s curated BH HTE collection."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd


NEVES_SOURCE = "JNJ HTE 2024"


@lru_cache(maxsize=100000)
def _canonical_smiles(value: str) -> str:
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(value)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid Neves SMILES: {value!r}")
    return Chem.MolToSmiles(molecule, canonical=True)


def prepare_buchwald_neves(frame: pd.DataFrame, dictionary: pd.DataFrame) -> pd.DataFrame:
    """Keep only JNJ rows, retaining positions in the complete input CSV.

    The reaction table is authoritative for structures; the reagent dictionary
    checks known names and fills missing structures. It covers only some of the
    campaign's reagents, so names absent from it must keep their table SMILES.
    Precomputed feature strings, success labels and published cluster splits
    never enter model inputs. Percentage yields follow the common [0, 1] policy.
    """
    required = ["Source", "Aryl SMILES", "Amine SMILES", "Product SMILES", "Yield"]
    missing = [name for name in required if name not in frame]
    if missing:
        raise KeyError(f"Neves data is missing required columns: {missing}")
    missing = [name for name in ["Role", "Name", "SMILES"] if name not in dictionary]
    if missing:
        raise KeyError(f"Neves reagent dictionary is missing required columns: {missing}")
    positions = np.flatnonzero(frame["Source"].eq(NEVES_SOURCE).to_numpy())
    if not len(positions):
        raise ValueError(f"Neves data contains no Source={NEVES_SOURCE!r} reactions")
    selected = frame.iloc[positions].reset_index(drop=True)
    prepared = pd.DataFrame({"source_row": positions})
    prepared["source_id"] = (
        selected["Unnamed: 0"].astype(str) if "Unnamed: 0" in selected
        else prepared["source_row"].astype(str)
    )
    for semantic, column in [("electrophile", "Aryl SMILES"),
                             ("nucleophile", "Amine SMILES"),
                             ("product", "Product SMILES")]:
        prepared[semantic] = selected[column].fillna("").astype(str).str.strip().map(_canonical_smiles)

    dictionary_filled_rows, dictionary_names_missing = {}, {}
    for role in ["Catalyst", "Base", "Solvent"]:
        semantic = role.lower()
        entries = dictionary.loc[dictionary["Role"].astype(str).str.strip().str.casefold().eq(semantic)]
        lookup = {}
        for name, value in entries[["Name", "SMILES"]].fillna("").itertuples(index=False, name=None):
            name, value = str(name).strip(), str(value).strip()
            if not name or not value:
                continue
            smiles = _canonical_smiles(value)
            if name in lookup and lookup[name] != smiles:
                raise ValueError(f"Conflicting Neves dictionary structures for {role} {name!r}")
            lookup[name] = smiles
        names = selected.get(f"{role} Name", pd.Series("", index=selected.index))
        names = names.fillna("").astype(str).str.strip()
        values = selected.get(f"{role} SMILES", pd.Series("", index=selected.index))
        values = values.fillna("").astype(str).str.strip()
        absent = values.eq("")
        values = values.mask(absent, names.map(lookup))
        unresolved = values.isna() | values.eq("")
        if unresolved.any():
            raise ValueError(f"Missing Neves {role} SMILES in table and dictionary: "
                             f"{names.loc[unresolved].unique().tolist()[:5]}")
        prepared[semantic] = values.map(_canonical_smiles)
        expected = names.map(lookup)
        conflicts = expected.notna() & prepared[semantic].ne(expected)
        if conflicts.any():
            raise ValueError(f"Neves {role} SMILES disagree with reagent dictionary: "
                             f"{names.loc[conflicts].unique().tolist()[:5]}")
        dictionary_filled_rows[semantic] = int(absent.sum())
        dictionary_names_missing[semantic] = sorted(set(names) - set(lookup) - {""})

    percentages = pd.to_numeric(selected["Yield"], errors="coerce")
    if not np.isfinite(percentages).all():
        raise ValueError("Neves Yield contains missing/non-finite percentage yields")
    prepared["yield"] = (percentages / 100.0).clip(0.0, 1.0)
    prepared["reaction_core"] = (
        prepared["electrophile"] + "." + prepared["nucleophile"] + ">>" + prepared["product"]
    )
    prepared["reaction"] = prepared["reaction_core"]
    prepared.attrs["source_preprocessing"] = {
        "source_rows": len(frame), "selected_source": NEVES_SOURCE,
        "retained_rows": len(prepared), "excluded_other_sources": len(frame) - len(prepared),
        "dictionary_filled_rows": dictionary_filled_rows,
        "dictionary_names_missing": dictionary_names_missing,
        "yield_policy": "percentage / 100, clipped to [0, 1]",
        "yield_clipped_rows": int((~percentages.between(0, 100)).sum()),
    }
    return prepared
