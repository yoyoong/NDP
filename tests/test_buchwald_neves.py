"""Regression checks for campaign selection, chemistry and raw split alignment.

Run with: python -m unittest discover -s tests -p 'test_buchwald_neves.py'
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.buchwald_neves import NEVES_SOURCE, prepare_buchwald_neves
from src.data.dataset import (
    create_data_split, extract_processed_split_frames, load_reaction_frame, resolve_dataset_config,
)
from src.features.extract_features import build_reaction_inputs


class NevesDatasetTests(unittest.TestCase):
    def setUp(self):
        row = {
            "Source": NEVES_SOURCE, "Aryl SMILES": "Brc1ccccc1", "Amine SMILES": "CN",
            "Product SMILES": "CNc1ccccc1", "Catalyst Name": "shared", "Catalyst SMILES": "CC",
            "Base Name": "shared", "Base SMILES": "O", "Solvent Name": "table-only",
            "Solvent SMILES": "CO", "Yield": 0.5, "labels": 1, "DRFP": "[0 ... 1]",
        }
        other = {**row, "Source": "Dreher Doyle 2018", "Aryl SMILES": "invalid", "Yield": np.nan}
        self.raw = pd.DataFrame([
            other, row, other, {**row, "Aryl SMILES": "Clc1ccccc1"},
            {**row, "Aryl SMILES": "Ic1ccccc1"}, other,
            {**row, "Aryl SMILES": "Brc1cccnc1"}, {**row, "Yield": 114.3},
        ])
        self.raw["Unnamed: 0"] = np.arange(100, 100 + len(self.raw))
        self.dictionary = pd.DataFrame([
            {"Role": "Catalyst", "Name": "shared", "SMILES": "CC"},
            {"Role": "Base", "Name": "shared", "SMILES": "O"},
            {"Role": "Solvent", "Name": "other", "SMILES": "CCO"},
        ])

    def test_selection_preserves_positions_multiplicity_and_percentage_yields(self):
        before = self.raw.copy(deep=True)
        prepared = prepare_buchwald_neves(self.raw, self.dictionary)
        self.assertEqual(prepared.source_row.tolist(), [1, 3, 4, 6, 7])
        self.assertEqual(prepared.source_id.tolist(), ["101", "103", "104", "106", "107"])
        np.testing.assert_allclose(prepared["yield"], [.005, .005, .005, .005, 1.0])
        self.assertEqual(prepared.attrs["source_preprocessing"]["excluded_other_sources"], 3)
        self.assertEqual(prepared.attrs["source_preprocessing"]["yield_clipped_rows"], 1)
        self.assertNotIn("DRFP", prepared)
        self.assertNotIn("labels", prepared)
        pd.testing.assert_frame_equal(self.raw, before)

    def test_dictionary_is_role_specific_and_incomplete(self):
        self.raw.loc[1, "Catalyst SMILES"] = np.nan
        prepared = prepare_buchwald_neves(self.raw, self.dictionary)
        self.assertEqual(set(prepared.catalyst), {"CC"})
        self.assertEqual(set(prepared.base), {"O"})
        self.assertEqual(set(prepared.solvent), {"CO"})
        audit = prepared.attrs["source_preprocessing"]
        self.assertEqual(audit["dictionary_filled_rows"]["catalyst"], 1)
        self.assertEqual(audit["dictionary_names_missing"]["solvent"], ["table-only"])

    def test_missing_structures_and_conflicts_are_rejected(self):
        self.raw.loc[1, "Solvent SMILES"] = ""
        with self.assertRaisesRegex(ValueError, "Missing Neves Solvent"):
            prepare_buchwald_neves(self.raw, self.dictionary)
        self.raw.loc[1, "Solvent SMILES"] = "CO"
        self.raw.loc[1, "Catalyst SMILES"] = "CCC"
        with self.assertRaisesRegex(ValueError, "disagree with reagent dictionary"):
            prepare_buchwald_neves(self.raw, self.dictionary)

    def test_empty_campaign_and_nonfinite_yields_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "contains no Source"):
            prepare_buchwald_neves(self.raw.loc[self.raw.Source.ne(NEVES_SOURCE)], self.dictionary)
        for value in [np.nan, np.inf]:
            with self.subTest(value=value):
                self.raw.loc[1, "Yield"] = value
                with self.assertRaisesRegex(ValueError, "non-finite percentage yields"):
                    prepare_buchwald_neves(self.raw, self.dictionary)

    def test_split_exports_select_original_jnj_rows_for_each_grouping(self):
        with tempfile.TemporaryDirectory() as directory:
            raw_path, dictionary_path = Path(directory) / "raw.csv", Path(directory) / "dictionary.csv"
            self.raw.to_csv(raw_path, index=False)
            self.dictionary.to_csv(dictionary_path, index=False)
            for method in ["random", "ood"]:
                with self.subTest(method=method):
                    config = resolve_dataset_config({
                        "seed": 42,
                        "data": {"dataset": "neves", "representation": "drfp", "split_method": method,
                                 "random_split_ratios": [.5, .25, .25], "min_task_size": 1,
                                 "ood_type": "reactants", "ood_tag": "Halide_Br", "ood_values": {"test": ["Brc1ccccc1"]}},
                        "paths": {"raw_data": str(raw_path), "reagent_dictionary": str(dictionary_path)},
                    })
                    frame, _, continuous = load_reaction_frame(config)
                    self.assertEqual(len(frame), 5)
                    self.assertEqual(continuous, [])
                    self.assertEqual(config["data"]["categorical_conditions"], ["catalyst", "base", "solvent"])
                    assignment = create_data_split(frame, config)
                    exported = extract_processed_split_frames(config, frame, assignment)
                    for name, indices in assignment.row_indices.items():
                        rows = exported[name]
                        self.assertEqual(rows.columns.tolist(),
                                         ["reactants", "product", "catalyst", "base", "solvent", "yield"])
                        expected = frame.iloc[indices].reset_index(drop=True)
                        for field in ["product", "catalyst", "base", "solvent", "yield"]:
                            pd.testing.assert_series_equal(rows[field], expected[field])
                        self.assertTrue(rows.reactants.str.contains("CN", regex=False).all())
                    ids = [set(frame.iloc[assignment.row_indices[name]].source_row) for name in exported]
                    self.assertFalse(ids[0] & ids[2])
                    if method == "random":
                        self.assertFalse(ids[0] & ids[1] or ids[1] & ids[2])
                    else:
                        self.assertEqual(ids[1], ids[2])
                    self.assertEqual(set.union(*ids), {1, 3, 4, 6, 7})
                    if method == "ood":
                        tasks = [set(assignment.task_ids[name]) for name in exported]
                        self.assertFalse(tasks[0] & tasks[2])
                    config["features"]["inputs"]["include_conditions"] = True
                    records = build_reaction_inputs(frame, config)
                    self.assertEqual(set(records[0].agents), {"CC", "O", "CO"})
                    config["features"]["inputs"]["include_conditions"] = False
                    joint = build_reaction_inputs(frame, config)
                    self.assertTrue(all(not record.agents for record in joint))
                    self.assertEqual(records[0].reactants, joint[0].reactants)
                    self.assertEqual(records[0].products, joint[0].products)


if __name__ == "__main__":
    unittest.main()
