from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from src.data import ReactionTaskDataModule, resolve_dataset_config
from src.features.extract_features import (
    CACHE_VERSION, build_reaction_inputs, feature_signature, parse_reaction,
)
from src.features.drfp_features import generate_drfp
from src.features.morgan_features import generate_role_aware_morgan


class FeatureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = {
            "seed": 42,
            "data": {"dataset": "buchwald", "processor": "synthetic", "split_method": "random",
                     "representation": "role_aware_morgan", "split_ratios": [0.6, 0.2, 0.2],
                     "task_fields": ["electrophile", "nucleophile"], "min_task_size": 1,
                     "categorical_conditions": ["ligand"], "continuous_conditions": ["temperature"],
                     "task_batch_size": 1},
            "paths": {"raw_data": str(self.root / "raw.csv"), "data_root": str(self.root / "data")},
        }
        frame = pd.DataFrame({
            "source_row": list(reversed(range(20))), "electrophile": ["substrate"] * 20,
            "nucleophile": ["partner"] * 20, "reaction": ["CCBr.N>>CCN"] * 20,
            "reaction_core": ["CCBr.N>>CCN"] * 20,
            "ligand": ["CCO", "CCC"] * 10, "temperature": np.arange(20) + 20,
            "yield": np.linspace(0, 1, 20),
        })
        frame.to_csv(self.root / "raw.csv", index=False)

    def test_morgan_matches_reference_count_blocks_and_scalars(self):
        settings = {"radius": 2, "n_bits": 32, "count_clip": 50, "use_chirality": True}
        value = generate_role_aware_morgan(["CC.CC>O>CCO.N"], settings)[0].numpy()
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=32, includeChirality=True)
        def fp(smiles):
            return np.log1p(np.minimum(generator.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(smiles)), 50))
        r, m, p = 2 * fp("CC"), fp("O"), fp("CCO") + fp("N")
        expected = np.concatenate([r, m, p, p-r, p-(r+m), abs(p-(r+m)), [2, 1, 2, 1, 1, 5]])
        np.testing.assert_allclose(value, expected, atol=1e-6)

    def test_drfp_matches_author_encoder_and_includes_agents(self):
        from drfp import DrfpEncoder
        settings = {"n_bits": 128, "radius": 3, "batch_size": 1}
        reactions = ["CC>N>CCO", "CC>c1ccccc1>CCO"]
        result = generate_drfp(reactions, settings)
        expected = DrfpEncoder.encode(reactions, n_folded_length=128, radius=3)
        np.testing.assert_array_equal(result, np.asarray(expected))
        self.assertFalse(torch.equal(result[0], result[1]))

    def test_rxnfp_uses_pretrained_arrow_and_preserves_legacy_inputs(self):
        from src.features.rxnfp_features import format_rxnfp_inputs
        from rxnfp.tokenization import SmilesTokenizer
        import rxnfp

        tokenizer = SmilesTokenizer(str(Path(rxnfp.__file__).parent / "models/transformers/bert_ft/vocab.txt"))
        reactions = ["N.CC>O>CCO", "ClC1=NC=CC=C1.Cc1ccc(N)cc1>>Cc1ccc(Nc2ccccn2)cc1"]
        corrected = format_rxnfp_inputs(reactions, {"input_format": "precursors"})
        self.assertEqual(corrected[0], "CC.N.O>>CCO")
        self.assertEqual(corrected[1], reactions[1])
        self.assertEqual(tokenizer.convert_tokens_to_ids(tokenizer.tokenize(reactions[0])).count(tokenizer.unk_token_id), 2)
        self.assertNotIn(tokenizer.unk_token_id, tokenizer.convert_tokens_to_ids(tokenizer.tokenize(corrected[0])))
        self.assertEqual(format_rxnfp_inputs(reactions, {}), reactions)

    def test_rxnfp_format_changes_invalidate_only_rxnfp_caches(self):
        from src.utils import load_config
        from src.features.extract_features import FEATURES_CONFIG
        features = load_config(FEATURES_CONFIG)
        current = {"features": features, "data": {"representation": "rxnfp"}}
        legacy = copy.deepcopy(current)
        legacy["features"]["rxnfp"].pop("input_format")
        self.assertNotEqual(feature_signature(current), feature_signature(legacy))
        current["data"]["representation"] = legacy["data"]["representation"] = "drfp"
        self.assertEqual(feature_signature(current), feature_signature(legacy))

    def test_inputs_keep_conditions_products_and_strip_atom_maps(self):
        config = resolve_dataset_config(self.config)
        frame = pd.DataFrame([{"source_row": 0, "reaction": "[CH3:1][Br:2].N.O>>CN",
                               "reaction_core": "CBr.N>>CN", "ligand": "O", "base": "CCO"}])
        record = build_reaction_inputs(frame, config)[0]
        self.assertEqual(record.reactants, ("CBr", "N"))
        self.assertEqual(record.agents, ("CCO", "O"))
        self.assertEqual(record.products, ("CN",))
        self.assertNotIn(":1", record.smiles)
        with self.assertRaises(ValueError):
            parse_reaction("CC>O>")

    def test_training_prepares_selected_features_and_reuses_valid_cache(self):
        from src.features.extract_features import generate_features
        with patch("src.features.extract_features.generate_features", wraps=generate_features) as generate:
            data = ReactionTaskDataModule(self.config)
            data.setup()
            ReactionTaskDataModule(self.config).setup()
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(generate.call_args.args[0], "role_aware_morgan")
        self.assertFalse((self.root / "data/buchwald_hartwig_ahneman/features/drfp").exists())
        for name, tasks in data.tasks.items():
            for task in tasks:
                self.assertEqual(task["rxnfp"].shape, (len(task["y"]), 12294))
                self.assertTrue(torch.equal(task["row_id"], task["row_id"].sort().values))
                self.assertGreater(torch.unique(task["rxnfp"], dim=0).shape[0], 1)
                for i, source_row in enumerate(task["row_id"].tolist()):
                    ligand = "CCO" if (19 - source_row) % 2 == 0 else "CCC"
                    expected = generate_role_aware_morgan(
                        [f"CCBr.N>{ligand}>CCN"], data.config["features"]["role_aware_morgan"],
                    )[0]
                    torch.testing.assert_close(task["rxnfp"][i], expected)

    def test_task_split_also_has_row_specific_features(self):
        frame = pd.read_csv(self.root / "raw.csv")
        frame["electrophile"] = [f"s{i // 4}" for i in range(20)]
        frame.to_csv(self.root / "raw.csv", index=False)
        self.config["data"].update(split_method="substrate", split_ratios=[0.6, 0.2, 0.2])
        data = ReactionTaskDataModule(self.config)
        data.setup()
        for tasks in data.tasks.values():
            for task in tasks:
                self.assertEqual(task["rxnfp"].shape, (4, 12294))
                self.assertEqual(torch.unique(task["rxnfp"], dim=0).shape[0], 2)

    def test_split_changes_reuse_cache_and_changed_inputs_regenerate_one_vector(self):
        from src.features.extract_features import generate_features
        first = ReactionTaskDataModule(self.config)
        first.setup()
        changed = copy.deepcopy(self.config)
        changed["seed"] = 11
        with patch("src.features.extract_features.generate_features", side_effect=AssertionError("must reuse current vectors")):
            ReactionTaskDataModule(changed).setup()
        frame = pd.read_csv(self.root / "raw.csv")
        frame.loc[0, "ligand"] = "CCCO"
        frame.to_csv(self.root / "raw.csv", index=False)
        with patch("src.features.extract_features.generate_features", wraps=generate_features) as generate:
            latest = ReactionTaskDataModule(changed)
            latest.setup()
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(len(generate.call_args.args[1]), 1)
        path = Path(latest.config["paths"]["feature_bank"])
        payload = torch.load(path, weights_only=False)
        key = payload["row_feature_ids"][0]
        payload["embeddings"][key][0] = float("nan")
        torch.save(payload, path)
        with patch("src.features.extract_features.generate_features", wraps=generate_features) as generate:
            repaired = ReactionTaskDataModule(changed)
            repaired.setup()
        self.assertEqual(len(generate.call_args.args[1]), 1)
        self.assertTrue(all(torch.isfinite(task["rxnfp"]).all() for tasks in repaired.tasks.values() for task in tasks))

    def test_changed_parameters_and_corrupt_files_are_automatically_rebuilt(self):
        from src.features.extract_features import generate_features
        data = ReactionTaskDataModule(self.config)
        data.setup()
        changed = copy.deepcopy(data.config)
        old_signature = feature_signature(changed)
        changed["features"]["role_aware_morgan"]["radius"] = 3
        self.assertNotEqual(old_signature, feature_signature(changed))
        with patch("src.features.extract_features.generate_features", wraps=generate_features) as generate:
            latest = ReactionTaskDataModule(changed)
            latest.setup()
        self.assertEqual(len(generate.call_args.args[1]), 2)
        path = Path(latest.config["paths"]["feature_bank"])
        self.assertEqual(torch.load(path, weights_only=False)["feature_signature"], feature_signature(latest.config))
        path.write_bytes(b"incomplete tensor file")
        with patch("src.features.extract_features.generate_features", wraps=generate_features) as generate:
            repaired = ReactionTaskDataModule(changed)
            repaired.setup()
        self.assertEqual(len(generate.call_args.args[1]), 2)
        self.assertEqual(torch.load(path, weights_only=False)["version"], CACHE_VERSION)

    def test_labels_and_training_task_filters_do_not_change_cached_features(self):
        frame = pd.read_csv(self.root / "raw.csv")
        frame["electrophile"] = [f"s{i // 4}" for i in range(20)]
        frame.to_csv(self.root / "raw.csv", index=False)
        data = ReactionTaskDataModule(self.config)
        data.setup()
        path = Path(data.config["paths"]["feature_bank"])
        before = path.read_bytes()
        frame["yield"] = 1 - frame["yield"]
        frame.to_csv(self.root / "raw.csv", index=False)
        self.config["data"].update(split_method="substrate", min_task_size=1)
        with patch("src.features.extract_features.generate_features", side_effect=AssertionError("reuse extracted chemistry")):
            ReactionTaskDataModule(self.config).setup()
        self.assertEqual(before, path.read_bytes())

    def test_feature_config_has_no_dataset_selection_and_all_source_rows_are_current(self):
        from src.features.extract_features import FEATURES_CONFIG
        from src.utils import load_config
        settings = load_config(FEATURES_CONFIG)
        self.assertTrue({"datasets", "data", "paths", "methods"}.isdisjoint(settings))
        # Training keeps large-enough tasks; the cache still covers the full source.
        frame = pd.read_csv(self.root / "raw.csv")
        frame["electrophile"] = [f"s{i // 4}" for i in range(20)]
        frame.loc[19, "electrophile"] = "small_task"
        frame.to_csv(self.root / "raw.csv", index=False)
        self.config["data"].update(split_method="substrate", min_task_size=2)
        data = ReactionTaskDataModule(self.config)
        data.setup()
        payload = torch.load(data.config["paths"]["feature_bank"], weights_only=False)
        self.assertEqual(len(payload["row_keys"]), 20)
        self.assertEqual(len(data.frame), 19)


if __name__ == "__main__":
    unittest.main()
