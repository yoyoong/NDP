"""Check compact CSV exports and stage caches without generating real datasets."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch

from src.data.dataset import (
    DATASETS, PROJECT_DIR, ReactionTaskDataModule, create_data_split,
    load_reaction_frame, resolve_dataset_config,
)
from src.features.extract_features import load_feature_caches, prepare_features
from src.data.splits import select_data_directory, read_split_manifest
from src.data.prepare_data import preparation_split_configs
from src.data.prepared import save_prepared_metadata


def synthetic_features(method, reactions, settings):
    dimension = (settings["embedding_dim"] if method == "rxnfp" else
                 6 * settings["n_bits"] + 6 if method == "role_aware_morgan" else settings["n_bits"])
    values = [int(hashlib.sha256(value.encode()).hexdigest()[:8], 16) / 2**32 for value in reactions]
    return torch.tensor(values).unsqueeze(1).repeat(1, dimension)


class DataArtifactTests(unittest.TestCase):
    def setUp(self):
        parent = PROJECT_DIR / "outputs" / "validation"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="artifact-tests-", dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def config(self, dataset="buchwald_hartwig_neves", representation="drfp", seed=42):
        return resolve_dataset_config({
            "seed": seed,
            "data": {"dataset": dataset, "representation": representation, "split_method": "random",
                     "random_split_ratios": [.5, .25, .25], "min_task_size": 1, "task_batch_size": 1,
                     "ood_tag": "Halide_Br"},
            "paths": {"data_root": str(self.root)},
        })

    def table(self, path, sheet_name=0):
        if Path(path).name == "reagent_dictionary.csv":
            return pd.DataFrame({"Role": ["Catalyst"], "Name": ["Pd"], "SMILES": ["[Pd]"]})
        rows = []
        for index in range(9):
            base = ["O", "CO", "CCO"][index % 3]
            aryl = ["Clc1ccccc1", "Brc1ccccc1", "Ic1ccccc1"][index % 3]
            reaction = aryl + ".CN>CCO>CNc1ccccc1"
            row = {
                "reaction": reaction, "reaction_core": aryl + ".CN>>CNc1ccccc1",
                "electrophile": aryl, "nucleophile": "CN", "Aryl halide": aryl,
                "product": "CNc1ccccc1", "catalyst": "[Pd]", "ligand": "P",
                "base": base, "solvent": "CCO", "additive": "CO", "yield": index * 10,
                "temperature": 80, "time": 2, "alcohol": "CO", "sulfonyl_fluoride": "CS(=O)(=O)F",
                "Source": "JNJ HTE 2024", "Aryl SMILES": aryl, "Amine SMILES": "CN",
                "Product SMILES": "CNc1ccccc1", "Catalyst Name": "Pd", "Catalyst SMILES": "[Pd]",
                "Base Name": "Base" + str(index % 3), "Base SMILES": base,
                "Solvent Name": "EtOH", "Solvent SMILES": "CCO", "Yield": index * 10,
                "can_rxn_smiles": reaction, "new_reagent_smi": base, "new_catalyst_smi": "[Pd]",
                "new_solvent_smi": "CCO", "new_time": 2, "new_temperature": 80,
                "Yield (numerical)": index * 10,
                "tokenized_reactants_inputs": aryl + " . C N . C C O", "products": "CNc1ccccc1",
                "calc_yield_above": index * 10, "calc_yield_below": index * 10,
                "Unnamed: 0": index, "labels": 1,
                "DRFP": "old features", "QM": "old descriptors", "irrelevant_metadata": "discard",
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def test_all_datasets_export_compact_splits_and_reuse_each_representation(self):
        allowed = {"reactants", "product", "agents", "reagent", "catalyst", "ligand", "base",
                   "solvent", "additive", "temperature", "time", "yield"}
        for dataset in DATASETS:
            for representation in ["drfp", "rxnfp", "role_aware_morgan"]:
                with self.subTest(dataset=dataset, representation=representation):
                    config = self.config(dataset, representation)
                    with patch("src.data.dataset.read_table", side_effect=self.table), patch(
                        "src.features.extract_features.generate_features", side_effect=synthetic_features,
                    ) as encoder:
                        data = ReactionTaskDataModule(config)
                        data.setup()
                        self.assertEqual(encoder.call_count, 1)
                        stage_times, csv_times = {}, {}
                        for name in ["train", "val", "test"]:
                            csv_path = Path(data.config["paths"]["split_csvs"][name])
                            feature_path = Path(data.config["paths"]["embedding_caches"][name])
                            rows = pd.read_csv(csv_path)
                            self.assertTrue(set(rows).issubset(allowed))
                            self.assertTrue({"reactants", "product", "yield"}.issubset(rows))
                            self.assertTrue(rows["yield"].between(0, 1).all())
                            self.assertEqual(len(rows), data.split_row_counts[name])
                            cache = torch.load(feature_path, weights_only=False)
                            self.assertEqual(cache["row_indices"], data.split_assignment.row_indices[name])
                            self.assertEqual(len(cache["row_keys"]), len(rows))
                            self.assertEqual(cache["split"], name)
                            stage_times[name] = feature_path.stat().st_mtime_ns
                            csv_times[name] = csv_path.stat().st_mtime_ns
                        vectors, _ = load_feature_caches(data.config, data.frame, data.split_assignment)
                        positions = dict(zip(data.frame.source_row.astype(int), data.frame.index))
                        for name, tasks in data.tasks.items():
                            expected = torch.stack([
                                vectors[name][positions[int(row_id)]] for row_id in tasks[0]["row_id"]
                            ])
                            torch.testing.assert_close(tasks[0]["rxnfp"], expected)
                        encoder.reset_mock()
                        with patch("src.data.dataset.extract_processed_split_frames") as export:
                            ReactionTaskDataModule(config).setup()
                            export.assert_not_called()
                        encoder.assert_not_called()
                        self.assertEqual(stage_times, {
                            name: Path(config["paths"]["embedding_caches"][name]).stat().st_mtime_ns
                            for name in stage_times
                        })
                        self.assertEqual(csv_times, {
                            name: Path(config["paths"]["split_csvs"][name]).stat().st_mtime_ns
                            for name in csv_times
                        })
                    self.assertFalse((self.root / dataset / "features").exists())
                    self.assertFalse((self.root / dataset / "random").exists())

    def test_missing_stage_files_are_recreated_without_rewriting_existing_files(self):
        config = self.config()
        with patch("src.data.dataset.read_table", side_effect=self.table), patch(
            "src.features.extract_features.generate_features", side_effect=synthetic_features,
        ) as encoder:
            ReactionTaskDataModule(config).setup()
            paths = [Path(path) for kind in ["split_csvs", "embedding_caches"]
                     for path in config["paths"][kind].values()]
            before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in paths}
            deleted = {Path(config["paths"]["split_csvs"]["val"]),
                       Path(config["paths"]["embedding_caches"]["test"])}
            for path in deleted:
                path.unlink()
            encoder.reset_mock()
            ReactionTaskDataModule(config).setup()
            encoder.assert_not_called()
            for path in paths:
                self.assertTrue(path.is_file())
                if path not in deleted:
                    self.assertEqual((path.stat().st_mtime_ns, path.read_bytes()), before[path])

    def test_explicit_feature_rebuild_keeps_existing_csvs(self):
        config = self.config()
        with patch("src.data.dataset.read_table", side_effect=self.table), patch(
            "src.features.extract_features.generate_features", side_effect=synthetic_features,
        ) as encoder:
            ReactionTaskDataModule(config).setup()
            csv_times = {Path(path): Path(path).stat().st_mtime_ns
                         for path in config["paths"]["split_csvs"].values()}
            encoder.reset_mock()
            ReactionTaskDataModule(config, rebuild_cache=True).setup()
            self.assertEqual(encoder.call_count, 1)
            for path, modified in csv_times.items():
                self.assertEqual(path.stat().st_mtime_ns, modified)

    def test_changed_split_reuses_vectors_but_rejects_stale_membership(self):
        first = self.config()
        with patch("src.data.dataset.read_table", side_effect=self.table), patch(
            "src.features.extract_features.generate_features", side_effect=synthetic_features,
        ) as encoder:
            data = ReactionTaskDataModule(first)
            data.setup()
            for change in [{"seed": 123}, {"split_method": "ood", "ood_type": "base", "ood_values": {"test": ["O"]}}]:
                config = deepcopy(first)
                if "seed" in change:
                    config["seed"] = change["seed"]
                else:
                    config["data"].update(change)
                    config["data"].pop("task_fields")
                config = resolve_dataset_config(config)
                frame, _, _ = load_reaction_frame(config)
                assignment = create_data_split(frame, config)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    load_feature_caches(config, frame, assignment)
                encoder.reset_mock()
                data = ReactionTaskDataModule(config)
                data.setup()
                encoder.assert_not_called()
                load_feature_caches(config, frame, assignment)

    def test_changed_feature_settings_and_corrupt_vectors_are_rebuilt(self):
        config = self.config()
        with patch("src.data.dataset.read_table", side_effect=self.table), patch(
            "src.features.extract_features.generate_features", side_effect=synthetic_features,
        ) as encoder:
            data = ReactionTaskDataModule(config)
            data.setup()
            # All three cached partitions contain shared chemistry. Corrupting
            # only train must be repaired from the other stage files as well.
            path = Path(config["paths"]["embedding_caches"]["train"])
            payload = torch.load(path, weights_only=False)
            key = next(iter(payload["embeddings"]))
            payload["embeddings"][key] = torch.full_like(payload["embeddings"][key], float("nan"))
            torch.save(payload, path)
            encoder.reset_mock()
            prepare_features(config, frame=data.frame, assignment=data.split_assignment)
            self.assertTrue(torch.isfinite(torch.load(path, weights_only=False)["embeddings"][key]).all())
            config["features"]["drfp"]["n_bits"] = 32
            encoder.reset_mock()
            changed = ReactionTaskDataModule(config)
            changed.setup()
            self.assertEqual(encoder.call_count, 1)
            self.assertEqual(changed.tasks["train"][0]["rxnfp"].shape[1], 32)

    def test_saved_paths_migrate_and_uspto_sources_survive_cleanup(self):
        for dataset in DATASETS:
            config = self.config(dataset)
            config["paths"].update(feature_bank="old/bank.pt", split_csvs={"train": "old/train.csv"},
                                   embedding_caches={"train": "old/train.pt"})
            if dataset.startswith("uspto_"):
                old = PROJECT_DIR / "data" / dataset
                config["paths"]["raw_data"] = str(old / "train.csv")
                config["paths"]["predefined_split_files"] = {
                    stage: str(old / f"{stage}.csv") for stage in ["train", "val", "test"]
                }
            resolved = resolve_dataset_config(config)
            self.assertNotIn("feature_bank", resolved["paths"])
            self.assertEqual(len(resolved["paths"]["split_csvs"]), 3)
            self.assertEqual(len(resolved["paths"]["embedding_caches"]), 3)
            if dataset.startswith("uspto_"):
                for source in resolved["paths"]["predefined_split_files"].values():
                    self.assertFalse(Path(source).is_relative_to(PROJECT_DIR / "data"))
                    self.assertTrue(Path(source).is_file())

    def test_multiple_random_splits_are_numbered_reused_and_keep_saved_membership(self):
        config = self.config()
        config["data"]["random_split_num"] = 3
        with patch("src.data.dataset.read_table", side_effect=self.table), patch(
            "src.features.extract_features.generate_features", side_effect=synthetic_features,
        ) as encoder:
            datasets = []
            for current in preparation_split_configs(config):
                data = ReactionTaskDataModule(current)
                data.setup()
                datasets.append(data)
            self.assertEqual([data.config["seed"] for data in datasets], [42, 43, 44])
            self.assertEqual([data.config["data"]["split_id"] for data in datasets],
                             ["Random1", "Random2", "Random3"])
            self.assertEqual(encoder.call_count, 1)
            self.assertNotEqual(datasets[0].split_assignment.row_indices, datasets[1].split_assignment.row_indices)
            original = datasets[0]
            manifest = Path(original.config["paths"]["split_dir"]) / "split.json"
            modified = manifest.stat().st_mtime_ns
            with patch("src.data.dataset.np.random.default_rng", side_effect=AssertionError("must reuse saved split")):
                assignment = create_data_split(original.frame, original.config)
            self.assertEqual(assignment.row_indices, original.split_assignment.row_indices)
            self.assertEqual(manifest.stat().st_mtime_ns, modified)
            for data in datasets:
                directory = Path(data.config["paths"]["split_dir"])
                self.assertEqual(set(path.name for path in directory.glob("*.csv")),
                                 {"train.csv", "val.csv", "test.csv"})
                self.assertEqual(set(path.name for path in (directory / "drfp").glob("*.pt")),
                                 {"train.pt", "val.pt", "test.pt"})
                save_prepared_metadata(data.config, data.frame, data.resolved_columns, data.continuous_columns)
            selected = deepcopy(original.config)
            selected["data"]["data_dir"] = datasets[1].config["paths"]["split_dir"]
            selected = resolve_dataset_config(select_data_directory(selected))
            self.assertEqual(selected["data"]["split_seed"], 43)
            self.assertEqual(selected["data"]["split_id"], "Random2")
            self.assertEqual(create_data_split(original.frame, selected).row_indices,
                             datasets[1].split_assignment.row_indices)
            encoder.reset_mock()
            reused = ReactionTaskDataModule(selected)
            reused.setup()
            encoder.assert_not_called()

    def test_ood_values_define_identity_independently_of_seed(self):
        with patch("src.data.dataset.read_table", side_effect=self.table), patch(
            "src.features.extract_features.generate_features", side_effect=synthetic_features,
        ):
            directories = []
            for seed, selected in [(42, "Brc1ccccc1"), (43, "Brc1ccccc1"), (43, "Clc1ccccc1")]:
                config = self.config(seed=seed)
                config["data"].update(split_method="ood", ood_type="reactants",
                    ood_tag="Halide_Br" if selected.startswith("Br") else "Halide_Cl", ood_values={"test": [selected]})
                data = ReactionTaskDataModule(config)
                data.setup()
                directories.append(data.config["paths"]["split_dir"])
                self.assertEqual(data.split_assignment.row_indices["val"], data.split_assignment.row_indices["test"])
                self.assertFalse(set(data.split_assignment.task_ids["train"]) & set(data.split_assignment.task_ids["test"]))
                self.assertEqual(set(Path(directories[-1]).glob("val.*")), set())
            self.assertEqual(directories[0], directories[1])
            self.assertNotEqual(directories[0], directories[2])

    def test_random_split_count_requires_a_positive_integer(self):
        for value in [0, -1, True, 1.5, "2"]:
            with self.subTest(value=value):
                config = self.config()
                config["data"]["random_split_num"] = value
                with self.assertRaisesRegex(ValueError, "random_split_num"):
                    resolve_dataset_config(config)
