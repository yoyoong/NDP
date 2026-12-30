"""Check preparation/consumption boundaries, numbered splits and checkpoint use."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.data.dataset import PROJECT_DIR, resolve_dataset_config, yield_validation_holdout
from src.data.prepare_data import prepare_datasets
from src.features.extract_features import METHODS
from src.util.utils import load_config, save_config
from src.workflow import configuration, prepare
import test_data_artifacts as fixtures


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        parent = PROJECT_DIR / "outputs" / "validation"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent,
                                                     prefix="prepare-tests-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = load_config(PROJECT_DIR / "configs" / "data.yaml")
        self.config["data"].update(dataset=["suzuki_miyaura_perera", "buchwald_hartwig_ahneman",
            "buchwald_hartwig_neves", "buchwald_hartwig_rinehart", "deoxyfluorination_nielsen"],
            random_split_num=2, split_method="random", random_split_ratios=[.5, .25, .25], ood_tag="Halide_Br")
        self.config["paths"] = {"data_root": str(self.root)}
        self.table = fixtures.DataArtifactTests.table

    def prepare_sources(self):
        with patch("src.data.dataset.read_table", side_effect=lambda *a, **k: self.table(self, *a, **k)), patch(
            "src.features.extract_features.generate_features", side_effect=fixtures.synthetic_features,
        ) as encoder:
            summaries = prepare_datasets(self.config)
        return summaries, encoder.call_count

    def consumer(self, directory, representation="drfp", minimum=1):
        config = load_config(PROJECT_DIR / "configs" / "yield_predict.yaml")
        config["seed"] = 2026  # Model RNG must not change prepared membership.
        config["data"].update(data_dir=str(directory), representation=representation, min_task_size=minimum)
        return config

    def test_five_datasets_two_splits_three_features_and_read_only_training(self):
        summaries, calls = self.prepare_sources()
        self.assertEqual(len(summaries), 10)
        self.assertEqual(calls, 15)  # Each representation encodes each dataset once across two seeds.
        files = list(self.root.rglob("*.csv")) + list(self.root.rglob("*.pt")) + list(self.root.rglob("split.json"))
        before = {path: path.stat().st_mtime_ns for path in files}
        with patch("src.data.dataset.read_table", side_effect=AssertionError("must not read source data")), patch(
            "src.features.extract_features.generate_features", side_effect=AssertionError("must not encode"),
        ), patch("src.data.dataset.create_data_split", side_effect=AssertionError("must not split")):
            for summary in summaries:
                for method in METHODS:
                    config = self.consumer(summary["data_dir"], method)
                    data = prepare(resolve_dataset_config(config))
                    self.assertEqual(data.config["data"]["dataset"], summary["dataset"])
                    self.assertEqual(data.config["data"]["split_seed"], summary["seed"])
                    self.assertEqual(data.config["seed"], 2026)
                    self.assertEqual(data.split_row_counts, summary["rows"])
                    self.assertTrue(torch.isfinite(data.tasks["train"][0]["rxnfp"]).all())
        self.assertEqual(before, {path: path.stat().st_mtime_ns for path in files})
        _, repeated_calls = self.prepare_sources()
        self.assertEqual(repeated_calls, 0)
        self.assertEqual(before, {path: path.stat().st_mtime_ns for path in files})

    def test_missing_or_changed_artifacts_fail_without_regeneration(self):
        self.config["data"]["dataset"] = "buchwald_hartwig_neves"
        self.config["data"]["random_split_num"] = 1
        summaries, _ = self.prepare_sources()
        directory = Path(summaries[0]["data_dir"])
        config = resolve_dataset_config(self.consumer(directory))
        tensor = directory / "drfp" / "test.pt"
        contents = tensor.read_bytes()
        tensor.unlink()
        with patch("src.features.extract_features.generate_features", side_effect=AssertionError("must not encode")):
            with self.assertRaisesRegex(FileNotFoundError, "prepare_data"):
                prepare(config)
        self.assertFalse(tensor.exists())
        tensor.write_bytes(contents)
        csv = directory / "test.csv"
        csv.write_text(csv.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "CSV changed"):
            prepare(config)

    def test_ood_preparation_and_runtime_minimum_are_separate(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", split_method="ood",
                                    ood_type="reactants", ood_values={"test": ["Brc1ccccc1"]})
        summaries, _ = self.prepare_sources()
        self.assertEqual(len(summaries), 1)
        directory = Path(summaries[0]["data_dir"])
        data = prepare(resolve_dataset_config(self.consumer(directory, minimum=3)))
        self.assertEqual(data.config["data"]["split_id"], "Halide_Br")
        self.assertEqual(data.split_row_counts, {"train": 3, "val": 3, "test": 3})
        self.assertEqual(data.summary()["split_task_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(data.summary()["validation_task_ids"], data.split["val"])
        self.assertEqual(data.summary()["validation_task_labels"], [data.tasks["val"][0]["task_label"]])
        config = self.consumer(directory, minimum=4)
        with self.assertRaisesRegex(ValueError, "min_task_size=4"):
            prepare(resolve_dataset_config(config))

    def test_directory_restores_schema_and_rejects_feature_subdirectory(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", random_split_num=1)
        summaries, _ = self.prepare_sources()
        directory = Path(summaries[0]["data_dir"])
        config = self.consumer(directory)
        path = self.root / "train.yaml"
        save_config(config, path)
        resolved = configuration(path, for_training=True)
        self.assertEqual(resolved["data"]["dataset"], "buchwald_hartwig_neves")
        self.assertNotIn("embedding_dir", resolved["evaluation"])
        self.assertEqual(resolved["features"]["inputs"], self.config["features"]["inputs"])
        config["data"]["data_dir"] = str(directory / "drfp")
        with self.assertRaisesRegex(FileNotFoundError, "must stop at"):
            resolve_dataset_config(config)

    def test_ratio_groups_number_independently_and_share_vectors(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves",
            random_split_ratios=[[.7, 0, .3], [.5, 0, .5], [.05, 0, .95]])
        summaries, calls = self.prepare_sources()
        self.assertEqual(len(summaries), 6)
        self.assertEqual(calls, 3)
        groups = ["Random_split_70_30", "Random_split_50_50", "Random_split_5_95"]
        self.assertEqual([item["split_group"] for item in summaries], [g for g in groups for _ in range(2)])
        self.assertEqual([item["split_id"] for item in summaries], ["Random1", "Random2"] * 3)
        self.assertEqual([item["seed"] for item in summaries], [42, 43] * 3)
        checkpoints = set()
        for item in summaries:
            directory = Path(item["data_dir"])
            self.assertEqual(directory.parent.name, item["split_group"])
            config = resolve_dataset_config(self.consumer(directory))
            self.assertEqual(config["paths"]["data_root"], str(self.root))
            self.assertEqual(Path(config["paths"]["checkpoint_dir"]).parts[-2:],
                             (item["split_group"], item["split_id"]))
            checkpoints.add(config["paths"]["checkpoint_dir"])
            data = prepare(config)
            rows = data.split_assignment.row_indices
            self.assertEqual(rows["val"], [])
            self.assertFalse(set(rows["train"]) & set(rows["test"]))
        self.assertEqual(len(checkpoints), 6)
        files = [path for path in self.root.rglob("*") if path.suffix in {".pt", ".csv", ".json"}]
        before = {path: path.stat().st_mtime_ns for path in files}
        self.assertEqual(self.prepare_sources()[1], 0)
        self.assertEqual(before, {path: path.stat().st_mtime_ns for path in files})

    def test_invalid_ratio_groups_are_rejected(self):
        for ratios in [[.7, 0, .4], [0, 0, 1], [.7, -.1, .4], [True, 0, 0], [.7, .3]]:
            with self.subTest(ratios=ratios):
                self.config["data"]["random_split_ratios"] = ratios
                with self.assertRaisesRegex(ValueError, "random_split_ratios"):
                    self.prepare_sources()

    def test_random_holdout_preserves_test_and_removes_validation_from_training(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", random_split_num=1,
                                   random_split_ratios=[.7, 0, .3])
        outer, _ = self.prepare_sources()
        original = prepare(self.consumer(outer[0]["data_dir"])).split_assignment.row_indices
        self.config["data"]["random_validation_from_train"] = True
        new, _ = self.prepare_sources()
        self.assertNotEqual(outer[0]["data_dir"], new[0]["data_dir"])
        for method in METHODS:
            config = self.consumer(new[0]["data_dir"], method)
            config["data"]["train_only_categorical_vocab"] = False
            data = prepare(config)
            rows = data.split_assignment.row_indices
            self.assertEqual(rows["test"], original["test"])
            self.assertCountEqual(rows["train"] + rows["val"], original["train"])
            self.assertEqual(len(rows["val"]), 2)  # small sample R² minimum
            self.assertFalse(set(rows["train"]) & set(rows["val"]))
            self.assertTrue(data.config["data"]["train_only_categorical_vocab"])
            self.assertEqual(data.summary()["validation_source"], "independent_split")
            self.assertAlmostEqual(data.summary()["effective_split_ratios"][0], .63)
            self.assertAlmostEqual(data.summary()["effective_split_ratios"][1], .07)
        self.assertEqual(self.prepare_sources()[0], new)
        self.config["data"]["random_split_ratios"] = [.7, .15, .15]
        with self.assertRaisesRegex(ValueError, "zero middle ratio"):
            self.prepare_sources()

    def test_yield_validation_holds_out_complete_tasks_with_ceiling(self):
        for n, expected in [(2, 1), (10, 1), (11, 2), (17, 2), (20, 2), (21, 3)]:
            with self.subTest(tasks=n):
                labels = ["test"] + [f"task_{i}" for i in range(n) for _ in range(i + 2)]
                indices = dict(train=list(range(1, len(labels))), val=[0], test=[0])
                rows = yield_validation_holdout(indices, labels, 2026)
                self.assertEqual(rows, yield_validation_holdout(indices, labels, 2026))
                held = {labels[i] for i in rows["val"]}
                self.assertEqual(len(held), expected)
                self.assertTrue(held.isdisjoint(labels[i] for i in rows["train"]))
                self.assertCountEqual(rows["train"] + rows["val"], indices["train"])
                self.assertEqual(rows["test"], [0])
                self.assertEqual(indices["val"], [0])
                backwards = dict(indices, train=indices["train"][::-1])
                self.assertEqual(rows["val"][::-1], yield_validation_holdout(backwards, labels, 2026)["val"])
                if n == 17:
                    self.assertNotEqual(rows["val"], yield_validation_holdout(indices, labels, 42)["val"])

    def test_yield_validation_requires_enough_rows_without_splitting_tasks(self):
        indices = dict(train=[0, 1, 2], test=[3])
        with self.assertRaisesRegex(ValueError, "two training tasks"):
            yield_validation_holdout(indices, ["a", "a", "a", "test"], 2026)
        with self.assertRaisesRegex(ValueError, "two validation rows"):
            yield_validation_holdout(indices, ["a", "b", "c", "test"], 2026)
        rows = yield_validation_holdout(indices, ["a", "b", "a", "test"], 2026)
        self.assertEqual(rows["val"], [0, 2])

    def test_ood_all_datasets_use_the_same_condition_names_and_no_val_files(self):
        self.config["data"].update(split_method="ood", ood_type="base", ood_values={"test": ["O"]},
                                   random_split_ratios="ignored for ood")
        summaries, calls = self.prepare_sources()
        self.assertEqual((len(summaries), calls), (5, 15))
        for item in summaries:
            directory = Path(item["data_dir"])
            self.assertEqual(item["split_group"], "OOD_split_base")
            self.assertEqual({p.name for p in directory.glob("*.csv")}, {"train.csv", "test.csv"})
            for method in METHODS:
                self.assertEqual({p.name for p in (directory / method).glob("*.pt")}, {"train.pt", "test.pt"})
                data = prepare(resolve_dataset_config(self.consumer(directory, method)))
                rows = data.split_assignment.row_indices
                self.assertEqual(sorted(rows["train"] + rows["val"] + rows["test"]), list(range(len(data.frame))))
                self.assertEqual(data.summary()["validation_source"], "training_task_holdout_10_percent")
                self.assertEqual(data.summary()["validation_sampling_unit"], "task")
                self.assertEqual(data.summary()["validation_split_seed"], 2026)
                self.assertEqual(data.summary()["train_validation_overlap_tasks"], 0)
                held = set(data.frame.iloc[rows["val"]].base)
                self.assertEqual(len(held), 1)
                self.assertTrue(held.isdisjoint(data.frame.iloc[rows["train"]].base))
                if "base" in data.vocabs:
                    self.assertTrue(held.isdisjoint(data.vocabs["base"]))
                self.assertEqual(data.summary()["train_validation_overlap_rows"], 0)
                self.assertEqual(data.summary()["validation_test_overlap_rows"], 0)
                self.assertNotIn("O", set(data.frame.iloc[rows["val"]].base))
                self.assertEqual(set(data.frame.iloc[rows["test"]].base), {"O"})

    def test_ood_matches_equivalent_smiles_and_train_selection_is_complement(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", split_method="ood", ood_type="reactants",
                                   ood_values={"train": None, "test": ["BrC1=CC=CC=C1"]})
        summaries, _ = self.prepare_sources()
        data = prepare(resolve_dataset_config(self.consumer(summaries[0]["data_dir"])))
        original = data.split_assignment.row_indices
        self.assertEqual(set(data.frame.iloc[original["test"]].electrophile), {"Brc1ccccc1"})
        self.config["data"].update(ood_tag="Br_training", ood_values={"train": ["Brc1ccccc1"]})
        summaries, calls = self.prepare_sources()
        self.assertEqual(calls, 0)
        directory = Path(summaries[0]["data_dir"])
        reverse = json.loads((directory / "split.json").read_text())["row_indices"]
        self.assertCountEqual(reverse["train"], original["test"])
        self.assertCountEqual(reverse["test"], original["train"] + original["val"])
        # The reversed outer split contains only one training task.
        with self.assertRaisesRegex(ValueError, "two training tasks"):
            prepare(resolve_dataset_config(self.consumer(directory)))

    def test_ood_invalid_selections_and_missing_fields_fail(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", split_method="ood", ood_type="reactants")
        for values in [{}, {"train": [], "test": []}, {"train": ["CN"], "test": ["Brc1ccccc1"]},
                       {"test": ["not SMILES"]}, {"test": "Brc1ccccc1"}, {"test": ["Fc1ccccc1"]},
                       {"test": ["CN"]}]:
            self.config["data"]["ood_values"] = values
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.prepare_sources()
        self.config["data"].update(ood_type="ligand", ood_values={"test": ["P"]})
        # Neves does not annotate a separate ligand field.
        with self.assertRaises((KeyError, ValueError)):
            self.prepare_sources()

    def test_multiple_datasets_ratios_and_methods_keep_every_requested_split(self):
        names = ["buchwald_hartwig_neves", "buchwald_hartwig_rinehart"]
        self.config["data"].update(dataset=names, split_method=["random", "ood"],
            random_split_ratios=[[.5, .25, .25], [.7, 0, .3]], ood_type="base", ood_values={"test": ["O"]})
        summaries, calls = self.prepare_sources()
        self.assertEqual((len(summaries), calls), (10, 6))
        for name in names:
            selected = [item for item in summaries if item["dataset"] == name]
            self.assertEqual([item["split_group"] for item in selected],
                ["Random_split_50_25_25"] * 2 + ["Random_split_70_30"] * 2 + ["OOD_split_base"])
            for item in selected:
                data = prepare(resolve_dataset_config(self.consumer(item["data_dir"])))
                rows = data.split_assignment.row_indices
                self.assertFalse(set(rows["train"]) & set(rows["val"]))
                self.assertFalse(set(rows["test"]) & set(rows["val"]))
                self.assertEqual(len(set().union(*rows.values())), 9)

    def test_ood_tag_names_all_artifacts_and_rejects_conflicting_membership(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", split_method="ood", ood_type="reactants",
            ood_tag="Halide_Br", ood_values={"test": ["Brc1ccccc1"]})
        summaries, _ = self.prepare_sources()
        directory = Path(summaries[0]["data_dir"])
        self.assertEqual(directory.parts[-2:], ("OOD_split_reactants", "Halide_Br"))
        config = resolve_dataset_config(self.consumer(directory))
        for setting in ("split_dir", "checkpoint_dir", "output_dir", "experiment_dir"):
            self.assertEqual(Path(config["paths"][setting]).parts[-2:], ("OOD_split_reactants", "Halide_Br"))
        self.assertEqual(config["data"]["ood_tag"], "Halide_Br")
        before = {path: path.stat().st_mtime_ns for path in directory.rglob("*") if path.is_file()}
        self.assertEqual(self.prepare_sources()[1], 0)
        self.assertEqual(before, {path: path.stat().st_mtime_ns for path in before})
        self.config["data"]["ood_values"] = {"test": ["Clc1ccccc1"]}
        with self.assertRaisesRegex(ValueError, "ood_tag.*different split"):
            self.prepare_sources()
        self.config["data"]["ood_tag"] = "Halide_Cl"
        other, calls = self.prepare_sources()
        self.assertEqual(calls, 0)
        self.assertEqual(Path(other[0]["data_dir"]).name, "Halide_Cl")

    def test_ood_tag_must_be_a_safe_single_directory_name(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", split_method="ood", ood_type="reactants",
                                   ood_values={"test": ["Brc1ccccc1"]})
        for tag in (None, "", " ", ".", "..", "../escape", "/absolute", "a/b", "a\\b", True, 1, "a\n"):
            self.config["data"]["ood_tag"] = tag
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "ood_tag"):
                self.prepare_sources()


if __name__ == "__main__":
    unittest.main()
