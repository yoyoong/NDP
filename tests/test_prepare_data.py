"""Check preparation/consumption boundaries, numbered splits and checkpoint use."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.data.dataset import PROJECT_DIR, resolve_dataset_config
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
        self.assertTrue([len(data.tasks[stage]) for stage in ("train", "val", "test")] == [2, 1, 1])
        config = self.consumer(directory, minimum=4)
        with self.assertRaisesRegex(ValueError, "min_task_size=4"):
            prepare(resolve_dataset_config(config))

    def test_role_transfer_uses_training_projection_and_manifest_order(self):
        from src.workflow import build_model, evaluate_yields, load_run
        from src.data.splits import split_identity

        self.config["data"].update(dataset="buchwald_hartwig_neves", split_method="ood",
                                   ood_type="reactants", ood_values={"test": ["Brc1ccccc1"]})
        summaries, _ = self.prepare_sources()
        cfg = load_config(PROJECT_DIR / "configs/yield_predict_ood.yaml")
        cfg["data"]["data_dir"] = summaries[0]["data_dir"]
        cfg["evaluation"].update(num_samples=2, sampling_steps=2)
        cfg["training"].update(steps=2, batch_size=4)
        cfg["evaluation"]["checkpoint"] = str(self.root / "role.ckpt")
        path = self.root / "role.yaml"
        save_config(cfg, path)
        cfg = configuration(path, for_training=True)
        data = prepare(cfg)
        self.assertEqual(len(data.tasks["train"]), 1)
        self.assertFalse(data.tasks["val"])
        self.assertEqual(data.summary()["validation_test_overlap_rows"], 0)
        self.assertEqual(data.tasks["test"][0]["row_id"].tolist(), data.split_assignment.row_indices["test"])
        self.assertNotIn("profile", data.tasks["train"][0])
        model = build_model(cfg, data).fit_yield_steps(data.tasks["train"][0])
        model.save_checkpoint(cfg["evaluation"]["checkpoint"], split_identity=split_identity(cfg))
        with patch("src.models.role_transfer.fit_profiles", side_effect=AssertionError("refitting")):
            config, loaded_data, loaded = load_run(path, prediction_only=True)
        actual = evaluate_yields(loaded, loaded_data.tasks["test"], config)
        expected = evaluate_yields(model, data.tasks["test"], cfg)
        self.assertTrue(actual.equals(expected))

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
                self.assertEqual(rows["val"], rows["test"])
                self.assertFalse(set(rows["train"]) & set(rows["test"]))
                self.assertEqual(data.summary()["validation_source"], "test")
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
        swapped = prepare(resolve_dataset_config(self.consumer(summaries[0]["data_dir"])))
        self.assertEqual(swapped.split_assignment.row_indices["train"], original["test"])
        self.assertEqual(swapped.split_assignment.row_indices["test"], original["train"])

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
                if item["ood_type"]:
                    self.assertEqual(rows["val"], rows["test"])
                else:
                    self.assertFalse(set(rows["train"]) & set(rows["val"]))
                    self.assertFalse(set(rows["test"]) & set(rows["val"]))
                    self.assertEqual(sum(map(len, rows.values())), 9)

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
