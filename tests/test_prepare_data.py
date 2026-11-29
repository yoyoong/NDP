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
        self.config["data"]["random_split_num"] = 2
        self.config["paths"] = {"data_root": str(self.root)}
        self.table = fixtures.DataArtifactTests.table

    def prepare_sources(self):
        with patch("src.data.dataset.read_table", side_effect=lambda *a, **k: self.table(self, *a, **k)), patch(
            "src.features.extract_features.generate_features", side_effect=fixtures.synthetic_features,
        ) as encoder:
            summaries = prepare_datasets(self.config)
        return summaries, encoder.call_count

    def consumer(self, directory, representation="drfp", minimum=1):
        config = load_config(PROJECT_DIR / "configs" / "ndp_yield_random.yaml")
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

    def test_task_preparation_and_runtime_minimum_are_separate(self):
        self.config["data"].update(dataset="buchwald_hartwig_neves", split_method="substrate",
                                    split_ratios=[.34, .33, .33])
        summaries, _ = self.prepare_sources()
        self.assertEqual(len(summaries), 1)
        directory = Path(summaries[0]["data_dir"])
        data = prepare(resolve_dataset_config(self.consumer(directory, minimum=3)))
        self.assertEqual(data.config["data"]["split_id"], "Substrate1")
        self.assertTrue(all(len(tasks) == 1 for tasks in data.tasks.values()))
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


if __name__ == "__main__":
    unittest.main()
