"""Shared dataset preparation and existing checkpoint compatibility after relocation."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from benchmark.util import (
    MODEL_MODULES, dataset_directory, load_index_data, prepare_buchwald_hartwig_splits,
    read_index_splits, read_json, resolve_runs, sha256,
)
from src.util.artifacts import ROOT


class BenchmarkLayoutTests(unittest.TestCase):
    def setUp(self):
        self.data = dataset_directory()
        if not (self.data / "Dreher_and_Doyle_input_data.xlsx").is_file():
            self.skipTest("Prepare a benchmark model to download the shared BH source")

    def test_all_models_use_one_shared_source_and_the_same_thirty_runs(self):
        paths = sorted(self.data.glob("split_*_random_5.json"))
        self.assertEqual(len(paths), 6)
        self.assertEqual(len(list((ROOT / "benchmark/data").rglob("Dreher_and_Doyle_input_data.xlsx"))), 1)
        for path in paths:
            specs = read_index_splits(path)
            self.assertEqual(len(specs), 5)
            source = specs[0]["definition"]["source"]
            self.assertEqual(sha256(path.parent / source["path"]), source["sha256"])
            self.assertEqual(sha256(path.parent / source["reaction_reference"]), source["reaction_reference_sha256"])
        for model in MODEL_MODULES:
            self.assertFalse((ROOT / "benchmark/models" / model / "data").exists())
            runs = resolve_runs(split_json=paths, model=model, checkpoint="weights/{run}")
            self.assertEqual(len(runs), 30)
            self.assertEqual({Path(run["split_json"]) for run in runs}, set(paths))
        _, stages = load_index_data(self.data / "split_70_30_random_5.json", run_name="70_30_Random1")
        self.assertEqual((len(stages["train"].labels), len(stages["test"].labels)), (2768, 1187))
        self.assertEqual(len(set(stages["train"].frame.row_id) & set(stages["test"].frame.row_id)), 0)

    def test_repreparing_in_another_directory_keeps_indices_and_identities(self):
        with tempfile.TemporaryDirectory(prefix="ndp-shared-benchmark-") as temporary:
            other_root = Path(temporary)
            other = other_root / "benchmark/data" / self.data.name
            other.mkdir(parents=True)
            for name in ("Dreher_and_Doyle_input_data.xlsx", "bh_smiles_reference.json"):
                shutil.copyfile(self.data / name, other / name)
            with patch("benchmark.util.ROOT", other_root):
                paths = prepare_buchwald_hartwig_splits()
                again = prepare_buchwald_hartwig_splits()
                self.assertEqual(paths, again)
                self.assertEqual(dataset_directory("Suzuki-Miyaura_Perera").parent, other.parent)
                for invalid in ("../Perera", "Suzuki/Perera", "Suzuki", "_Perera"):
                    with self.assertRaises(ValueError):
                        dataset_directory(invalid)
            for path in paths:
                self.assertEqual(read_json(path), read_json(self.data / path.name))

    def test_existing_initialization_paths_and_migrated_checkpoint_splits(self):
        specs = {spec["identity"]: spec for path in self.data.glob("split_*_random_5.json")
                 for spec in read_index_splits(path)}
        checked = 0
        for metadata_path in (ROOT / "benchmark/models").glob("*/checkpoints/**/benchmark.json"):
            metadata = read_json(metadata_path)
            spec = specs.get(metadata.get("split_identity"))
            if spec is not None:
                self.assertEqual(metadata_path.parent.name, spec["name"])
                if "n_train" in metadata.get("training", {}):
                    self.assertEqual(metadata["training"]["n_train"], len(spec["row_indices"]["train"]))
                checked += 1
        migration = self.data / "layout_migration.json"
        if migration.exists():
            record = read_json(migration)
            self.assertGreaterEqual(checked, record["updated_checkpoint_metadata"])
            self.assertEqual({x["identity"] for x in record["splits"]}, set(specs))
        for name, settings, field in (
            ("ua_gnn", "config.json", "graph_cache"),
            ("reamvp", "pretrained/rnn_geo/config.json", "graph_cache"),
            ("t5chem", "pretrained/simple/adapter_config.json", "input_reference"),
        ):
            path = ROOT / "benchmark/models" / name / settings
            if path.is_file():
                config = read_json(path)
                asset = path.parent / config[field]
                self.assertTrue(asset.resolve().is_relative_to(self.data))
                self.assertEqual(sha256(asset), config[field + "_sha256"])


if __name__ == "__main__":
    unittest.main()
