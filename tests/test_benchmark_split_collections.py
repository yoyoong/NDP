"""Verify grouped index JSONs and expansion without loading model dependencies."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmark.util import (
    definition_identity, read_index_split, read_index_splits, read_json,
    resolve_runs, write_index_splits, write_json,
)


class SplitCollectionTests(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[1] / "outputs/validation"
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=parent, prefix="split-collections-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def splits(self, percent=70):
        specs = []
        ratio = f"{percent:02d}_{100 - percent:02d}"
        for repeat in range(1, 6):
            seed = 41 + repeat
            order = list(range(20))
            random.Random(seed).shuffle(order)
            boundary = 20 * percent // 100
            indices = {"train": order[:boundary], "val": [], "test": order[boundary:]}
            definition = {"dataset": "toy", "split_method": "random", "seed": seed,
                          "split_ratios": [percent / 100, 0., (100 - percent) / 100],
                          "source": {"path": "source.csv", "format": "csv", "sha256": "example"},
                          "row_indices_sha256": definition_identity(indices)}
            specs.append({"version": 1, "name": f"{ratio}_Random{repeat}", "repeat": repeat,
                          "identity": definition_identity(definition), "definition": definition,
                          "n_rows": 20, "ratio": ratio, "row_indices": indices})
        return specs

    def test_one_json_preserves_five_splits_and_expands_weight_templates(self):
        path = self.root / "split_70_30_random_5.json"
        specs = self.splits()
        write_index_splits(path, specs)
        self.assertEqual(read_index_splits(path), specs)
        saved = read_json(path)
        self.assertEqual((saved["version"], saved["n_repeats"]), (2, 5))
        self.assertNotIn("source", saved["splits"][0])
        self.assertIn("source", saved["definition"])
        runs = resolve_runs(split_json=[path], model="yieldbert", checkpoint=self.root / "{run}")
        self.assertEqual(len(runs), 5)
        self.assertEqual([run["name"] for run in runs], [spec["name"] for spec in specs])
        self.assertTrue(all(run["split_json"] == str(path) for run in runs))
        self.assertEqual(runs[4]["checkpoint"], str(self.root / "70_30_Random5"))
        self.assertEqual(read_index_split(path, run_name="70_30_Random5"), specs[4])
        with self.assertRaisesRegex(ValueError, "Multiple random splits"):
            read_index_split(path)

    def test_two_ratio_files_expand_and_selected_runs_are_filtered(self):
        paths = []
        for percent in (70, 50):
            path = self.root / f"split_{percent}_{100 - percent}_random_5.json"
            write_index_splits(path, self.splits(percent))
            paths.append(path)
        runs = resolve_runs(split_json=paths, model="yieldbert", checkpoint=self.root)
        self.assertEqual(len(runs), 10)
        selected = resolve_runs(split_json=paths, model="yieldbert", checkpoint=self.root,
                                selected=["50_50_Random3", "70_30_Random1"])
        self.assertEqual([run["name"] for run in selected], ["70_30_Random1", "50_50_Random3"])
        with self.assertRaisesRegex(ValueError, "unique directory names"):
            resolve_runs(split_json=[paths[0], paths[0]], model="yieldbert", checkpoint=self.root)

    def test_task_cli_evaluates_every_repetition_from_one_json(self):
        from benchmark.yield_prediction_benchmark import main

        path = self.root / "split_70_30_random_5.json"
        write_index_splits(path, self.splits())
        output = self.root / "results"
        torch = Mock()
        torch.cuda.is_available.return_value = False
        frame = Mock()
        frame.to_string.return_value = "summary"
        pandas = SimpleNamespace(DataFrame=Mock(return_value=frame))
        def score(run, args, device):
            self.assertEqual(device, "cpu")
            return {"model": run["model"], "run": run["name"], "ratio": run["ratio"],
                    "split": args.split, "r2": .9, "mae": 3., "rmse": 4.}
        with patch.dict(sys.modules, {"torch": torch, "pandas": pandas}), \
             patch("benchmark.yield_prediction_benchmark.evaluate_run", side_effect=score) as evaluator, \
             patch("benchmark.yield_prediction_benchmark.summarize_metrics", return_value=[{"n_runs": 5}]), \
             patch("importlib.metadata.version", return_value="test"), redirect_stdout(StringIO()):
            main(["--model", "yieldbert", "--mode", "evaluate", "--checkpoint", str(self.root / "{run}"),
                  "--split-json", str(path), "--cpu", "--output-dir", str(output)])
        self.assertEqual(evaluator.call_count, 5)
        self.assertEqual([call.args[0]["name"] for call in evaluator.call_args_list],
                         [spec["name"] for spec in self.splits()])
        metrics = read_json(output / "metrics.json")
        self.assertEqual(len(metrics["runs"]), 5)
        self.assertEqual(metrics["summary"][0]["n_runs"], 5)

    def test_bad_counts_duplicate_repetitions_and_changed_indices_are_rejected(self):
        path = self.root / "split_70_30_random_5.json"
        write_index_splits(path, self.splits())
        original = read_json(path)
        changes = [lambda spec: spec.update(n_repeats=4),
                   lambda spec: spec["splits"][1].update(repeat=1),
                   lambda spec: spec["splits"][1].update(seed=42),
                   lambda spec: spec["splits"][0]["row_indices"]["train"].reverse()]
        for change in changes:
            altered = deepcopy(original)
            change(altered)
            write_json(path, altered)
            with self.assertRaises(ValueError):
                read_index_splits(path)

    def test_mixed_sources_cannot_be_written_as_one_ratio(self):
        specs = self.splits()
        specs[1]["definition"]["source"]["path"] = "other.csv"
        specs[1]["identity"] = definition_identity(specs[1]["definition"])
        with self.assertRaisesRegex(ValueError, "same source"):
            write_index_splits(self.root / "invalid.json", specs)

    def test_legacy_single_split_still_loads_with_its_original_identity(self):
        spec = self.splits()[0]
        path = self.root / "single.json"
        write_json(path, spec)
        self.assertEqual(read_index_splits(path), [spec])
        self.assertEqual(read_index_split(path, run_name=spec["name"])["identity"], spec["identity"])


if __name__ == "__main__":
    unittest.main()
