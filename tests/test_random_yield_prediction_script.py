"""Check independent split orchestration and aggregation without model imports."""
from contextlib import redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

import src.scripts.run_yield_prediction as batch


class RandomYieldPredictionScriptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ndp-random-script-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for target in ("src.scripts.run_yield_prediction.ROOT", "src.util.artifacts.ROOT"):
            patcher = patch(target, self.root)
            patcher.start()
            self.addCleanup(patcher.stop)
        (self.root / "configs").mkdir()
        self.config = {"seed": 999, "data": {"data_dir": str(self.root / "data/toy/Random_split_70_30/Random8"),
                                               "representation": "drfp"},
                       "diffusion": {"mode": "yield"}, "training": {"max_epochs": 2, "seed": 999},
                       "evaluation": {"repeats": 1, "num_samples": 4, "sampling_steps": 2}}
        (self.root / "configs/ndp_yield_random.yaml").write_text(yaml.safe_dump(self.config))
        (self.root / "configs/data.yaml").write_text(yaml.safe_dump(
            {"seed": 42, "data": {"random_split_ratios": [[.7, 0, .3], [.5, 0, .5]]}}))
        self.directories = []
        for ratio in ([.7, 0, .3], [.5, 0, .5]):
            group = batch.split_ratio_name({"data": {"split_method": "random", "split_ratios": ratio}})
            for repeat in range(1, 6):
                directory = self.root / "data/toy" / group / f"Random{repeat + 7}"
                (directory / "drfp").mkdir(parents=True)
                definition = {"dataset": "toy", "split_method": "random", "seed": 41 + repeat,
                              "split_ratios": ratio}
                manifest = {"version": 1, "definition": definition, "frame_fingerprint": "same-source",
                            "identity": hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest(),
                            "prepared": {"version": 1}}
                (directory / "split.json").write_text(json.dumps(manifest))
                for stage in ("train", "val", "test"):
                    (directory / f"{stage}.csv").touch()
                    (directory / "drfp" / f"{stage}.pt").touch()
                self.directories.append(directory)

    def run_cli(self, *options):
        with redirect_stdout(StringIO()):
            return batch.main(["--cpu", *options])

    def fake_subprocess(self, command, *, cwd, check):
        self.assertEqual(cwd, self.root)
        self.assertTrue(check)
        self.assertIn("--cpu", command)
        config = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
        seed = config["seed"]
        self.assertEqual(config["training"]["seed"], seed)
        self.assertEqual(config["training"]["validation_seed"], seed)
        if "-m" not in command:
            weights = Path(command[command.index("--checkpoint-dir") + 1])
            self.assertNotIn("--resume", command)
            self.assertFalse((weights / "best-ndp.ckpt").exists())
            self.assertFalse((weights / "last-ndp.ckpt").exists())
            self.assertFalse((weights / "config-ndp.yaml").exists())
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "config-ndp.yaml").write_text(yaml.safe_dump(config))
            (weights / "best-ndp.ckpt").touch()
            (weights / "last-ndp.ckpt").touch()
        else:
            self.assertEqual(command[command.index("-m") + 1], "src.general_yield_prediction")
            self.assertEqual(command[command.index("--split") + 1], "test")
            self.assertEqual(Path(command[command.index("--config") + 1]).name, "config-ndp.yaml")
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir(parents=True, exist_ok=True)
            value = (seed - 41) / 10
            with (output / "metrics.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["target_points", "r2", "mae", "rmse"])
                writer.writeheader()
                writer.writerow({"target_points": seed, "r2": value, "mae": value / 10, "rmse": value / 5})
            (output / "evaluation_metadata.json").write_text(json.dumps({
                "task": "general_yield_prediction", "split": "test", "config": config,
                "yield_units": "fraction", "checkpoint": command[command.index("--checkpoint") + 1]}))
        return subprocess.CompletedProcess(command, 0)

    def test_two_ratios_each_train_five_models_and_report_correct_population_statistics(self):
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess) as run:
            output = self.run_cli()
        self.assertEqual(run.call_count, 20)
        with (output / "metrics.csv").open() as handle:
            metrics = list(csv.DictReader(handle))
        self.assertEqual(len(metrics), 10)
        self.assertEqual([int(row["seed"]) for row in metrics], list(range(42, 47)) * 2)
        self.assertEqual([row["split_id"] for row in metrics[:5]], [f"Random{i}" for i in range(8, 13)])
        with (output / "summary.csv").open() as handle:
            summaries = list(csv.DictReader(handle))
        self.assertEqual([row["ratio"] for row in summaries], ["70_30", "50_50"])
        for row in summaries:
            self.assertEqual((row["n_runs"], row["complete"], row["std_ddof"], row["yield_units"]),
                             ("5", "True", "0", "fraction"))
            for metric, scale in (("r2", 1), ("mae", .1), ("rmse", .2)):
                values = [i / 10 * scale for i in range(1, 6)]
                self.assertAlmostEqual(float(row[f"{metric}_mean"]), statistics.mean(values))
                self.assertAlmostEqual(float(row[f"{metric}_std"]), statistics.pstdev(values))
        with patch.object(batch.subprocess, "run") as run:
            self.run_cli("--aggregate-only")
            run.assert_not_called()
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess) as run:
            self.run_cli()
        self.assertEqual(run.call_count, 20)

    def test_changed_config_replaces_old_results_without_reading_old_plan_or_state(self):
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess):
            output = self.run_cli()
        (output / "experiment.json").write_text("invalid old JSON")
        for state in output.glob("*/repeat_*/state.json"):
            state.write_text("invalid old state")
        marker = next(output.glob("*/repeat_1_*/evaluation")) / "stale_plot.png"
        marker.touch()
        (output / "notes.txt").write_text("keep unrelated files")

        def replace(command, **kwargs):
            if "-m" not in command:
                self.assertFalse((output / "metrics.csv").exists())
                self.assertFalse((output / "summary.csv").exists())
            return self.fake_subprocess(command, **kwargs)

        with patch.object(batch.subprocess, "run", side_effect=replace) as run:
            self.run_cli("--ratios", "70:30", "--runs", "1", "--num-samples", "8")
        self.assertEqual(run.call_count, 2)
        plan = json.loads((output / "experiment.json").read_text())
        self.assertEqual(plan["config"]["evaluation"]["num_samples"], 8)
        self.assertEqual(len(plan["jobs"]), 1)
        self.assertEqual(len(list(output.glob("*/repeat_*_seed_*"))), 1)
        self.assertFalse(marker.exists())
        self.assertEqual((output / "notes.txt").read_text(), "keep unrelated files")
        with (output / "metrics.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 1)

    def test_dry_run_validates_all_splits_without_writes_or_subprocesses(self):
        with patch.object(batch.subprocess, "run") as run:
            output = self.run_cli("--dry-run", "--ratios", "70:30")
        run.assert_not_called()
        self.assertFalse(output.exists())
        self.assertEqual(batch.parse_ratio("5:95"), [.05, 0, .95])
        self.assertEqual(batch.parse_ratio("70:10:20"), [.7, .1, .2])
        output.mkdir(parents=True)
        sentinel = output / "experiment.json"
        sentinel.write_text("existing results")
        with patch.object(batch.subprocess, "run") as run:
            self.run_cli("--dry-run", "--ratios", "70:30")
        run.assert_not_called()
        self.assertEqual(sentinel.read_text(), "existing results")

    def test_incomplete_preparation_is_rejected_before_any_training(self):
        (self.directories[-1] / "drfp/test.pt").unlink()
        with patch.object(batch.subprocess, "run") as run, self.assertRaisesRegex(FileNotFoundError, "prepare_data"):
            self.run_cli()
        run.assert_not_called()
        self.assertFalse((self.root / "outputs").exists())

    def test_new_random_policy_is_preferred_when_a_legacy_split_has_the_same_seed(self):
        import shutil
        original = self.directories[0]
        selected = original.parent / "Random99"
        shutil.copytree(original, selected)
        path = selected / "split.json"
        manifest = json.loads(path.read_text())
        definition = manifest["definition"]
        definition["random_split_ratios"] = definition.pop("split_ratios")
        manifest["identity"] = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
        path.write_text(json.dumps(manifest))
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess):
            output = self.run_cli("--ratios", "70:30", "--runs", "1")
        plan = json.loads((output / "experiment.json").read_text())
        self.assertEqual(plan["jobs"][0]["data_dir"], str(selected))

    def test_resume_flag_restarts_interrupted_evaluation_with_fresh_training(self):
        calls = []
        def fail_evaluation(command, **kwargs):
            calls.append(command)
            if "-m" in command:
                raise subprocess.CalledProcessError(1, command)
            return self.fake_subprocess(command, **kwargs)
        with patch.object(batch.subprocess, "run", side_effect=fail_evaluation), \
             self.assertRaises(subprocess.CalledProcessError):
            self.run_cli("--ratios", "70:30")
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
            self.run_cli("--ratios", "70:30", "--aggregate-only")
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess) as run:
            self.run_cli("--ratios", "70:30", "--resume")
        self.assertEqual(run.call_count, 10)
        self.assertNotIn("-m", run.call_args_list[0].args[0])

    def test_resume_flag_restarts_interrupted_training_without_old_checkpoint(self):
        def fail_training(command, **kwargs):
            self.fake_subprocess(command, **kwargs)
            raise subprocess.CalledProcessError(1, command)
        with patch.object(batch.subprocess, "run", side_effect=fail_training), \
             self.assertRaises(subprocess.CalledProcessError):
            self.run_cli("--ratios", "50:50")
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess) as run:
            self.run_cli("--ratios", "50:50", "--resume")
        command = run.call_args_list[0].args[0]
        self.assertEqual(run.call_count, 10)
        self.assertNotIn("--resume", command)
        self.assertEqual(Path(command[command.index("--config") + 1]).name, "input.yaml")

    def test_changed_evaluation_provenance_is_not_aggregated(self):
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess):
            output = self.run_cli("--ratios", "70:30")
        metadata = next(output.glob("*/repeat_1_*/evaluation/evaluation_metadata.json"))
        saved = json.loads(metadata.read_text())
        saved["config"]["seed"] = 999
        metadata.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "metadata does not match"):
            self.run_cli("--ratios", "70:30", "--aggregate-only")


if __name__ == "__main__":
    unittest.main()
