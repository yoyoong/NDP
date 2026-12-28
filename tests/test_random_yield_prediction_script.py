"""Check independent split orchestration and aggregation without model imports."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import fcntl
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
        (self.root / "configs/yield_predict.yaml").write_text(yaml.safe_dump(self.config))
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

    def prepare_named_splits(self, *, grouped=False):
        dataset = "buchwald_hartwig_ahneman"
        self.config["data"]["data_dir"] = str(self.root / "data" / dataset / "Test1")
        (self.root / "configs/yield_predict.yaml").write_text(yaml.safe_dump(self.config))
        # Named runs must not depend on a random-ratio list in the data config.
        (self.root / "configs/data.yaml").write_text(yaml.safe_dump({"seed": 42}))
        directories = {}
        for index, name in enumerate(batch.NAMED_SPLITS):
            directory = self.root / "data" / dataset
            legacy = grouped and name in batch.REACTANT_SPLITS
            if legacy:
                directory /= "OOD_split_reactants"
            directory /= name
            (directory / "drfp").mkdir(parents=True)
            definition = {"dataset": dataset, "split_method": "ood", "seed": 0,
                          "ood_type": "reactants" if name in batch.REACTANT_SPLITS else "additive",
                          "ood_tag": name}
            if not legacy:
                definition["split_name"] = name
            manifest = {"version": 1, "definition": definition, "frame_fingerprint": f"sheet-{index}",
                        "identity": hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest(),
                        "prepared": {"version": 1}}
            (directory / "split.json").write_text(json.dumps(manifest))
            for stage in ("train", "test"):
                (directory / f"{stage}.csv").touch()
                (directory / "drfp" / f"{stage}.pt").touch()
            directories[name] = directory
        return directories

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

    def test_concurrent_runs_cannot_remove_or_aggregate_active_run_artifacts(self):
        output = self.root / "outputs/ndp_random_splits/toy/drfp"
        checkpoint = output / "Random_split_70_30/repeat_1_seed_42/checkpoints/best-ndp.ckpt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"active checkpoint")
        experiment = output / "experiment.json"
        experiment.write_text("active plan")
        with (output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for flags in ((), ("--resume",), ("--aggregate-only",)):
                with self.subTest(flags=flags), patch.object(batch.subprocess, "run") as run:
                    with self.assertRaisesRegex(RuntimeError, "already running.*--output-dir"):
                        self.run_cli("--ratios", "70:30", "--runs", "1", *flags)
                    run.assert_not_called()
                    self.assertEqual(checkpoint.read_bytes(), b"active checkpoint")
                    self.assertEqual(experiment.read_text(), "active plan")

    def test_output_lock_covers_both_subprocesses_and_is_released_after_completion(self):
        output = self.root / "outputs/ndp_random_splits/toy/drfp"

        def run_with_lock_check(command, **kwargs):
            with (output / ".run.lock").open("a") as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self.fake_subprocess(command, **kwargs)

        with patch.object(batch.subprocess, "run", side_effect=run_with_lock_check) as run:
            self.run_cli("--ratios", "70:30", "--runs", "1")
        self.assertEqual(run.call_count, 2)
        with (output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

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

    def test_all_named_splits_default_to_one_model_per_prepared_split(self):
        directories = self.prepare_named_splits()
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess) as run:
            output = self.run_cli("--splits", "all")
        self.assertEqual(run.call_count, 26)
        self.assertEqual(output, self.root / "outputs/ndp_named_splits/buchwald_hartwig_ahneman/drfp")
        plan = json.loads((output / "experiment.json").read_text())
        self.assertEqual(len(plan["jobs"]), 13)
        self.assertEqual(plan["runs_per_split"], 1)
        for name in batch.NAMED_SPLITS:
            jobs = [job for job in plan["jobs"] if job["split"] == name]
            self.assertEqual([job["seed"] for job in jobs], [42])
            self.assertEqual({job["data_dir"] for job in jobs}, {str(directories[name])})
            self.assertEqual(len({job["split_identity"] for job in jobs}), 1)
        with (output / "metrics.csv").open() as handle:
            metrics = list(csv.DictReader(handle))
        self.assertEqual(len(metrics), 13)
        self.assertNotIn("ratio", metrics[0])
        with (output / "summary.csv").open() as handle:
            summaries = list(csv.DictReader(handle))
        self.assertEqual([row["split"] for row in summaries], list(batch.NAMED_SPLITS))
        for row in summaries:
            self.assertEqual((row["n_runs"], row["expected_runs"], row["complete"]), ("1", "1", "True"))
            self.assertAlmostEqual(float(row["r2_mean"]), .1)
            self.assertEqual(float(row["r2_std"]), 0.)
        with patch.object(batch.subprocess, "run") as run:
            self.run_cli("--splits", "all", "--aggregate-only")
        run.assert_not_called()

    def test_named_exclusions_keep_plate2_new_and_seed(self):
        self.prepare_named_splits()
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess):
            output = self.run_cli("--splits", "all", "--exclude-splits", "Halide Cl",
                                  "Nonpyridyl", "Plate2", "--start-seed", "2026")
        jobs = json.loads((output / "experiment.json").read_text())["jobs"]
        self.assertEqual([job["split"] for job in jobs], [
            "Halide_Br", "Halide_I", "Pyridyl", "Test1", "Test2", "Test3", "Test4",
            "Plate1", "Plate3", "Plate2_new",
        ])
        self.assertEqual({job["seed"] for job in jobs}, {2026})

    def test_named_aliases_deduplicate_and_dry_run_preserves_outputs(self):
        self.prepare_named_splits()
        with patch.object(batch.subprocess, "run") as run:
            output = self.run_cli("--split-name", "Halide Br", "halide_cl", "Halide_Br", "--dry-run")
        run.assert_not_called()
        self.assertFalse(output.exists())
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess) as run:
            self.run_cli("--splits", "Halide Br", "halide_cl", "Halide_Br", "--runs", "1")
        self.assertEqual(run.call_count, 4)
        plan = json.loads((output / "experiment.json").read_text())
        self.assertEqual([job["split"] for job in plan["jobs"]], ["Halide_Br", "Halide_Cl"])
        before = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
        self.run_cli("--splits", "all", "--dry-run")
        self.assertEqual(before, {path: path.read_bytes() for path in output.rglob("*") if path.is_file()})

    def test_named_splits_support_legacy_ood_layout_and_prefer_official_flat_layout(self):
        import shutil
        directories = self.prepare_named_splits(grouped=True)
        official = self.root / "data/buchwald_hartwig_ahneman/Halide_Br"
        shutil.copytree(directories["Halide_Br"], official)
        path = official / "split.json"
        manifest = json.loads(path.read_text())
        manifest["definition"]["split_name"] = "Halide_Br"
        manifest["identity"] = hashlib.sha256(json.dumps(manifest["definition"], sort_keys=True).encode()).hexdigest()
        path.write_text(json.dumps(manifest))
        directories["Halide_Br"] = official
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess):
            output = self.run_cli("--splits", "all", "--runs", "1", "--start-seed", "2026")
        plan = json.loads((output / "experiment.json").read_text())
        self.assertEqual({job["data_dir"] for job in plan["jobs"]}, {str(path) for path in directories.values()})
        self.assertEqual({job["seed"] for job in plan["jobs"]}, {2026})

    def test_missing_named_features_are_rejected_before_any_training(self):
        directories = self.prepare_named_splits()
        (directories["Plate2_new"] / "drfp/test.pt").unlink()
        with patch.object(batch.subprocess, "run") as run, self.assertRaisesRegex(
            FileNotFoundError, "prepare_buchwald_hartwig_ahneman",
        ):
            self.run_cli("--splits", "all")
        run.assert_not_called()
        self.assertFalse((self.root / "outputs").exists())

    def test_named_metadata_must_match_the_requested_split(self):
        directories = self.prepare_named_splits()
        path = directories["Test1"] / "split.json"
        original = json.loads(path.read_text())
        for change in ({"dataset": "toy"}, {"split_method": "random"},
                       {"split_name": "Test2"}, {"ood_tag": "Test2"}):
            manifest = json.loads(json.dumps(original))
            manifest["definition"].update(change)
            manifest["identity"] = hashlib.sha256(json.dumps(manifest["definition"], sort_keys=True).encode()).hexdigest()
            path.write_text(json.dumps(manifest))
            with self.subTest(change=change), patch.object(batch.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "metadata does not match"):
                    self.run_cli("--splits", "Test1")
                run.assert_not_called()

    def test_changed_named_selection_cleans_only_generated_runs_in_its_output(self):
        self.prepare_named_splits()
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess):
            output = self.run_cli("--splits", "all", "--runs", "1")
        (output / "notes.txt").write_text("keep notes")
        random_marker = self.root / "outputs/ndp_random_splits/buchwald_hartwig_ahneman/drfp/summary.csv"
        random_marker.parent.mkdir(parents=True)
        random_marker.write_text("keep random results")
        with patch.object(batch.subprocess, "run", side_effect=self.fake_subprocess):
            self.run_cli("--splits", "Test1", "Plate2_new", "--runs", "1")
        self.assertEqual(len(list(output.glob("*/repeat_*_seed_*"))), 2)
        self.assertEqual((output / "notes.txt").read_text(), "keep notes")
        self.assertEqual(random_marker.read_text(), "keep random results")

    def test_invalid_named_selections_are_rejected_without_writes(self):
        self.prepare_named_splits()
        for options in (("--splits", "all", "Test1"), ("--splits", "Test1", "--dataset", "toy")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_cli(*options)
        for options in (("--splits", "unknown"), ("--splits", "Test1", "--ratios", "70:30"),
                        ("--exclude-splits", "Plate2"), ("--splits", "all", "--exclude-splits", "all"),
                        ("--splits", "all", "--exclude-splits", *batch.NAMED_SPLITS)):
            with self.subTest(options=options), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.run_cli(*options)
        self.assertFalse((self.root / "outputs").exists())


if __name__ == "__main__":
    unittest.main()
