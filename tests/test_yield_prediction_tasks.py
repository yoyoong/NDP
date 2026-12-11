"""Check task routing, held-out predictions and distinct evaluation reports."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.fewshot_yield_prediction import main as fewshot_main
from src.general_yield_prediction import main as general_main
from src.metrics.regression import point_regression_metrics, regression_metrics, regression_metrics_from_summary
from src.metrics.reporting import METRICS
from src.reaction_condition_recommendation import REPORT_TABLES, Settings, refresh_reports, write_reports
from src.util.artifacts import ROOT
from src.workflow import evaluate, validation


class RecordedPredictor:
    """Predict from fixed input features and record all Context/Target queries."""
    device = torch.device("cpu")
    min_context = 1
    mode = "yield"
    validation_context_percentages = [0, 25]
    hparams = {"evaluation_cfg": {}}
    denoiser = SimpleNamespace(yield_head_type="linear")
    diffusion = SimpleNamespace(prediction_type="x0")

    def __init__(self):
        self.calls = []

    def sample_task(self, task, context, targets, num_samples, **options):
        predictions = (task["rxnfp"][targets, 0] + torch.randn(num_samples, len(targets)) * .04).clamp(0, 1)
        self.calls.append({"task_id": task["task_id"], "context": context.clone(),
                           "targets": targets.clone(), "samples": predictions.numpy(), "options": options})
        return predictions


def task(name, count, start=0, offset=0.):
    values = torch.linspace(.1, .9, count)
    return {"task_id": name, "task_label": name, "row_id": torch.arange(start, start + count),
            "y": values[:, None], "rxnfp": (values + offset)[:, None],
            "categorical": {}, "continuous": torch.empty(count, 0),
            "condition_labels": [f"condition-{start + index}" for index in range(count)]}


class YieldPredictionTaskTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / "outputs/validation"
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="prediction-tasks-", dir=parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.checkpoint = self.root / "model.ckpt"
        self.checkpoint.write_bytes(b"test checkpoint provenance")
        self.config = {"seed": 7, "data": {"split_method": "random", "use_context": False},
                       "evaluation": {"checkpoint": str(self.checkpoint), "finetune": True,
                                      "num_samples": 3, "sampling_steps": 2},
                       "paths": {"output_dir": str(self.root)}}
        self.model = RecordedPredictor()
        self.tasks = [task("reaction-a", 8)]
        self.split_info = {"validation_source": "independent", "validation_sampling_unit": "task",
                           "train_validation_overlap_rows": 0, "train_test_overlap_rows": 0,
                           "validation_test_overlap_rows": 0}

    def save_preview(self, fig, output, stem):
        # Exercise the actual plots without paying publication-export DPI in unit tests.
        for extension in ("png", "pdf"):
            fig.savefig(Path(output) / f"{stem}.{extension}", dpi=72)

    def run_task(self, main, *extra, explicit_output=True):
        data = SimpleNamespace(tasks={"val": self.tasks, "test": self.tasks}, summary=lambda: self.split_info)
        args = ["--config", "saved.yaml", "--cpu", "--repeats", "2", *extra]
        if explicit_output:
            args.extend(["--output-dir", str(self.root / "report")])
        with patch("src.workflow.configuration", return_value=deepcopy(self.config)), patch(
            "src.workflow.load_run", return_value=(deepcopy(self.config), data, self.model),
        ), patch("src.metrics.reporting._publication_style", return_value={"font.family": "DejaVu Sans"}), patch(
            "src.metrics.reporting._save_figure", side_effect=self.save_preview,
        ), redirect_stdout(StringIO()):
            return main(args)

    def test_general_uses_all_rows_without_context_and_scores_combined_predictions(self):
        output = self.run_task(general_main)
        self.assertEqual(output, self.root / "report")
        self.assertEqual({path.name for path in output.iterdir()}, {
            "predictions.csv", "metrics.csv", "evaluation_metadata.json",
            "predicted_vs_true.png", "predicted_vs_true.pdf",
        })
        predictions = pd.read_csv(output / "predictions.csv")
        metrics = pd.read_csv(output / "metrics.csv").iloc[0]
        self.assertEqual(set(predictions.row_id), set(range(8)))
        self.assertTrue((predictions.n_repeats == 2).all())
        self.assertTrue({"task_id", "context_percentage", "predicted_yield", "std"}.isdisjoint(predictions.columns))
        expected = regression_metrics_from_summary(predictions.true_yield, predictions.prediction_mean,
            predictions.prediction_std, predictions.lower, predictions.upper, 1e-4)
        self.assertAlmostEqual(metrics.r2, expected["r2"])
        repeat_r2 = []
        for call in self.model.calls:
            self.assertEqual(len(call["context"]), 0)
            self.assertFalse(call["options"]["finetune"])
            self.assertEqual(set(call["targets"].tolist()), set(range(8)))
            repeat_r2.append(regression_metrics(self.tasks[0]["y"][call["targets"], 0].numpy(),
                                                call["samples"], .95, 1e-4)["r2"])
        self.assertNotAlmostEqual(metrics.r2, np.mean(repeat_r2), places=8)
        metadata = json.loads((output / "evaluation_metadata.json").read_text())
        self.assertEqual(metadata["task"], "general_yield_prediction")
        self.assertEqual(metadata["context_percentages"], [0.])
        self.assertNotIn("resolved_config", metadata)

    def test_fewshot_preserves_task_results_and_pools_all_rows_by_context_level(self):
        self.config["data"].update(split_method="ood", use_context=True)
        self.tasks.append(task("reaction-b", 12, start=100, offset=.15))
        output = self.run_task(fewshot_main)
        self.assertEqual({path.name for path in output.iterdir()}, {
            "predictions.csv", "contexts.csv", "metrics_by_task.csv", "metrics_summary.csv",
            "evaluation_metadata.json", *{f"{stem}.{extension}" for stem in (
                "predicted_vs_true", "context_size_vs_r2", "context_size_vs_error", "uncertainty_vs_context_size",
            ) for extension in ("png", "pdf")},
        })
        by_task = pd.read_csv(output / "metrics_by_task.csv")
        summary = pd.read_csv(output / "metrics_summary.csv")
        predictions = pd.read_csv(output / "predictions.csv")
        contexts = pd.read_csv(output / "contexts.csv")
        self.assertEqual(len(by_task), 4)
        self.assertEqual(len(summary), 2)
        self.assertEqual(set(summary.n_tasks), {2})
        for row in summary.itertuples():
            selected = predictions[predictions.context_percentage == row.context_percentage]
            expected = regression_metrics_from_summary(
                selected.true_yield, selected.prediction_mean, selected.prediction_std,
                selected.lower, selected.upper, 1e-4,
            )
            self.assertEqual(row.target_points, len(selected))
            for metric in METRICS:
                self.assertAlmostEqual(getattr(row, metric), expected[metric])
            task_scores = by_task[by_task.context_percentage == row.context_percentage]
            self.assertNotAlmostEqual(row.r2, task_scores.r2.mean())
            self.assertNotAlmostEqual(row.rmse, task_scores.rmse.mean())
        self.assertTrue({f"{metric}_std" for metric in METRICS}.isdisjoint(summary.columns))
        for index in range(0, len(self.model.calls), 2):
            baseline, observed = self.model.calls[index:index + 2]
            self.assertGreater(len(observed["context"]), 0)
            self.assertFalse(set(observed["context"].tolist()) & set(observed["targets"].tolist()))
            torch.testing.assert_close(baseline["targets"], observed["targets"])
        self.assertEqual(set(contexts.context_percentage), {25.})
        self.assertTrue({"task_id", "context_percentage", "context_size"}.issubset(predictions.columns))
        self.assertTrue({"predicted_yield", "std"}.isdisjoint(predictions.columns))
        self.assertTrue(set(METRICS).issubset(summary.columns))
        self.assertTrue(all(not call["options"]["finetune"] for call in self.model.calls))
        self.assertFalse(by_task.finetune_applied.any())
        metadata = json.loads((output / "evaluation_metadata.json").read_text())
        self.assertFalse(metadata["context_adaptation"]["finetune"])
        self.assertFalse(metadata["config"]["evaluation"]["finetune"])
        self.assertEqual(metadata["summary_aggregation"],
                         "All evaluated rows pooled per Context level after repeat pooling.")

    def test_fewshot_finetune_requires_explicit_flag_and_preserves_tuning_settings(self):
        self.config["data"].update(split_method="ood", use_context=True)
        self.config["evaluation"].update(finetune_steps=9, finetune_lr=.002,
                                         finetune_prior_strength=.003, finetune_objective="prediction")
        cases = ((False, ("--finetune",), True, 9),
                 (True, ("--no-finetune",), False, 9),
                 (True, ("--finetune-steps", "7"), False, 7))
        for saved, flags, enabled, steps in cases:
            with self.subTest(saved=saved, flags=flags), patch("src.metrics.reporting.make_fewshot_yield_plots"):
                self.config["evaluation"]["finetune"] = saved
                self.model.calls.clear()
                output = self.run_task(fewshot_main, *flags)
                metadata = json.loads((output / "evaluation_metadata.json").read_text())
                expected = dict(finetune=enabled, finetune_steps=steps, finetune_lr=.002,
                                finetune_prior_strength=.003, finetune_objective="prediction")
                self.assertEqual(metadata["context_adaptation"], expected)
                for call in self.model.calls:
                    self.assertEqual({key: call["options"][key] for key in expected}, expected)
                by_task = pd.read_csv(output / "metrics_by_task.csv")
                self.assertEqual(by_task.finetune_applied.tolist(), [False, enabled])

    def test_training_validation_matches_evaluation_on_all_rows_per_context(self):
        self.config["evaluation"].update(finetune=False, repeats=2)
        self.config["training"] = {"validation_draws": 2, "validation_samples": 3}
        self.model.validation_seed = self.config["seed"] + 10000
        second = task("reaction-b", 12, start=100)
        second["y"] = .2 + .2 * second["y"]
        second["rxnfp"] = second["y"] + .15
        self.tasks.append(second)
        for aggregation in (None, "predictions"):
            for levels in ([0], [0, 25]):
                with self.subTest(aggregation=aggregation, levels=levels):
                    if aggregation is not None:
                        self.config["training"]["validation_aggregation"] = aggregation
                    self.model.validation_context_percentages = levels
                    progress = []
                    actual = validation(self.model, self.tasks, self.config,
                                        on_task=lambda done, total: progress.append((done, total)))
                    predictions, by_task = evaluate(self.model, self.tasks, self.config)
                    expected = [point_regression_metrics(group.true_yield, group.prediction_mean)["r2"]
                                for _, group in predictions.groupby("context_percentage")]
                    self.assertAlmostEqual(actual, np.mean(expected))
                    self.assertNotAlmostEqual(actual, by_task.r2.mean())
                    self.assertEqual(progress, [(0, 2), (1, 2), (2, 2)])

    def test_legacy_validation_metrics_pool_all_tasks_within_each_repeat(self):
        self.config["evaluation"]["finetune"] = False
        self.config["training"] = {"validation_aggregation": "metrics",
                                  "validation_draws": 2, "validation_samples": 3}
        self.model.validation_seed = 123
        self.tasks.append(task("reaction-b", 12, start=100, offset=.15))
        actual = validation(self.model, self.tasks, self.config)
        pooled = {}
        task_scores = []
        for index, call in enumerate(self.model.calls):
            original = next(task for task in self.tasks if task["task_id"] == call["task_id"])
            truth = original["y"][call["targets"], 0].numpy()
            means = call["samples"].astype(np.float64).mean(axis=0)
            # Calls are ordered by task, repeat, then Context level.
            key = ((index // 2) % 2, index % 2)
            ys, ps = pooled.setdefault(key, ([], []))
            ys.extend(truth)
            ps.extend(means)
            task_scores.append(point_regression_metrics(truth, means)["r2"])
        expected = np.mean([point_regression_metrics(ys, ps)["r2"] for ys, ps in pooled.values()])
        self.assertAlmostEqual(actual, expected)
        self.assertNotAlmostEqual(actual, np.mean(task_scores))

    def test_wrong_split_is_rejected_before_loading_checkpoint(self):
        for main, method, expected in ((general_main, "ood", "fewshot_yield_prediction"),
                                       (fewshot_main, "random", "general_yield_prediction")):
            with self.subTest(method=method), patch("src.workflow.configuration", return_value={
                "data": {"split_method": method},
            }), patch("src.workflow.load_run") as load:
                with self.assertRaisesRegex(ValueError, expected):
                    main(["--config", "saved.yaml", "--cpu"])
                load.assert_not_called()

    def test_fewshot_keeps_zero_context_baselines_and_omits_single_level_curves(self):
        self.config["data"].update(split_method="ood", use_context=True)
        self.config["evaluation"]["finetune"] = False
        baseline = self.run_task(fewshot_main, "--context-percentages", "0")
        self.assertTrue(pd.read_csv(baseline / "contexts.csv").empty)
        self.assertEqual(set(pd.read_csv(baseline / "metrics_summary.csv").context_percentage), {0.})
        output = self.run_task(fewshot_main, "--context-percentages", "25")
        self.assertEqual({path.stem for path in output.glob("*.png")}, {"predicted_vs_true"})
        self.assertEqual(set(pd.read_csv(output / "metrics_summary.csv").context_percentage), {25.})
        self.config["data"]["use_context"] = False
        with self.assertRaisesRegex(ValueError, "trained with Context"):
            self.run_task(fewshot_main, "--context-percentages", "25")

    def test_ood_default_reports_use_run_output_directory(self):
        general = self.run_task(general_main, explicit_output=False)
        self.assertEqual(general, self.root / "general_yield_prediction/test")
        self.config["data"].update(split_method="ood", use_context=True)
        self.config["evaluation"]["finetune"] = False
        fewshot = self.run_task(fewshot_main, "--context-percentages", "25", explicit_output=False)
        self.assertEqual(fewshot, self.root)
        self.assertFalse((self.root / "fewshot_yield_prediction").exists())
        self.assertTrue((general / "metrics.csv").is_file())

    def test_general_command_has_no_context_or_finetune_options(self):
        for flag in ("--context-percentages", "--finetune"):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                general_main(["--config", "saved.yaml", flag, "1"])

    def test_condition_recommendation_reports_replot_without_duplicate_metrics_json(self):
        output = self.root / "recommendation"
        output.mkdir()
        summary = pd.DataFrame([{"task_id": "reaction-a", "task_label": "C.O>>CO", "task_name": "Reaction A"}])
        for filename in REPORT_TABLES:
            summary.to_csv(output / filename, index=False)
        settings = Settings(context_percentages=(0.,), budgets=(1,), target_yields=(), num_samples=1,
                            sampling_steps=2, random_repeats=2, bootstrap_repeats=2, plot_k=1)
        write_reports(summary, output, settings, {"status": "complete"})
        self.assertTrue((output / "evaluation_config.json").is_file())
        self.assertFalse((output / "metrics.json").exists())
        with patch("src.reaction_condition_recommendation.make_plots", return_value=[]), redirect_stdout(StringIO()):
            refresh_reports(output)
        self.assertEqual(pd.read_csv(output / "task_index.csv").task_name.tolist(), ["Reaction A"])
        self.assertFalse((output / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
