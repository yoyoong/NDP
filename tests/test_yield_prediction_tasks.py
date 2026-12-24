"""Check task routing, held-out predictions and distinct evaluation reports."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.finetune_yield_prediction import main as finetune_main
from src.general_yield_prediction import main as general_main
from src.metrics.regression import point_regression_metrics, regression_metrics, regression_metrics_from_summary
from src.metrics.reporting import METRICS
from src.reaction_condition_recommendation import REPORT_TABLES, Settings, refresh_reports, write_reports
from src.util.artifacts import ROOT
from src.workflow import evaluate, evaluate_yields, prediction_config, validation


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

    def predict_yield(self, task, targets, num_samples, **options):
        predictions = (task["rxnfp"][targets, 0] + torch.randn(num_samples, len(targets)) * .04).clamp(0, 1)
        self.calls.append({"task_id": task["task_id"], "context": torch.empty(0, dtype=torch.long),
                           "targets": targets.clone(), "samples": predictions.numpy(), "options": options})
        return predictions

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
        self.config = {"seed": 7, "data": {"split_method": "random", "use_context": False,
                       "context_type": "percentages", "context_num": [25, 50]},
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
            self.assertNotIn("finetune", call["options"])
            self.assertEqual(set(call["targets"].tolist()), set(range(8)))
            repeat_r2.append(regression_metrics(self.tasks[0]["y"][call["targets"], 0].numpy(),
                                                call["samples"], .95, 1e-4)["r2"])
        self.assertNotAlmostEqual(metrics.r2, np.mean(repeat_r2), places=8)
        metadata = json.loads((output / "evaluation_metadata.json").read_text())
        self.assertEqual(metadata["task"], "general_yield_prediction")
        self.assertTrue({"context_num", "context_type", "context_seed", "context_adaptation"}.isdisjoint(metadata))
        self.assertTrue(all(not key.startswith("finetune") for key in metadata["config"]["evaluation"]))
        self.assertNotIn("resolved_config", metadata)

    def test_finetune_preserves_task_results_and_pools_all_rows_by_context_level(self):
        self.config["data"].update(split_method="ood", use_context=True)
        self.tasks.append(task("reaction-b", 12, start=100, offset=.15))
        output = self.run_task(finetune_main)
        self.assertEqual({path.name for path in output.iterdir()}, {
            "predictions.csv", "contexts.csv", "metrics_by_task.csv", "metrics_summary.csv",
            "evaluation_metadata.json", *{f"{stem}.{extension}" for stem in (
                "predicted_vs_true", "finetune_samples_vs_r2", "finetune_samples_vs_error", "uncertainty_vs_finetune_samples",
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
            selected = predictions[predictions.context_num == row.context_num]
            expected = regression_metrics_from_summary(
                selected.true_yield, selected.prediction_mean, selected.prediction_std,
                selected.lower, selected.upper, 1e-4,
            )
            self.assertEqual(row.target_points, len(selected))
            for metric in METRICS:
                self.assertAlmostEqual(getattr(row, metric), expected[metric])
            task_scores = by_task[by_task.context_num == row.context_num]
            self.assertNotAlmostEqual(row.r2, task_scores.r2.mean())
            self.assertNotAlmostEqual(row.rmse, task_scores.rmse.mean())
        self.assertTrue({f"{metric}_std" for metric in METRICS}.isdisjoint(summary.columns))
        for index in range(0, len(self.model.calls), 2):
            baseline, observed = self.model.calls[index:index + 2]
            self.assertGreater(len(observed["context"]), 0)
            self.assertFalse(set(observed["context"].tolist()) & set(observed["targets"].tolist()))
            torch.testing.assert_close(baseline["targets"], observed["targets"])
        self.assertEqual(set(contexts.context_num), {25., 50.})
        self.assertTrue({"task_id", "context_type", "context_num", "context_size"}.issubset(predictions.columns))
        self.assertTrue({"predicted_yield", "std"}.isdisjoint(predictions.columns))
        self.assertTrue(set(METRICS).issubset(summary.columns))
        self.assertTrue(all(call["options"]["finetune"] for call in self.model.calls))
        self.assertTrue(by_task.finetune_applied.all())
        metadata = json.loads((output / "evaluation_metadata.json").read_text())
        self.assertTrue(metadata["context_adaptation"]["finetune"])
        self.assertTrue(metadata["config"]["evaluation"]["finetune"])
        self.assertEqual(metadata["summary_aggregation"],
                         "All evaluated rows pooled per fine-tune sample level after repeat pooling.")

    def test_checkpoint_provenance_is_captured_before_prediction(self):
        original = b"test checkpoint provenance"
        for main in (general_main, finetune_main):
            for change in ("remove", "replace"):
                with self.subTest(main=main.__module__, change=change):
                    self.checkpoint.write_bytes(original)

                    def predict_then_change_checkpoint(*args, **kwargs):
                        result = evaluate(*args, **kwargs)
                        if change == "remove":
                            self.checkpoint.unlink()
                        else:
                            self.checkpoint.write_bytes(b"a different checkpoint")
                        return result

                    with patch("src.workflow.evaluate", side_effect=predict_then_change_checkpoint), patch(
                        "src.metrics.reporting.make_general_yield_plots",
                    ), patch("src.metrics.reporting.make_finetune_yield_plots"):
                        output = self.run_task(main)
                    metadata = json.loads((output / "evaluation_metadata.json").read_text())
                    self.assertEqual(metadata["checkpoint_sha256"], hashlib.sha256(original).hexdigest())
                    self.assertTrue((output / "predictions.csv").is_file())

    def test_finetune_always_adapts_and_preserves_tuning_settings(self):
        self.config["data"].update(split_method="ood", use_context=True)
        self.config["evaluation"].update(finetune_steps=9, finetune_lr=.002,
                                         finetune_prior_strength=.003, finetune_objective="prediction")
        cases = ((False, (), True, 9), (True, (), True, 9),
                 (False, ("--finetune-steps", "7"), True, 7))
        for saved, flags, enabled, steps in cases:
            with self.subTest(saved=saved, flags=flags), patch("src.metrics.reporting.make_finetune_yield_plots"):
                self.config["evaluation"]["finetune"] = saved
                self.model.calls.clear()
                output = self.run_task(finetune_main, *flags)
                metadata = json.loads((output / "evaluation_metadata.json").read_text())
                expected = dict(finetune=enabled, finetune_steps=steps, finetune_lr=.002,
                                finetune_prior_strength=.003, finetune_objective="prediction")
                self.assertEqual(metadata["context_adaptation"], expected)
                for call in self.model.calls:
                    self.assertEqual({key: call["options"][key] for key in expected}, expected)
                by_task = pd.read_csv(output / "metrics_by_task.csv")
                self.assertEqual(by_task.finetune_applied.tolist(), [True, True])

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

    def test_general_accepts_ood_and_pools_all_tasks_without_adaptation(self):
        self.config["data"].update(split_method="ood", use_context=True)
        self.tasks.append(task("reaction-b",12,start=100,offset=.15))
        self.tasks.append(task("singleton",1,start=300))
        output=self.run_task(general_main)
        predictions=pd.read_csv(output/"predictions.csv")
        metrics=pd.read_csv(output/"metrics.csv").iloc[0]
        self.assertEqual(len(predictions),21)
        self.assertNotIn("task_id",predictions)
        self.assertFalse((output/"metrics_by_task.csv").exists())
        self.assertEqual(len(list(output.glob("*.png"))),1)
        self.assertAlmostEqual(metrics.r2,point_regression_metrics(predictions.true_yield,predictions.prediction_mean)["r2"])
        self.assertTrue(all(len(c["context"])==0 and "finetune" not in c["options"] for c in self.model.calls))

    def test_general_bypasses_context_evaluation_and_invalid_adaptation_settings(self):
        self.config["data"].update(use_context=True,context_type="invalid",context_num=[-1])
        self.config["evaluation"].update(finetune=True,finetune_steps=-1,finetune_lr="invalid",
                                         finetune_objective="invalid")
        with patch.object(self.model,"sample_task",side_effect=AssertionError("adaptation API called")), patch(
            "src.workflow.evaluate_task",side_effect=AssertionError("Context evaluator called")
        ), patch("src.workflow.finetune_options",side_effect=AssertionError("adaptation settings parsed")):
            output=self.run_task(general_main)
        metadata=json.loads((output/"evaluation_metadata.json").read_text())
        self.assertEqual(len(pd.read_csv(output/"predictions.csv")),8)
        self.assertFalse(any(key.startswith("context_") for key in metadata["config"]["data"]))
        self.assertNotIn("use_context",metadata["config"]["data"])

    def test_general_samples_match_legacy_zero_context_evaluation(self):
        self.config["evaluation"]["finetune"]=False
        self.tasks.append(task("reaction-b",12,start=100,offset=.15))
        self.tasks.append(task("singleton",1,start=300))
        old,_=evaluate(self.model,self.tasks,self.config,context_type="count",context_num=[0])
        current=evaluate_yields(self.model,self.tasks,self.config)
        pd.testing.assert_frame_equal(current,old[list(current.columns)])

    def test_prediction_config_removes_only_supervision_settings_without_mutating_input(self):
        self.config["training"]={"lr":1e-4,"validation_context_num":[3],"max_context_points":64}
        clean=prediction_config(self.config)
        self.assertEqual(clean["training"],{"lr":1e-4})
        self.assertTrue(self.config["evaluation"]["finetune"])
        self.assertIn("context_num",self.config["data"])
        self.assertEqual(clean["seed"],self.config["seed"])
        self.assertNotIn("finetune",clean["evaluation"])

    def test_finetune_rejects_zero_before_loading_checkpoint(self):
        with patch("src.workflow.configuration",return_value=self.config),patch("src.workflow.load_run") as load:
            with self.assertRaisesRegex(ValueError,"positive.*general_yield_prediction"):
                finetune_main(["--config","saved.yaml","--cpu","--context-num","0"])
            load.assert_not_called()

    def test_finetune_works_for_no_context_training_and_omits_single_level_curves(self):
        self.config["evaluation"]["finetune"] = False
        output = self.run_task(finetune_main, "--context-type", "count", "--context-num", "2")
        self.assertEqual({path.stem for path in output.glob("*.png")}, {"predicted_vs_true"})
        summary=pd.read_csv(output/"metrics_summary.csv")
        self.assertEqual(set(summary.context_num),{2})
        self.assertEqual(set(summary.context_type),{"count"})
        self.assertTrue(all(len(c["context"])==2 and c["options"]["finetune"] for c in self.model.calls))

    def test_ood_default_reports_use_run_output_directory(self):
        general = self.run_task(general_main, explicit_output=False)
        self.assertEqual(general, self.root / "general_yield_prediction/test")
        self.config["data"].update(split_method="ood", use_context=True)
        self.config["evaluation"]["finetune"] = False
        finetune = self.run_task(finetune_main, "--context-num", "25", explicit_output=False)
        self.assertEqual(finetune, self.root/"finetune_yield_prediction/test")
        self.assertTrue((general / "metrics.csv").is_file())

    def test_general_command_has_no_context_or_finetune_options(self):
        for flag in ("--context-num", "--context-type", "--context-percentages", "--finetune"):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                general_main(["--config", "saved.yaml", flag, "1"])

    def test_finetune_cannot_be_disabled_by_cli(self):
        for flag in ("--finetune","--no-finetune","--context-percentages"):
            with self.subTest(flag=flag),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                finetune_main(["--config","saved.yaml",flag])

    def test_count_levels_pool_different_task_sizes_and_share_targets(self):
        self.tasks.append(task("reaction-b",12,start=100,offset=.15))
        output=self.run_task(finetune_main,"--context-type","count","--context-num","1","3")
        predictions=pd.read_csv(output/"predictions.csv")
        summary=pd.read_csv(output/"metrics_summary.csv")
        contexts=pd.read_csv(output/"contexts.csv")
        self.assertEqual(set(summary.context_num),{1,3})
        self.assertEqual(set(summary.n_tasks),{2})
        for level,group in predictions.groupby("context_num"):
            self.assertEqual(set(group.context_size),{level})
            self.assertAlmostEqual(summary.set_index("context_num").loc[level,"r2"],
                point_regression_metrics(group.true_yield,group.prediction_mean)["r2"])
        sizes=contexts.groupby(["task_id","context_repeat","context_num"]).size()
        for (_,_,level),size in sizes.items():
            self.assertEqual(size,level)
        for first,second in zip(self.model.calls[::2],self.model.calls[1::2]):
            self.assertEqual(len(first["context"]),1)
            self.assertEqual(len(second["context"]),3)
            torch.testing.assert_close(first["targets"],second["targets"])
            self.assertFalse(set(second["context"].tolist())&set(first["targets"].tolist()))

    def test_oversized_counts_fail_before_any_predictions(self):
        self.tasks.append(task("too-small",4,start=100))
        with self.assertRaisesRegex(ValueError,"too-small.*2 held-out"):
            self.run_task(finetune_main,"--context-type","count","--context-num","3")
        self.assertEqual(self.model.calls,[])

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
