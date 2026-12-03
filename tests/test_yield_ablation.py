"""Scientific protocol and resumability checks for the independent search."""
from copy import deepcopy
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

from src.scripts.ablate_random_yield import (
    Campaign, changes_config, inner_partition, summarize_test,
)


class YieldAblationTests(unittest.TestCase):
    def test_inner_holdout_is_disjoint_and_contains_only_outer_training_rows(self):
        outer = list(range(0, 1000, 3))
        selected = inner_partition(outer, 42, .2)
        self.assertEqual(selected, inner_partition(outer, 42, .2))
        self.assertNotEqual(selected, inner_partition(outer, 43, .2))
        self.assertFalse(set(selected["train"]) & set(selected["val"]))
        self.assertEqual(set(selected["train"] + selected["val"]), set(outer))
        self.assertEqual(selected["test"], [])
        self.assertEqual(len(selected["val"]), round(len(outer) * .2))

    def test_changes_do_not_mutate_baseline_and_invalid_diffusion_is_rejected(self):
        base = {"data": {"use_context": False}, "model": {"hidden_dim": 128, "num_heads": 4},
                "diffusion": {"mode": "yield", "steps": 100},
                "evaluation": {"sampling_steps": 20}, "training": {"lr": .001}}
        before = deepcopy(base)
        changed = changes_config(base, {"model.hidden_dim": 256, "training.lr": .003})
        self.assertEqual(base, before)
        self.assertEqual(changed["model"]["hidden_dim"], 256)
        with self.assertRaises(ValueError):
            changes_config(base, {"diffusion.steps": 10})
        with self.assertRaises(ValueError):
            changes_config(base, {"model.hidden_dim": 127})
        with self.assertRaises(ValueError):
            changes_config(base, {"data.use_context": True})

    def test_population_std_and_all_three_reference_metrics_are_compared(self):
        rows = [{"ratio": "70_30", "seed": seed, "r2": r2, "mae": 3., "rmse": 5.}
                for seed, r2 in ((42, .97), (43, .98))]
        result = summarize_test(rows, [42, 43])[0]
        self.assertTrue(result["complete"])
        self.assertEqual(result["yield_units"], "percentage_points")
        self.assertAlmostEqual(result["r2_std"], statistics.pstdev([.97, .98]))
        self.assertTrue(result["r2_beats_reference_mean"])
        self.assertFalse(result["mae_beats_reference_mean"])
        self.assertFalse(result["rmse_beats_reference_mean"])
        self.assertFalse(summarize_test(rows, [42, 43, 44])[0]["complete"])
        with self.assertRaises(ValueError):
            summarize_test(rows + rows[:1], [42, 43])

    def test_candidate_ranking_uses_only_inner_results(self):
        campaign = object.__new__(Campaign)
        campaign.spec = {"screen_ratios": ["30:70", "10:90"]}
        candidates = [{"name": "a", "changes": {}}, {"name": "b", "changes": {"training.lr": .003}}]
        calls = []

        def fake_fit(name, changes, ratio, seed):
            calls.append((name, ratio, seed))
            return {"best_inner_r2": .8 if name == "a" else .9}

        campaign.fit = fake_fit
        ranked = campaign.rank(candidates, [42, 43])
        self.assertEqual([row["name"] for row in ranked], ["b", "a"])
        self.assertEqual(len(calls), 8)
        self.assertEqual(ranked[0]["n_runs"], 4)

    def test_report_does_not_treat_one_completed_ratio_as_full_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            campaign = object.__new__(Campaign)
            campaign.output = Path(tmp)
            campaign.plan = {"identity": "toy"}
            campaign.spec = {"benchmark_seeds": [42], "benchmark_ratios": ["70:30", "10:90"]}
            target = Path(tmp) / "refit/selected/70_30/42/test_metrics.json"
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps({"ratio": "70_30", "seed": 42, "r2": .99, "mae": 2., "rmse": 3.}))
            campaign.report()
            self.assertIn("INCOMPLETE", (Path(tmp) / "report.txt").read_text())

    def test_selection_sampling_and_all_epoch_counts_are_frozen_before_testing(self):
        with tempfile.TemporaryDirectory() as tmp:
            campaign = object.__new__(Campaign)
            campaign.output = Path(tmp)
            campaign.base = {"data": {"use_context": False, "representation": "role_aware_morgan"},
                "model": {"hidden_dim": 128, "num_heads": 4},
                "diffusion": {"mode": "yield", "steps": 100},
                "training": {}, "evaluation": {"sampling_steps": 20}}
            campaign.spec = {"ablations": [{"name": "baseline", "changes": {}}],
                "screen_ratios": ["30:70"], "screen_seeds": [42], "screen_epochs": 2,
                "combinations": [], "confirmation_seeds": [43], "promote_top": 1,
                "sampling_steps": [2, 20], "num_samples": [8], "calibration_seeds": [42],
                "benchmark_ratios": ["70:30", "10:90"], "benchmark_seeds": [42, 43]}
            campaign.plan = {"identity": "toy", "splits": {
                f"{ratio}/42": {"data_dir": "/prepared/" + ratio}
                for ratio in campaign.spec["benchmark_ratios"]}}
            campaign.initialize_runtime = lambda: None
            campaign.report = lambda: None
            calls = []

            def fit(name, changes, ratio, seed, *, inner=True, epochs=None):
                calls.append(("fit", name, ratio, seed, inner))
                return {"name": name, "changes": changes, "ratio": ratio, "seed": seed,
                        "best_epoch": 17, "best_inner_r2": .9}

            def test(fitted, changes):
                self.assertTrue((Path(tmp) / "selection.json").is_file())
                self.assertEqual(json.loads((Path(tmp) / "fixed_epochs.json").read_text()),
                                 {"70:30": 17, "10:90": 17})
                self.assertEqual(changes["evaluation.sampling_steps"], 2)
                self.assertTrue(all((Path(tmp) / "best_configs" / (r.replace(":", "_") + ".yaml")).is_file()
                                    for r in campaign.spec["benchmark_ratios"]))
                calls.append(("test", fitted["ratio"], fitted["seed"]))

            campaign.fit = fit
            campaign.test = test
            campaign.sampling_trial = lambda fitted, steps, samples: {
                "r2": .95 if steps == 2 else .9, "sampling_steps": steps, "num_samples": samples}
            campaign.run()
            first_test = next(i for i, row in enumerate(calls) if row[0] == "test")
            calibrations = [row for row in calls[:first_test] if row[:2] == ("fit", "calibrate_selected")]
            self.assertEqual({row[2] for row in calibrations}, {"70:30", "10:90"})
            self.assertEqual(sum(row[0] == "test" for row in calls), 4)


if __name__ == "__main__":
    unittest.main()
