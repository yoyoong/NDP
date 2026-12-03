"""Validate regime choices without consulting or importing test predictors."""
import unittest

from experiments.ndp_yield_random_regimes import regime_for, same_training, select_regimes


class RegimeSelectionTests(unittest.TestCase):
    def test_different_inner_winners_are_selected_for_each_regime(self):
        candidates = []
        for name, high, low in [("wide", .94, .82), ("small", .90, .88)]:
            candidates.append({"name": name, "changes": {}, "results": [
                {"ratio": ratio, "seed": seed, "best_inner_r2": value}
                for ratio, value in [("30:70", high), ("10:90", low)] for seed in [42, 43, 44]]})
        chosen = select_regimes(candidates)
        self.assertEqual(chosen["higher_train_fraction"]["name"], "wide")
        self.assertEqual(chosen["lower_train_fraction"]["name"], "small")
        self.assertEqual(regime_for("30:70"), "higher_train_fraction")
        self.assertEqual(regime_for("70:30"), "higher_train_fraction")
        self.assertEqual(regime_for("20:80"), "lower_train_fraction")
        self.assertEqual(regime_for("5:95"), "lower_train_fraction")

    def test_only_prediction_sample_count_can_differ_when_reusing_epoch_calibration(self):
        original = {"model.layers": 2, "evaluation.num_samples": 32, "evaluation.sampling_steps": 20}
        self.assertTrue(same_training(original, {**original, "evaluation.num_samples": 64}))
        self.assertFalse(same_training(original, {**original, "evaluation.sampling_steps": 2}))
        self.assertFalse(same_training(original, {**original, "model.layers": 3}))


if __name__ == "__main__":
    unittest.main()
