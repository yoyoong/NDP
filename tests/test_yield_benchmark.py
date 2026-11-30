"""Verify split integrity, units, calibration and the shared evaluation contract."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.benchmark.util import (
    load_yield_data, make_predictor, read_json, resolve_runs, sha256, summarize_metrics, write_json,
)
from src.benchmark.yield_prediction import evaluate_run
from src.metrics.regression import point_regression_metrics
from src.util.artifacts import ROOT


class YieldBenchmarkTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / "outputs/validation"
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=parent, prefix="yield-benchmark-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def table(self, name, yields, **columns):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        default = {"reaction_smiles": ["C.O>>CO"] * len(yields), "yield": yields}
        pd.DataFrame({**default, **columns}).to_csv(path, index=False)
        return path

    def test_percent_and_fraction_match_and_components_include_conditions(self):
        a = load_yield_data(self.table("a.csv", [.2, .8]), yield_units="fraction")
        b = load_yield_data(self.table("b.csv", [20, 80]), yield_units="percent")
        np.testing.assert_array_equal(a.labels, b.labels)
        path = self.root / "components.csv"
        pd.DataFrame({"reactants": ["C.O"], "product": ["CO"], "base": ["N"],
                      "solvent": ["__NONE__"], "yield": [.5]}).to_csv(path, index=False)
        self.assertEqual(load_yield_data(path, yield_units="fraction").reactions, ["C.O.N>>CO"])
        with self.assertRaisesRegex(ValueError, "Fraction yields"):
            load_yield_data(b.path, yield_units="fraction")
        # Preserve experimental noise outside the nominal range for the official protocol.
        noise = load_yield_data(self.table("noise.csv", [-1, 101]), yield_units="percent")
        np.testing.assert_array_equal(noise.labels, [-1, 101])

    def test_manifest_paths_are_relative_to_manifest_and_filter_is_validated(self):
        manifest = self.root / "benchmark.json"
        write_json(manifest, {"version": 1, "model": "yieldbert", "yield_units": "percent", "runs": [
            {"name": "FullCV_01", "checkpoint": "weights/one", "data_dir": "data/one"},
            {"name": "FullCV_02", "checkpoint": "weights/two", "data_dir": "data/two"}]})
        runs = resolve_runs(manifest=manifest, selected=["FullCV_02"])
        self.assertEqual(runs[0]["checkpoint"], str(self.root / "weights/two"))
        self.assertEqual(runs[0]["yield_units"], "percent")
        with self.assertRaisesRegex(ValueError, "Unknown runs"):
            resolve_runs(manifest=manifest, selected=["FullCV_11"])
        with self.assertRaisesRegex(ValueError, "either"):
            resolve_runs(manifest=manifest, checkpoint="other")

    def test_metrics_and_population_summary(self):
        scores = point_regression_metrics([0, 50, 100], [0, 40, 100])
        self.assertAlmostEqual(scores["r2"], .98)
        self.assertAlmostEqual(scores["mae"], 10 / 3)
        self.assertAlmostEqual(scores["rmse"], np.sqrt(100 / 3))
        rows = [{"model": "yieldbert", "split": "test", "r2": r2, "mae": mae, "rmse": rmse}
                for r2, mae, rmse in [(.8, 2, 3), (1., 4, 5)]]
        summary = summarize_metrics(rows)[0]
        self.assertAlmostEqual(summary["r2_mean"], .9)
        self.assertAlmostEqual(summary["r2_std"], .1)
        self.assertEqual(summary["mae_mean"], 3)
        self.assertEqual(summary["mae_std"], 1)
        with self.assertRaisesRegex(ValueError, "aligned"):
            point_regression_metrics([1, 2], [1])
        with self.assertRaisesRegex(ValueError, "finite"):
            point_regression_metrics([1, 2], [1, np.nan])

    def test_official_chemistry_matches_published_examples_without_recanonicalization(self):
        from src.benchmark.yieldbert import build_official_reactions

        reference = read_json(ROOT / "models/yieldbert/source/bh_smiles_reference.json")
        frame = pd.DataFrame(reference["official_example_rows"])
        reactions = build_official_reactions(frame, reference)
        self.assertEqual(reactions, reference["official_example_reactions"])
        self.assertEqual(len(reference["canonical_smiles"]), 44)
        self.assertEqual(len(reference["product_by_aryl_halide"]), 15)
        self.assertIn("N~1", reference["catalyst"])

    def test_common_evaluation_clips_predictions_and_writes_aligned_outputs(self):
        train = self.table("data/train.csv", [.1, .3])
        self.table("data/test.csv", [0, 1])
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "pytorch_model.bin").write_bytes(b"test-checkpoint")
        args = argparse.Namespace(yield_units="fraction", label_column="yield", reaction_column=None,
                                  condition_columns=[], split="test", batch_size=2, clip=True,
                                  output_dir=str(self.root / "results"))
        class Predictor:
            metadata = {"label_mean": 20.}
            checkpoint_sha256 = sha256(checkpoint / "pytorch_model.bin")
            def predict(self, reactions):
                return np.array([-5., 110.])
        with patch("src.benchmark.yieldbert.create_predictor", return_value=Predictor()) as factory:
            row = evaluate_run({"model": "yieldbert", "name": "one", "checkpoint": str(checkpoint),
                                "data_dir": str(train.parent)}, args, "cpu")
        self.assertEqual(row["r2"], 1.)
        self.assertEqual(row["mae"], 0.)
        np.testing.assert_array_equal(factory.call_args.args[1].labels, [10., 30.])
        predictions = pd.read_csv(self.root / "results/one/predictions.csv")
        np.testing.assert_array_equal(predictions.true_yield, [0., 100.])
        np.testing.assert_array_equal(predictions.predicted_yield, [0., 100.])
        np.testing.assert_array_equal(predictions.unclipped_yield, [-5., 110.])
        metadata = read_json(self.root / "results/one/metadata.json")
        self.assertEqual(metadata["yield_units"], "percent")
        self.assertEqual(metadata["checkpoint_sha256"], sha256(checkpoint / "pytorch_model.bin"))
        write_json(checkpoint / "benchmark.json", {"yield_units": "fraction", "data_sha256": {"train": sha256(train)}})
        train.write_text(train.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate_run({"model": "yieldbert", "name": "one", "checkpoint": str(checkpoint),
                          "data_dir": str(train.parent)}, args, "cpu")

    def test_yieldbert_loads_complete_weights_and_uses_training_sample_std(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        from transformers import BertConfig, BertForSequenceClassification

        torch.set_num_threads(1)
        torch.manual_seed(3)
        checkpoint = self.root / "tiny"
        checkpoint.mkdir()
        vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "C", "O", "N", ".", ">>"]
        (checkpoint / "vocab.txt").write_text("\n".join(vocabulary) + "\n")
        model = BertForSequenceClassification(BertConfig(vocab_size=len(vocabulary), hidden_size=8,
            intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=16, num_labels=1)).eval()
        model.save_pretrained(checkpoint)
        write_json(checkpoint / "model_args.json", {"max_seq_length": 8})
        train = load_yield_data(self.table("train.csv", [0, 100]), yield_units="percent")
        predictor = make_predictor("yieldbert", checkpoint, train, device="cpu", batch_size=1)
        self.assertEqual(predictor.mean, 50.)
        self.assertAlmostEqual(predictor.std, np.sqrt(5000))
        reactions = ["C.O>>CO", "C.N>>CN"]
        inputs = predictor.tokenizer(reactions, padding="max_length", truncation=True, max_length=8,
                                     return_tensors="pt")
        with torch.inference_mode():
            expected = model(**inputs).logits.numpy().reshape(-1).astype(np.float64) * np.sqrt(5000) + 50
        np.testing.assert_allclose(predictor.predict(reactions), expected, rtol=1e-6)
        # A saved transform belongs to the checkpoint, regardless of new evaluation labels.
        write_json(checkpoint / "benchmark.json", {"model": "yieldbert", "max_length": 8,
            "label_transform": {"type": "standardize", "mean": 32., "std": 27.}})
        calibrated = make_predictor("yieldbert", checkpoint, None, device="cpu", batch_size=1)
        self.assertEqual((calibrated.mean, calibrated.std), (32., 27.))
        with self.assertRaisesRegex(ValueError, "silently discard"):
            calibrated.predict(["C X>>C"])


if __name__ == "__main__":
    unittest.main()
