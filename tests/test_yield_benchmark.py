"""Verify index splits, shared evaluation and independent YieldBERT fine-tuning."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmark.util import (
    build_official_reactions, definition_identity, fit_predictor, generate_random_splits,
    load_index_data, load_yield_data, make_predictor, read_index_split, read_index_splits, read_json,
    resolve_runs, sha256, summarize_metrics, write_json,
)
from benchmark.yield_prediction_benchmark import evaluate_run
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

    def index_split(self):
        source = self.table("source.csv", [.1, .3, 0., 1.])
        indices = {"train": [0, 1], "val": [], "test": [2, 3]}
        definition = {"dataset": "toy", "split_method": "random", "seed": 42,
                      "split_ratios": [.5, 0., .5], "row_indices_sha256": definition_identity(indices),
                      "source": {"path": "source.csv", "format": "csv", "sha256": sha256(source),
                                 "yield_units": "fraction"}}
        path = self.root / "split.json"
        write_json(path, {"version": 1, "name": "50_50_Random1", "definition": definition,
                          "identity": definition_identity(definition), "n_rows": 4,
                          "ratio": "50_50", "repeat": 1, "row_indices": indices})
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
        noise = load_yield_data(self.table("noise.csv", [-1, 101]), yield_units="percent")
        np.testing.assert_array_equal(noise.labels, [-1, 101])

    def test_thirty_reproducible_index_only_splits_have_nested_training_sets(self):
        source = {"path": "../source.xlsx", "format": "xlsx", "sha256": "example"}
        paths = generate_random_splits(self.root, source, 3955, dataset="toy")
        self.assertEqual(len(paths), 6)
        expected = {"70_30": 2768, "50_50": 1977, "30_70": 1186,
                    "20_80": 791, "10_90": 395, "05_95": 197}
        seen = set()
        specs = {}
        for path in paths:
            self.assertTrue(path.name.endswith("_random_5.json"))
            repetitions = read_index_splits(path)
            self.assertEqual(len(repetitions), 5)
            for spec in repetitions:
                specs[spec["name"]] = spec
                train, test = spec["row_indices"]["train"], spec["row_indices"]["test"]
                self.assertEqual(len(train), expected[spec["ratio"]])
                self.assertEqual(len(test), 3955 - len(train))
                self.assertEqual(spec["row_indices"]["val"], [])
                self.assertEqual(spec["definition"]["seed"], 41 + spec["repeat"])
                self.assertNotIn("model", spec)
                self.assertNotIn("checkpoint", spec)
                seen.add(tuple(train))
        self.assertEqual(len(seen), 30)
        for repeat in range(1, 6):
            larger = specs[f"70_30_Random{repeat}"]["row_indices"]["train"]
            for ratio in ("50_50", "30_70", "20_80", "10_90", "05_95"):
                smaller = specs[f"{ratio}_Random{repeat}"]["row_indices"]["train"]
                self.assertEqual(smaller, larger[:len(smaller)])
        hashes = [sha256(path) for path in paths]
        generate_random_splits(self.root, source, 3955, dataset="toy")
        self.assertEqual(hashes, [sha256(path) for path in paths])
        self.assertEqual(len(list(self.root.rglob("*.json"))), 6)
        self.assertEqual(list(self.root.iterdir()), list(self.root.glob("*.json")))
        self.assertEqual(list(self.root.rglob("*.csv")), [])

    def test_split_source_alignment_hashes_and_indices_are_validated(self):
        path = self.index_split()
        spec, stages = load_index_data(path)
        np.testing.assert_array_equal(stages["train"].labels, [10., 30.])
        np.testing.assert_array_equal(stages["test"].labels, [0., 100.])
        np.testing.assert_array_equal(stages["test"].frame.row_id, [2, 3])
        self.assertEqual(len(stages["val"].labels), 0)
        altered = read_json(path)
        altered["row_indices"]["test"] = [1, 3]
        write_json(path, altered)
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_index_split(path)
        altered["definition"]["row_indices_sha256"] = definition_identity(altered["row_indices"])
        altered["identity"] = definition_identity(altered["definition"])
        write_json(path, altered)
        with self.assertRaisesRegex(ValueError, "overlap"):
            read_index_split(path)
        write_json(path, spec)
        (self.root / "source.csv").write_text("changed source")
        with self.assertRaisesRegex(ValueError, "Source checksum"):
            load_index_data(path)

    def test_runs_resolve_weights_templates_and_validate_filters(self):
        path = self.index_split()
        runs = resolve_runs(split_json=[path], model="yieldbert", checkpoint=self.root / "{run}/checkpoint",
                            selected=["50_50_Random1"])
        self.assertEqual(runs[0]["checkpoint"], str(self.root / "50_50_Random1/checkpoint"))
        self.assertEqual(runs[0]["split_json"], str(path))
        with self.assertRaisesRegex(ValueError, "Unknown runs"):
            resolve_runs(split_json=[path], model="yieldbert", checkpoint=self.root, selected=["unknown"])
        with self.assertRaisesRegex(ValueError, "unique"):
            resolve_runs(split_json=[path, path], model="yieldbert", checkpoint=self.root)
        with self.assertRaisesRegex(ValueError, "Unsupported model"):
            resolve_runs(split_json=[path], model="unknown", checkpoint=self.root)

    def test_common_evaluation_handles_all_repetitions_in_one_json(self):
        source = self.table("source.csv", np.linspace(0, 1, 20))
        paths = generate_random_splits(
            self.root / "splits", {"path": "../source.csv", "format": "csv",
                                   "sha256": sha256(source), "yield_units": "fraction"},
            20, train_percentages=(70,), dataset="toy",
        )
        runs = resolve_runs(split_json=paths, model="yieldbert", checkpoint=self.root / "pretrained")
        args = argparse.Namespace(yield_units=None, label_column="yield", reaction_column=None,
                                  condition_columns=[], split="test", batch_size=2, clip=True,
                                  mode="train-eval", epochs=10, train_batch_size=16, learning_rate=None,
                                  seed=42, output_dir=str(self.root / "results"),
                                  checkpoint_dir=str(self.root / "checkpoints"))
        class Predictor:
            metadata = {}
            checkpoint_sha256 = "fake-weight-hash"
            def predict(self, reactions):
                return np.full(len(reactions), 50.)
        with patch("benchmark.models.yieldbert.yield_prediction.train_predictor", return_value=Predictor()) as factory:
            rows = [evaluate_run(run, args, "cpu") for run in runs]
        self.assertEqual(factory.call_count, 5)
        self.assertEqual(summarize_metrics(rows)[0]["n_runs"], 5)
        for spec in read_index_splits(paths[0]):
            predictions = pd.read_csv(self.root / "results" / spec["name"] / "predictions.csv")
            np.testing.assert_array_equal(predictions.row_id, spec["row_indices"]["test"])
            np.testing.assert_allclose(predictions.true_yield,
                                       np.linspace(0, 100, 20)[spec["row_indices"]["test"]])

    def test_metrics_are_summarized_separately_by_ratio(self):
        scores = point_regression_metrics([0, 50, 100], [0, 40, 100])
        self.assertAlmostEqual(scores["r2"], .98)
        self.assertAlmostEqual(scores["mae"], 10 / 3)
        self.assertAlmostEqual(scores["rmse"], np.sqrt(100 / 3))
        rows = [{"model": "yieldbert", "split": "test", "ratio": ratio, "r2": r2, "mae": mae, "rmse": rmse}
                for ratio, r2, mae, rmse in [("70_30", .8, 2, 3), ("70_30", 1., 4, 5), ("50_50", .2, 9, 10)]]
        summaries = summarize_metrics(rows)
        self.assertEqual(len(summaries), 2)
        summary = summaries[0]
        self.assertEqual((summary["ratio"], summary["n_runs"]), ("70_30", 2))
        self.assertAlmostEqual(summary["r2_mean"], .9)
        self.assertAlmostEqual(summary["r2_std"], .1)
        self.assertEqual(summary["mae_mean"], 3)
        self.assertEqual(summary["mae_std"], 1)
        with self.assertRaisesRegex(ValueError, "aligned"):
            point_regression_metrics([1, 2], [1])
        with self.assertRaisesRegex(ValueError, "finite"):
            point_regression_metrics([1, 2], [1, np.nan])

    def test_official_chemistry_matches_published_examples_without_recanonicalization(self):
        reference = read_json(ROOT / "benchmark/data/Buchwald-Hartwig_Ahneman/bh_smiles_reference.json")
        reactions = build_official_reactions(pd.DataFrame(reference["official_example_rows"]), reference)
        self.assertEqual(reactions, reference["official_example_reactions"])
        self.assertEqual(len(reference["canonical_smiles"]), 44)
        self.assertEqual(len(reference["product_by_aryl_halide"]), 15)
        self.assertIn("N~1", reference["catalyst"])

    def test_common_training_receives_only_train_rows_and_saves_aligned_predictions(self):
        path = self.index_split()
        args = argparse.Namespace(yield_units=None, label_column="yield", reaction_column=None,
                                  condition_columns=[], split="test", batch_size=2, clip=True,
                                  mode="train-eval", epochs=10, train_batch_size=16, learning_rate=None,
                                  seed=42, output_dir=str(self.root / "results"),
                                  checkpoint_dir=str(self.root / "checkpoints"))
        class Predictor:
            metadata = {"label_mean": 20.}
            checkpoint_sha256 = "fake-weight-hash"
            def predict(self, reactions):
                return np.array([-5., 110.])
        run = {"model": "yieldbert", "name": "50_50_Random1", "checkpoint": str(self.root / "pretrained"),
               "split_json": str(path)}
        with patch("benchmark.models.yieldbert.yield_prediction.train_predictor", return_value=Predictor()) as factory:
            row = evaluate_run(run, args, "cpu")
        self.assertEqual(row["r2"], 1.)
        self.assertEqual(row["mae"], 0.)
        np.testing.assert_array_equal(factory.call_args.args[1].labels, [10., 30.])
        self.assertEqual(factory.call_args.kwargs["split_identity"], read_json(path)["identity"])
        predictions = pd.read_csv(self.root / "results/50_50_Random1/predictions.csv")
        np.testing.assert_array_equal(predictions.row_id, [2, 3])
        np.testing.assert_array_equal(predictions.true_yield, [0., 100.])
        np.testing.assert_array_equal(predictions.predicted_yield, [0., 100.])
        np.testing.assert_array_equal(predictions.unclipped_yield, [-5., 110.])
        metadata = read_json(self.root / "results/50_50_Random1/metadata.json")
        self.assertEqual(metadata["yield_units"], "percent")
        self.assertEqual(metadata["checkpoint_sha256"], "fake-weight-hash")
        self.assertEqual(metadata["split_json_sha256"], sha256(path))
        args.mode = "evaluate"
        with self.assertRaisesRegex(ValueError, "not trained on this index split"):
            evaluate_run(run, args, "cpu")
        write_json(self.root / "pretrained/benchmark.json", {"split_identity": read_json(path)["identity"]})
        with patch("benchmark.models.yieldbert.yield_prediction.create_predictor", return_value=Predictor()):
            self.assertEqual(evaluate_run(run, args, "cpu")["r2"], 1.)
        args.split = "val"
        with self.assertRaisesRegex(ValueError, "no validation set"):
            evaluate_run(run, args, "cpu")

    def test_real_mlm_finetuning_saves_calibration_and_rejects_bh_initialization(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        from transformers import BertConfig, BertForMaskedLM, BertForSequenceClassification

        torch.set_num_threads(1)
        torch.manual_seed(3)
        checkpoint = self.root / "tiny_pretrained"
        checkpoint.mkdir()
        vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "C", "O", "N", ".", ">>"]
        (checkpoint / "vocab.txt").write_text("\n".join(vocabulary) + "\n")
        model = BertForMaskedLM(BertConfig(vocab_size=len(vocabulary), hidden_size=8,
            intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=16))
        model.save_pretrained(checkpoint)
        write_json(checkpoint / "model_args.json", {"max_seq_length": 8})
        train = load_yield_data(self.table("train.csv", [0, 100]), yield_units="percent")
        output = self.root / "trained"
        modes = []
        forward = BertForSequenceClassification.forward
        def track_training_mode(model, *args, **kwargs):
            if "labels" in kwargs:
                modes.append((model.training, torch.is_grad_enabled()))
            return forward(model, *args, **kwargs)
        with patch.object(BertForSequenceClassification, "forward", track_training_mode):
            predictor = fit_predictor("yieldbert", checkpoint, train, device="cpu", batch_size=1,
                                      output_dir=output, epochs=2, train_batch_size=2, split_identity="test-split")
        self.assertEqual(modes, [(True, True), (False, True)])
        self.assertEqual(predictor.mean, 50.)
        self.assertAlmostEqual(predictor.std, np.sqrt(5000))
        metadata = read_json(output / "benchmark.json")
        self.assertEqual(metadata["split_identity"], "test-split")
        self.assertEqual(metadata["training"]["selection"], "final_fixed_epoch")
        self.assertEqual(metadata["training"]["n_train"], 2)
        self.assertEqual(len(metadata["training"]["epoch_train_loss"]), 2)
        self.assertEqual(metadata["training"]["epoch_model_modes"], ["train", "eval"])
        self.assertEqual(metadata["training"]["recipe"], "yieldbert_simpletransformers_0.34.4")
        self.assertEqual(predictor.checkpoint_sha256, sha256(output / "pytorch_model.bin"))
        model = BertForSequenceClassification.from_pretrained(output).eval()
        reactions = ["C.O>>CO", "C.N>>CN"]
        inputs = predictor.tokenizer(reactions, padding="max_length", truncation=True, max_length=8,
                                     return_tensors="pt")
        with torch.inference_mode():
            expected = model(**inputs).logits.numpy().reshape(-1).astype(np.float64) * np.sqrt(5000) + 50
        np.testing.assert_allclose(predictor.predict(reactions), expected, rtol=1e-6)
        calibrated = make_predictor("yieldbert", output, None, device="cpu", batch_size=2)
        self.assertEqual((calibrated.mean, calibrated.std), (predictor.mean, predictor.std))
        with self.assertRaisesRegex(ValueError, "silently discard"):
            calibrated.predict(["C X>>C"])
        with self.assertRaisesRegex(ValueError, "not BH yield-finetuned"):
            fit_predictor("yieldbert", output, train, device="cpu", batch_size=2,
                          output_dir=self.root / "must-not-train")
        with self.assertRaisesRegex(FileExistsError, "Training output exists"):
            fit_predictor("yieldbert", checkpoint, train, device="cpu", batch_size=2, output_dir=output)


if __name__ == "__main__":
    unittest.main()
