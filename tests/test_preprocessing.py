from __future__ import annotations

import contextlib
import copy
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

import evaluate
import train
from src.data import ReactionTaskDataModule, SPLIT_NAMES, resolve_dataset_config


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        pd.DataFrame({
            "source_row": range(30), "electrophile": [f"s{i // 5}" for i in range(30)],
            "nucleophile": ["partner"] * 30,
            "reaction": ["C" * (i // 5 + 1) + ">>N" for i in range(30)],
            "task_core": ["C" * (i // 5 + 1) + ">>N" for i in range(30)],
            "ligand": [f"ligand_{i % 3}" for i in range(30)],
            "temperature": np.arange(30) + 20, "yield": (np.arange(30) + 1) / 31,
        }).to_csv(self.root / "raw.csv", index=False)
        self.config = {
            "seed": 42,
            "data": {"dataset": "buchwald_hartwig_ahneman", "processor": "synthetic",
                     "split_method": "random", "split_ratios": [0.6, 0.2, 0.2], "min_task_size": 1,
                     "categorical_conditions": ["ligand"], "continuous_conditions": ["temperature"],
                     "context_percentages": [25], "min_context": 0, "task_batch_size": 1},
            "paths": {"raw_data": str(self.root / "raw.csv"), "data_root": str(self.root / "data"),
                      "output_root": str(self.root / "outputs"),
                      "checkpoint_root": str(self.root / "checkpoints")},
            "rxnfp": {"embedding_dim": 4, "model_name": "bert_ft", "force_cpu": True},
            "model": {"hidden_dim": 8, "num_heads": 2, "context_layers": 1, "target_layers": 1,
                      "time_embedding_dim": 4, "condition_embedding_dims": {"ligand": 2}},
            "diffusion": {"steps": 4, "schedule": "cosine", "beta_start": 0.0001, "beta_end": 0.02},
            "training": {"stage": "joint", "validation_draws": 1, "validation_samples": 2, "validation_sampling_steps": 2, "lr": 0.001, "max_epochs": 1, "patience": 1},
            "evaluation": {"device": "cpu", "context_percentages": [0, 50], "repeats": 1,
                           "num_samples": 2, "sampling_steps": 2},
        }

    @staticmethod
    def vectors(reactions, settings):
        return torch.tensor([[len(reaction), 0.1, 0.2, 0.3] for reaction in reactions], dtype=torch.float32)

    def setup_data(self, config=None, **kwargs):
        data = ReactionTaskDataModule(config or self.config, **kwargs)
        data.setup()
        return data

    def test_cold_start_then_warm_cache_keeps_artifacts_unchanged(self):
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors) as generate:
            data = self.setup_data()
            path = Path(data.config["paths"]["feature_bank"])
            timestamp = path.stat().st_mtime_ns
            self.setup_data()
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(timestamp, path.stat().st_mtime_ns)
        self.assertEqual(path.parent.parent, self.root / "data/buchwald_hartwig_ahneman/features")
        self.assertFalse(any((self.root / "data").rglob("*.csv")))
        self.assertNotIn("embedding_caches", data.config["paths"])

    def test_methods_coexist_and_reuse_structural_vectors(self):
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors) as generate:
            random_data = self.setup_data()
            old_path = Path(random_data.config["paths"]["feature_bank"])
            before = old_path.read_bytes()
            changed = copy.deepcopy(self.config)
            changed["data"]["split_method"] = "substrate"
            substrate_data = ReactionTaskDataModule(changed)
            substrate_data.setup()
            self.setup_data()
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(before, old_path.read_bytes())
        self.assertEqual(random_data.config["paths"]["feature_bank"], substrate_data.config["paths"]["feature_bank"])
        self.assertEqual(len(random_data.tasks["train"]), 1)
        self.assertGreater(len(substrate_data.tasks["train"]), 1)

    def test_ratio_seed_and_numeric_condition_changes_need_no_extraction(self):
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors) as generate:
            original = self.setup_data()
            changed = copy.deepcopy(self.config)
            changed["data"]["split_ratios"] = [0.5, 0.25, 0.25]
            changed["seed"] = 17
            refreshed = ReactionTaskDataModule(changed)
            refreshed.setup()
            frame = pd.read_csv(self.root / "raw.csv")
            frame.loc[0, "temperature"] = 999
            frame.to_csv(self.root / "raw.csv", index=False)
            final = ReactionTaskDataModule(changed)
            final.setup()
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(original.config["paths"]["feature_bank"], refreshed.config["paths"]["feature_bank"])
        self.assertNotEqual(original.tasks["train"][0]["row_id"].tolist(), refreshed.tasks["train"][0]["row_id"].tolist())
        self.assertEqual(final.frame.loc[final.frame.source_row == 0, "temperature"].item(), 999)
        payload = torch.load(final.config["paths"]["feature_bank"], weights_only=False)
        self.assertEqual(len(payload["row_keys"]), 30)
        self.assertTrue({"seed", "requested_ratios", "split", "task_ids", "row_indices"}.isdisjoint(payload))

    def test_training_needs_no_split_csv_exports(self):
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors) as generate:
            data = self.setup_data()
            ReactionTaskDataModule(self.config).setup()
        self.assertEqual(generate.call_count, 1)
        self.assertTrue(Path(data.config["paths"]["feature_bank"]).is_file())
        self.assertTrue(all(not Path(path).exists() for path in data.config["paths"]["split_csvs"].values()))

    def test_new_core_regenerates_only_one_vector_and_force_rebuilds_all(self):
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors) as generate:
            self.setup_data()
            frame = pd.read_csv(self.root / "raw.csv")
            frame.loc[frame.electrophile == "s0", ["reaction", "task_core"]] = "CCO>>N"
            frame.to_csv(self.root / "raw.csv", index=False)
            self.setup_data()
            self.assertEqual(len(generate.call_args.args[0]), 1)
            self.assertEqual(generate.call_count, 2)
            self.setup_data(rebuild_cache=True)
            self.assertEqual(len(generate.call_args.args[0]), 6)

    def test_changed_feature_model_invalidates_vectors(self):
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors) as generate:
            self.setup_data()
            changed = copy.deepcopy(self.config)
            changed["rxnfp"]["model_name"] = "bert_pretrained"
            self.setup_data(changed)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(len(generate.call_args.args[0]), 6)

    def test_concurrent_preparation_generates_once(self):
        def slow(reactions, settings):
            time.sleep(0.05)
            return self.vectors(reactions, settings)
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=slow) as generate:
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(lambda _: self.setup_data(), range(2)))
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(results[0].split, results[1].split)

    def test_fingerprint_inference_preserves_training_rng(self):
        module = ModuleType("rxnfp.transformer_fingerprints")

        def factory(**kwargs):
            random.random(), np.random.random(), torch.rand(1)
            return torch.nn.Linear(1, 1), None

        class Generator:
            def __init__(inner, model, tokenizer, **kwargs):
                inner.model = model

            def convert_batch(inner, reactions):
                self.assertFalse(inner.model.training)
                self.assertFalse(torch.is_grad_enabled())
                random.random(), np.random.random(), torch.rand(1)
                return self.vectors(reactions, {}).numpy()

        module.get_default_model_and_tokenizer = factory
        module.RXNBERTFingerprintGenerator = Generator
        before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())
        with patch.dict(sys.modules, {"rxnfp": ModuleType("rxnfp"), "rxnfp.transformer_fingerprints": module}):
            self.setup_data()
        self.assertEqual(random.getstate(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])
        torch.testing.assert_close(torch.random.get_rng_state(), before[2], atol=0, rtol=0)

    def test_training_and_evaluation_defaults_and_checkpoint_versions(self):
        path = self.root / "config.yaml"
        checkpoints = []
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors) as generate:
            cases = (("rxnfp", [0.6, 0.2, 0.2]), ("drfp", [0.5, 0.25, 0.25]))
            for version, (representation, ratios) in enumerate(cases):
                self.config["data"]["split_ratios"] = ratios
                self.config["data"]["representation"] = representation
                path.write_text(yaml.safe_dump(self.config))
                with patch("sys.argv", ["train.py", "--config", str(path), "--stage", "joint", "--cpu", "--no-wandb"]), contextlib.redirect_stdout(io.StringIO()):
                    train.main()
                resolved = resolve_dataset_config(self.config)
                config_name = "config-v1.yaml" if version else "config.yaml"
                selected = yaml.safe_load((Path(resolved["paths"]["checkpoint_dir"]) / config_name).read_text())
                checkpoint = Path(selected["evaluation"]["checkpoint"])
                self.assertEqual(selected["data"]["representation"], representation)
                self.assertEqual(checkpoint.parent, self.root / "checkpoints/buchwald_hartwig_ahneman/random")
                self.assertEqual(Path(selected["paths"]["output_dir"]), self.root / "outputs/buchwald_hartwig_ahneman/random")
                checkpoints.append(checkpoint)
                self.assertEqual(yaml.safe_load(checkpoint.with_suffix(".yaml").read_text())["data"]["split_ratios"], ratios)
            self.assertEqual(generate.call_count, 1)
        self.assertNotEqual(checkpoints[0], checkpoints[1])
        self.assertEqual(yaml.safe_load(checkpoints[0].with_suffix(".yaml").read_text())["data"]["split_ratios"], [0.6, 0.2, 0.2])
        # Random overrides finetune, while preserving the other inference settings.
        evaluation_config = yaml.safe_load(checkpoints[1].with_suffix('.yaml').read_text())
        evaluation_config['evaluation'].update(finetune=True, finetune_steps=3, finetune_lr=0.002)
        path.write_text(yaml.safe_dump(evaluation_config))
        with patch("sys.argv", ["evaluate.py", "--config", str(path), "--cpu"]), contextlib.redirect_stdout(io.StringIO()):
            evaluate.main()
        output = self.root / "outputs/buchwald_hartwig_ahneman/random"
        self.assertFalse(list(output.glob('training_curves*.csv')))
        self.assertFalse(list(output.glob('training_result*.json')))
        self.assertTrue((output / "metrics_summary.csv").exists())
        self.assertTrue((output / "predicted_vs_true.png").exists())
        self.assertTrue(all(f.is_file() for f in output.iterdir()))
        metadata = json.loads((output / "evaluation_metadata.json").read_text())
        self.assertEqual(metadata["checkpoint"], str(checkpoints[1]))
        self.assertIs(metadata['finetune'], False)
        self.assertIs(metadata['resolved_config']['evaluation']['finetune'], False)
        self.assertEqual(metadata['finetune_steps'], 3)
        self.assertEqual(metadata['finetune_lr'], 0.002)

    def test_mean_checkpoint_evaluates_without_diffusion(self):
        self.config["data"].update(split_method="substrate", split_ratios=[0.5, 0.2, 0.3])
        self.config["evaluation"]["repeats"] = 2
        self.config["training"].update(stage="mean", validation_context_percentages=[0, 25])
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.config))
        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors), patch(
            "sys.argv", ["train.py", "--config", str(path), "--cpu", "--no-wandb"],
        ), contextlib.redirect_stdout(io.StringIO()):
            train.main()
        resolved = resolve_dataset_config(self.config)
        saved_config = yaml.safe_load((Path(resolved["paths"]["checkpoint_dir"]) / "config.yaml").read_text())
        output = Path(resolved["paths"]["output_dir"])
        for finetune in (False, True):
            with self.subTest(finetune=finetune):
                saved_config["evaluation"].update(finetune=finetune, finetune_steps=3)
                path.write_text(yaml.safe_dump(saved_config))
                with patch("src.model.NeuralDiffusionProcess.sample_task", side_effect=AssertionError("must skip diffusion")), patch(
                    "sys.argv", ["evaluate.py", "--config", str(path), "--cpu"],
                ), contextlib.redirect_stdout(io.StringIO()):
                    evaluate.main()
                metadata = json.loads((output / "evaluation_metadata.json").read_text())
                self.assertEqual(metadata["training_stage"], "mean")
                self.assertEqual(metadata["prediction_mode"], "mean_only")
                self.assertFalse(metadata["predictive_uncertainty"])
                self.assertEqual(metadata["finetune"], finetune)
                self.assertEqual(metadata["num_samples"], 1)
                self.assertEqual(metadata["sampling_steps"], 0)
                scores = pd.read_csv(output / "metrics_by_task_context.csv")
                self.assertTrue(np.isfinite(scores[["r2", "mae", "rmse"]]).all().all())
                self.assertTrue((scores.context_size > 0).any())
                np.testing.assert_array_equal(scores.r2, scores.base_r2)
                predictions = pd.read_csv(output / "predictions.csv")
                np.testing.assert_array_equal(predictions.prediction_mean, predictions.base_prediction_mean)
                self.assertTrue((predictions.prediction_std >= 0).all())
                self.assertTrue((predictions.n_repeats.between(1, 2)).all())
                summary = pd.read_csv(output / "metrics_summary.csv")
                self.assertEqual(summary.task_id.nunique(), 2)
                self.assertEqual(len(summary), 4)
                self.assertFalse(summary.duplicated(["task_id", "context_percentage"]).any())
                self.assertTrue((output / "predicted_vs_true.png").exists())

    def test_last_checkpoint_contains_final_weights_when_validation_worsens(self):
        self.config["training"].update(max_epochs=2, check_val_every_n_epoch=1)
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump(self.config))

        def worsening_validation(model, batch, batch_idx):
            score = torch.tensor(-float(model.current_epoch), device=model.device)
            model.log("val/r2", score, on_step=False, on_epoch=True, batch_size=len(batch))
            return score

        with patch("src.features.rxnfp_features.generate_rxnfp", side_effect=self.vectors), patch(
            "src.model.NeuralDiffusionProcess.validation_step", new=worsening_validation,
        ), patch("sys.argv", ["train.py", "--config", str(config_path), "--cpu", "--no-wandb"]), contextlib.redirect_stdout(io.StringIO()):
            train.main()
        directory = Path(resolve_dataset_config(self.config)["paths"]["checkpoint_dir"])
        best = torch.load(directory / "best.ckpt", weights_only=False)
        last = torch.load(directory / "last.ckpt", weights_only=False)
        self.assertEqual(best["global_step"], 1)
        self.assertEqual(last["global_step"], 2)



if __name__ == "__main__":
    unittest.main()
