from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

import evaluate
import train
from src.data import (
    GLOBAL_TASK_ID,
    GLOBAL_TASK_LABEL,
    SPLIT_NAMES,
    ReactionTaskDataModule,
    create_data_split,
    infer_reaction_cores,
    inspect_data,
    load_reaction_frame,
    resolve_dataset_config,
    split_cache_metadata,
)
from src.model import NeuralDiffusionProcess
from src.utils import lightning_imports


class GlobalTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        pd.DataFrame(
            {
                "source_row": range(30),
                "electrophile": [f"substrate_{i // 5}" for i in range(30)],
                "nucleophile": ["partner"] * 30,
                "reaction": ["C" * (i // 5 + 1) + ">>N" for i in range(30)],
                "task_core": ["C" * (i // 5 + 1) + ">>N" for i in range(30)],
                "ligand": [f"ligand_{i % 3}" for i in range(30)],
                "temperature": [20.0 + i for i in range(30)],
                "yield": [(i + 1) / 31.0 for i in range(30)],
            }
        ).to_csv(self.root / "raw.csv", index=False)
        self.config = {
            "seed": 42,
            "data": {
                "dataset": "buchwald_hartwig_ahneman",
                "processor": "synthetic",
                "split_method": "random",
                "split_ratios": [0.6, 0.2, 0.2],
                # Every structural task is smaller; random must retain all rows.
                "min_task_size": 50,
                "categorical_conditions": ["ligand"],
                "continuous_conditions": ["temperature"],
                "context_percentages": [25.0],
                "min_context": 0,
                "task_batch_size": 1,
            },
            "paths": {
                "raw_data": str(self.root / "raw.csv"),
                "embedding_caches": {
                    name: str(self.root / f"{name}.pt") for name in SPLIT_NAMES
                },
                "output_dir": str(self.root / "outputs"),
                "checkpoint_dir": str(self.root),
            },
            "rxnfp": {"embedding_dim": 4},
            "model": {
                "hidden_dim": 8,
                "num_heads": 2,
                "context_layers": 1,
                "target_layers": 1,
                "mean_layers": 1,
                "time_embedding_dim": 4,
                "condition_embedding_dims": {"ligand": 2},
            },
            "diffusion": {
                "steps": 4,
                "beta_start": 0.0001,
                "beta_end": 0.02,
                "schedule": "cosine",
                "inpaint_context": True,
            },
            "training": {"lr": 0.001, "mean_loss_weight": 1.0},
            "evaluation": {
                "device": "cpu",
                "context_percentages": [0.0, 50.0],
                "repeats": 2,
                "num_samples": 2,
                "sample_batch_size": 1,
                "sampling_steps": 2,
            },
        }

    def build_data(self):
        config = resolve_dataset_config(self.config)
        frame, _, _ = load_reaction_frame(config)
        assignment = create_data_split(frame, config)
        cores = infer_reaction_cores(frame)
        self.vectors = {
            task_id: torch.arange(4, dtype=torch.float32) + index
            for index, task_id in enumerate(sorted(cores))
        }
        for name in SPLIT_NAMES:
            task_ids = assignment.task_ids[name]
            torch.save(
                {
                    "version": 2,
                    "split": name,
                    **split_cache_metadata(config, frame, assignment),
                    "embedding_dim": 4,
                    "row_indices": assignment.row_indices[name],
                    "task_ids": task_ids,
                    "embeddings": {key: self.vectors[key] for key in task_ids},
                    "reaction_cores": {key: cores[key] for key in task_ids},
                },
                config["paths"]["embedding_caches"][name],
            )
        data = ReactionTaskDataModule(config)
        data.setup()
        return data

    def build_model(self, data):
        return NeuralDiffusionProcess(
            model_cfg=self.config["model"],
            diffusion_cfg=self.config["diffusion"],
            training_cfg=self.config["training"],
            vocab_sizes=data.vocab_sizes,
            categorical_names=["ligand"],
            continuous_dim=data.continuous_dim,
            rxnfp_dim=4,
            context_ratios=[0.25],
            min_context=0,
        )

    def test_random_pools_rows_and_preserves_aligned_features(self):
        # Both old flag values must be ignored, including after config resolution.
        for legacy_mode in (False, True):
            with self.subTest(legacy_mode=legacy_mode):
                self.config["data"]["pointwise_mode"] = legacy_mode
                self.config["data"]["row_batch_size"] = 2
                data = self.build_data()
                self.assertNotIn("pointwise_mode", data.config["data"])
                self.assertNotIn("row_batch_size", data.config["data"])
                self.assertEqual(len(data.frame), 30)
                self.assertEqual(data.summary()["tasks"], 1)
                self.assertEqual(inspect_data(data.config, True)["tasks"], 1)
                row_sets = []
                for name in SPLIT_NAMES:
                    self.assertEqual(len(data.tasks[name]), 1)
                    task = data.tasks[name][0]
                    self.assertEqual(task["task_id"], GLOBAL_TASK_ID)
                    self.assertEqual(task["task_label"], GLOBAL_TASK_LABEL)
                    self.assertEqual(task["rxnfp"].shape, (len(task["y"]), 4))
                    rows = data.frame.set_index("source_row").loc[task["row_id"].tolist()]
                    for index, (_, row) in enumerate(rows.iterrows()):
                        torch.testing.assert_close(task["rxnfp"][index], self.vectors[row["task_id"]])
                        self.assertAlmostEqual(task["y"][index, 0].item(), row["yield"], places=6)
                        self.assertEqual(task["categorical"]["ligand"][index].item(), data.vocabs["ligand"][row["ligand"]])
                    stats = data.continuous_stats["temperature"]
                    np.testing.assert_allclose(
                        task["continuous"][:, 0].numpy(),
                        (rows["temperature"] - stats["mean"]) / stats["std"],
                        rtol=1e-6, atol=3e-7,
                    )
                    row_sets.append(set(task["row_id"].tolist()))
                self.assertEqual(set.union(*row_sets), set(range(30)))
                self.assertEqual(sum(map(len, row_sets)), 30)
                batch = next(iter(data.train_dataloader()))
                self.assertIsInstance(batch, list)
                self.assertEqual(len(batch), 1)
                self.assertEqual(len(batch[0]["y"]), 18)

    def test_zero_validation_retains_train_subset_rule(self):
        self.config["data"]["split_ratios"] = [0.7, 0.0, 0.3]
        data = self.build_data()
        rows = {name: set(data.tasks[name][0]["row_id"].tolist()) for name in SPLIT_NAMES}
        self.assertEqual(len(rows["train"]), 21)
        self.assertTrue(rows["val"].issubset(rows["train"]))
        self.assertTrue(rows["train"].isdisjoint(rows["test"]))

    def test_substrate_tasks_still_use_disjoint_groups(self):
        self.config["data"].update(split_method="substrate", min_task_size=5)
        data = self.build_data()
        self.assertEqual(sum(len(tasks) for tasks in data.tasks.values()), 6)
        self.assertTrue(set(data.split["train"]).isdisjoint(data.split["test"]))
        for tasks in data.tasks.values():
            for task in tasks:
                self.assertEqual(task["rxnfp"].shape, (4,))
                self.assertEqual(len(task["y"]), 5)
        self.config["data"]["min_task_size"] = 6
        with self.assertRaisesRegex(ValueError, "No tasks"):
            load_reaction_frame(self.config)

    def test_reaxys_random_enables_context_by_default(self):
        for method, expected in (("random", True), ("reaction", False)):
            config = {"data": {"dataset": "reaxys", "split_method": method}}
            self.assertEqual(resolve_dataset_config(config)["data"]["use_context"], expected)
        config["data"].update(split_method="random", use_context=False)
        self.assertFalse(resolve_dataset_config(config)["data"]["use_context"])

    def test_joint_loss_trains_context_encoder_and_handles_no_mean_head(self):
        data = self.build_data()
        for weight in (1.0, 0.0):
            with self.subTest(mean_loss_weight=weight):
                self.config["training"]["mean_loss_weight"] = weight
                model = self.build_model(data)
                output = model.training_task_loss(data.tasks["train"][0])
                self.assertTrue(torch.isfinite(output["loss"]))
                output["loss"].backward()
                self.assertTrue(any(
                    parameter.grad is not None and parameter.grad.abs().sum() > 0
                    for parameter in model.context_encoder.parameters()
                ))
                validation = model.validation_task_loss(data.tasks["val"][0], 0)
                self.assertTrue(torch.isfinite(validation["loss"]))

    def test_train_checkpoint_and_fewshot_evaluation(self):
        data = self.build_data()
        model = self.build_model(data)
        pl, _, _ = lightning_imports()
        trainer = pl.Trainer(
            accelerator="cpu", devices=1, fast_dev_run=True, logger=False,
            enable_checkpointing=False, enable_progress_bar=False,
            enable_model_summary=False, default_root_dir=str(self.root),
        )
        trainer.fit(model, datamodule=data)
        checkpoint = self.root / "best.ckpt"
        trainer.save_checkpoint(checkpoint)
        config_file = self.root / "config.yaml"
        config_file.write_text(yaml.safe_dump(self.config))
        with patch("sys.argv", [
            "evaluate.py", "--config", str(config_file), "--checkpoint", str(checkpoint),
            "--cpu",
        ]), patch(
            "evaluate._sample_in_chunks", wraps=evaluate._sample_in_chunks
        ) as sample, contextlib.redirect_stdout(io.StringIO()):
            evaluate.main()
        self.assertEqual(sample.call_count, 4)
        for call in sample.call_args_list:
            task, context_indices, target_indices = call.args[1:4]
            context_set, target_set = set(context_indices.tolist()), set(target_indices.tolist())
            self.assertTrue(context_set.isdisjoint(target_set))
            self.assertEqual(context_set | target_set, set(range(len(task["y"]))))
        output = Path(self.config["paths"]["output_dir"])
        predictions = pd.read_csv(output / "predictions.csv")
        contexts = pd.read_csv(output / "contexts.csv")
        metrics = pd.read_csv(output / "metrics_by_task_context.csv")
        self.assertIn("base_prediction_mean", predictions)
        self.assertIn("sample_boundary_fraction", metrics)
        metadata = json.loads((output / "evaluation_metadata.json").read_text())
        self.assertEqual(metadata["checkpoint"], str(checkpoint.resolve()))
        self.assertFalse(metadata["finetune"])
        summary = pd.read_csv(output / "metrics_summary.csv")
        self.assertEqual(set(predictions["context_repeat"]), {0, 1})
        for _, row in metrics.iterrows():
            group = predictions[
                (predictions["context_repeat"] == row["context_repeat"])
                & (predictions["context_percentage"] == row["context_percentage"])
            ]
            error = group["prediction_mean"] - group["true_yield"]
            variance = np.maximum(group["prediction_std"] ** 2, 1e-4)
            self.assertAlmostEqual(row["mae"], np.abs(error).mean(), places=6)
            self.assertAlmostEqual(row["rmse"], np.sqrt((error ** 2).mean()), places=6)
            self.assertAlmostEqual(row["gaussian_nll"], (0.5 * (np.log(2 * np.pi * variance) + error ** 2 / variance)).mean(), places=3)
        for _, row in summary.iterrows():
            group = predictions[predictions["context_percentage"] == row["context_percentage"]]
            error = group["prediction_mean"] - group["true_yield"]
            self.assertAlmostEqual(row["rmse"], np.sqrt((error ** 2).mean()))
        self.assertEqual(set(predictions["task_id"]), {GLOBAL_TASK_ID})
        self.assertEqual(set(metrics["context_percentage"]), {0.0, 50.0})
        self.assertEqual(len(metrics), 4)
        self.assertEqual(set(contexts["context_size"]), {3})
        test_rows = set(data.tasks["test"][0]["row_id"].tolist())
        self.assertTrue(set(predictions["row_id"]).issubset(test_rows))
        for _, observed in contexts.groupby("context_repeat"):
            self.assertEqual(len(observed), 3)
            self.assertTrue(set(observed["row_id"]).issubset(test_rows))
        self.assertTrue((output / "predicted_vs_true.png").exists())

        fixed_output = self.root / "fixed_targets"
        with patch("sys.argv", [
            "evaluate.py", "--config", str(config_file), "--checkpoint", str(checkpoint),
            "--output-dir", str(fixed_output), "--fixed-targets", "--cpu",
        ]), contextlib.redirect_stdout(io.StringIO()):
            evaluate.main()
        fixed = pd.read_csv(fixed_output / "predictions.csv")
        observed = pd.read_csv(fixed_output / "contexts.csv")
        self.assertTrue(json.loads((fixed_output / "evaluation_metadata.json").read_text())["fixed_targets"])
        for repeat, frame in fixed.groupby("context_repeat"):
            row_sets = [set(group.row_id) for _, group in frame.groupby("context_percentage")]
            self.assertEqual(row_sets[0], row_sets[1])
            self.assertEqual(len(row_sets[0]), 3)
            self.assertTrue(row_sets[0].isdisjoint(observed.loc[observed.context_repeat == repeat, "row_id"]))

    def test_mean_then_residual_training_cli_and_checkpoint_freezing(self):
        self.build_data()
        self.config["training"].update(max_epochs=5, patience=2, validation_samples=2)
        config_file = self.root / "config.yaml"
        config_file.write_text(yaml.safe_dump(self.config))
        mean_dir = self.root / "mean"
        residual_dir = self.root / "residual"
        for stage, directory in (("mean", mean_dir), ("residual", residual_dir)):
            if stage == "residual":
                self.config["diffusion"]["prediction_type"] = "v"
                self.config["diffusion"]["residual_scale"] = 0.25
                config_file.write_text(yaml.safe_dump(self.config))
            argv = [
                "train.py", "--config", str(config_file), "--stage", stage,
                "--checkpoint-dir", str(directory), "--max-epochs", "1", "--cpu", "--no-wandb",
            ]
            if stage == "residual":
                argv.extend(["--init-checkpoint", str(mean_dir / "best.ckpt")])
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                train.main()
        mean = NeuralDiffusionProcess.load_from_checkpoint(str(mean_dir / "best.ckpt"))
        residual = NeuralDiffusionProcess.load_from_checkpoint(str(residual_dir / "best.ckpt"))
        self.assertEqual(residual.training_stage, "residual")
        self.assertEqual(residual.diffusion.prediction_type, "v")
        self.assertEqual(residual.residual_scale, 0.25)
        self.assertTrue((residual_dir / "last.ckpt").exists())
        for name in ("condition_encoder", "context_encoder", "mean_predictor"):
            for key, value in getattr(mean, name).state_dict().items():
                torch.testing.assert_close(getattr(residual, name).state_dict()[key], value, atol=0, rtol=0)
        self.assertTrue(any(
            not torch.equal(value, residual.denoiser.state_dict()[key])
            for key, value in mean.denoiser.state_dict().items()
        ))
        saved_config = yaml.safe_load((residual_dir / "config.yaml").read_text())
        self.assertEqual(saved_config["training"]["stage"], "residual")
        self.assertEqual(saved_config["training"]["max_epochs"], 1)
        self.assertFalse(saved_config["logging"]["wandb"]["enabled"])


if __name__ == "__main__":
    unittest.main()
