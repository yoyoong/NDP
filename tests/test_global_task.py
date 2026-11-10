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
    context_percentages,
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
                "data_root": str(self.root / "data"),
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
                "time_embedding_dim": 4,
                "condition_embedding_dims": {"ligand": 2},
            },
            "diffusion": {
                "steps": 4,
                "beta_start": 0.0001,
                "beta_end": 0.02,
                "schedule": "cosine",
            },
            "training": {"lr": 0.001, "mean_loss_weight": 1.0,
                         "validation_context_percentages": [0, 50], "validation_draws": 1,
                         "validation_samples": 2, "validation_sampling_steps": 2},
            "evaluation": {
                "device": "cpu",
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
        data = ReactionTaskDataModule(config, allow_legacy_features=True)
        data.setup()
        return data

    def build_model(self, data):
        config = data.config
        return NeuralDiffusionProcess(
            model_cfg=config["model"],
            diffusion_cfg=config["diffusion"],
            training_cfg=config["training"],
            vocab_sizes=data.vocab_sizes,
            categorical_names=["ligand"],
            continuous_dim=data.continuous_dim,
            rxnfp_dim=4,
            feature_metadata=data.feature_metadata,
            context_ratios=[p / 100 for p in context_percentages(config)],
            min_context=config["data"]["min_context"],
            evaluation_cfg={key: config["evaluation"][key] for key in ("finetune", "finetune_steps", "finetune_lr")
                            if key in config["evaluation"]},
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

    def test_reaxys_random_and_reaction_context_defaults(self):
        for method, expected in (("random", False), ("reaction", False)):
            config = {"data": {"dataset": "reaxys", "split_method": method}}
            self.assertEqual(resolve_dataset_config(config)["data"]["use_context"], expected)
        config["data"].update(split_method="random", use_context=False)
        self.assertFalse(resolve_dataset_config(config)["data"]["use_context"])

    def test_random_ignores_context_settings_even_if_enabled_or_missing(self):
        for percentages in (None, [], [25, 50], ["ignored"]):
            with self.subTest(percentages=percentages):
                config = {
                    "data": {"dataset": "ahneman", "split_method": "random",
                             "use_context": True, "min_context": 3},
                    "training": {},
                }
                if percentages is not None:
                    config["data"]["context_percentages"] = percentages
                    config["training"]["validation_context_percentages"] = percentages
                resolved = resolve_dataset_config(config)
                self.assertFalse(resolved["data"]["use_context"])
                self.assertEqual(resolved["data"]["min_context"], 0)
                self.assertEqual(resolved["data"]["context_percentages"], [0])
                self.assertEqual(resolved["training"]["validation_context_percentages"], [0])
                self.assertEqual(context_percentages(config), [0])
                self.assertEqual(context_percentages(resolved), [0])

    def test_random_disables_finetune_regardless_of_config(self):
        for method in ("random", "substrate"):
            for requested in (None, False, True):
                with self.subTest(method=method, requested=requested):
                    config = {"data": {"dataset": "ahneman", "split_method": method}}
                    if requested is not None:
                        config["evaluation"] = {"finetune": requested}
                    resolved = resolve_dataset_config(config)
                    self.assertIs(resolved["evaluation"].get("finetune", False),
                                  False if method == "random" else bool(requested))

    def test_random_training_and_validation_never_encode_context(self):
        self.config["data"].update(use_context=True, min_context=3)
        self.config["evaluation"]["finetune"] = True
        data = self.build_data()
        model = self.build_model(data)
        task = data.tasks["train"][0]
        context, target = model._draw_context_target(len(task["y"]), task["y"].device)
        self.assertEqual(context.numel(), 0)
        self.assertEqual(target.numel(), len(task["y"]))
        self.assertEqual(model.validation_context_percentages, [0])
        self.assertIs(model.hparams["evaluation_cfg"]["finetune"], False)
        with patch.object(model.context_encoder, "forward", side_effect=AssertionError("must skip context")), patch.object(
            model, "log",
        ), patch("src.model.evaluate_task", wraps=evaluate.evaluate_task) as validation:
            loss = model.training_task_loss(task)["loss"]
            loss.backward()
            self.assertTrue(torch.isfinite(model.validation_step(data.tasks["val"], 0)))
        self.assertIs(validation.call_args.kwargs["finetune"], False)
        self.assertTrue(all(p.grad is None for p in model.context_encoder.parameters()))

    def test_joint_loss_trains_context_encoder(self):
        self.config["data"].update(split_method="substrate", min_task_size=1)
        data = self.build_data()
        model = self.build_model(data)
        output = model.training_task_loss(data.tasks['train'][0])
        self.assertTrue(torch.isfinite(output['loss']))
        output['loss'].backward()
        self.assertTrue(any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.context_encoder.parameters()
        ))

    def test_random_evaluation_ignores_checkpoint_contexts_and_scores_all_rows(self):
        data = self.build_data()
        model = self.build_model(data)
        pl, _, _ = lightning_imports()
        trainer = pl.Trainer(
            accelerator='cpu', devices=1, fast_dev_run=True, logger=False,
            enable_checkpointing=False, enable_progress_bar=False,
            enable_model_summary=False, default_root_dir=str(self.root),
        )
        trainer.fit(model, datamodule=data)
        checkpoint = self.root / 'best.ckpt'
        trainer.save_checkpoint(checkpoint)
        # Older checkpoints may still request nonzero validation contexts.
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload["hyper_parameters"]["training_cfg"]["validation_context_percentages"] = [0, 50]
        payload["hyper_parameters"]["evaluation_cfg"] = {"finetune": True}
        torch.save(payload, checkpoint)
        self.config["evaluation"].update(finetune=True, finetune_steps=3)
        config_file = self.root / 'config.yaml'
        config_file.write_text(yaml.safe_dump(self.config))
        console = io.StringIO()
        with patch('sys.argv', ['evaluate.py', '--config', str(config_file), '--checkpoint', str(checkpoint), '--cpu']), patch(
            "src.model.ContextEncoder.forward", side_effect=AssertionError("must skip context"),
        ), patch(
            "src.model.NeuralDiffusionProcess._adapt_conditioning", side_effect=AssertionError("must skip adaptation"),
        ), patch(
            "evaluate.evaluate_task", wraps=evaluate.evaluate_task,
        ) as evaluation, contextlib.redirect_stdout(console):
            evaluate.main()
        self.assertIs(evaluation.call_args.kwargs["finetune"], False)
        output = Path(self.config['paths']['output_dir'])
        predictions = pd.read_csv(output / 'predictions.csv')
        contexts = pd.read_csv(output / 'contexts.csv')
        metrics = pd.read_csv(output / 'metrics_by_task_context.csv')
        summary = pd.read_csv(output / 'metrics_summary.csv')
        metadata = json.loads((output / 'evaluation_metadata.json').read_text())
        self.assertEqual(metadata['checkpoint'], str(checkpoint.resolve()))
        self.assertIs(metadata['finetune'], False)
        self.assertIs(metadata['resolved_config']['evaluation']['finetune'], False)
        self.assertIn('finetune=False', console.getvalue())
        self.assertNotIn('Model-side output-head adaptation:', console.getvalue())
        self.assertEqual(metadata['validation_context_percentages'], [0])
        self.assertFalse(metadata['resolved_config']['data']['use_context'])
        self.assertTrue(metadata['fixed_targets'])
        self.assertAlmostEqual(metadata['average_r2'], summary.r2.mean())
        self.assertIn('Task: ' + GLOBAL_TASK_ID, console.getvalue())
        self.assertNotIn('Average R2 (all context levels)', console.getvalue())
        for _, row in summary.iterrows():
            group = predictions[(predictions.task_id == row.task_id)
                                & (predictions.context_percentage == row.context_percentage)]
            error = group.prediction_mean - group.true_yield
            variance = np.maximum(group.prediction_std ** 2, 1e-4)
            self.assertAlmostEqual(row.mae, np.abs(error).mean(), places=6)
            self.assertAlmostEqual(row.rmse, np.sqrt((error ** 2).mean()), places=6)
            self.assertAlmostEqual(row.gaussian_nll,
                                   (0.5 * (np.log(2 * np.pi * variance) + error ** 2 / variance)).mean(), places=3)
            self.assertAlmostEqual(row.r2,
                                   1 - np.sum(error ** 2) / np.sum((group.true_yield - group.true_yield.mean()) ** 2))
            self.assertEqual(row.target_points, len(group))
        self.assertEqual(set(predictions.task_id), {GLOBAL_TASK_ID})
        self.assertEqual(set(metrics.context_percentage), {0})
        self.assertEqual(set(metrics.context_size), {0})
        self.assertEqual(len(metrics), 2)
        self.assertTrue(contexts.empty)
        test_rows = set(data.tasks['test'][0]['row_id'].tolist())
        self.assertTrue((metrics.target_points == len(test_rows)).all())
        repeat_targets = []
        for repeat in range(2):
            observed = set(contexts.loc[contexts.context_repeat == repeat, 'row_id'])
            repeat_targets.append(test_rows - observed)
        for _, frame in predictions.groupby('context_percentage'):
            self.assertEqual(set(frame.row_id), set.union(*repeat_targets))
            for _, row in frame.iterrows():
                self.assertEqual(row.n_repeats, sum(row.row_id in targets for targets in repeat_targets))
        self.assertTrue((output / 'predicted_vs_true.png').exists())

    def test_repeat_aggregation_aligns_rows_and_scores_averaged_predictions(self):
        task = {'task_id': 'alpha', 'task_label': 'Alpha', 'row_id': torch.tensor([10, 11, 12, 13]),
                'condition_labels': ['a', 'b', 'c', 'd']}
        truth = np.array([0., 0.4, 0.6, 1.])
        rows = [
            {'context_percentage': 25., 'context_size': 1, 'target_indices': torch.tensor([0, 1, 2]),
             'truth': truth[[0, 1, 2]], 'samples': np.array([[0., 0.1, 0.3], [0., 0.3, 0.5]]),
             'base_mean': np.array([0., 0.2, 0.4])},
            # Reverse the target order and change its membership between repeats.
            {'context_percentage': 25., 'context_size': 1, 'target_indices': torch.tensor([3, 2, 1]),
             'truth': truth[[3, 2, 1]], 'samples': np.array([[1., 0.7, 0.5], [1., 0.9, 0.7]]),
             'base_mean': np.array([1., 0.8, 0.6])},
        ]
        predictions, summary = evaluate._aggregate_task_predictions(task, rows, .95, 1e-4)
        frame = pd.DataFrame(predictions)
        np.testing.assert_allclose(frame.prediction_mean, truth)
        self.assertEqual(frame.n_repeats.tolist(), [1, 2, 2, 1])
        self.assertAlmostEqual(summary[0]['r2'], 1.)
        self.assertAlmostEqual(summary[0]['base_r2'], 1.)
        self.assertEqual(summary[0]['target_points'], 4)
        self.assertEqual(summary[0]['context_repeats'], 2)
        pooled = np.array([.1, .3, .5, .7])
        self.assertAlmostEqual(frame.prediction_std.iloc[1], pooled.std())
        np.testing.assert_allclose(frame[['lower', 'upper']].iloc[1], np.quantile(pooled, [.025, .975]))
        # A second task sharing row IDs must retain its own score and identity.
        other_task = {**task, 'task_id': 'beta', 'task_label': 'Beta'}
        other_rows = [{**row, 'samples': row['samples'] * .5} for row in rows]
        _, other_summary = evaluate._aggregate_task_predictions(other_task, other_rows, .95, 1e-4)
        self.assertEqual(other_summary[0]['task_id'], 'beta')
        self.assertLess(other_summary[0]['r2'], summary[0]['r2'])

    @patch("src.features.rxnfp_features.generate_rxnfp", side_effect=lambda reactions, settings: torch.zeros(len(reactions), 4))
    def test_legacy_epsilon_checkpoint_transfer_preserves_mean_and_resets_head(self, generate):
        self.build_data()
        data = ReactionTaskDataModule(self.config)
        data.setup()
        source = self.build_model(data).eval()
        pl, _, _ = lightning_imports()
        source_path = self.root / 'source.ckpt'
        torch.save({'state_dict': source.state_dict(), 'hyper_parameters': dict(source.hparams),
                    'pytorch-lightning_version': pl.__version__}, source_path)
        self.config['diffusion']['prediction_type'] = 'v'
        self.config['model']['context_y_scale'] = 64.0
        config_path = self.root / 'new.yaml'
        config_path.write_text(yaml.safe_dump(self.config))
        argv = ['train.py', '--config', str(config_path), '--stage', 'residual',
                '--init-checkpoint', str(source_path), '--max-epochs', '1', '--run-name', 'transfer',
                '--cpu', '--no-wandb']
        with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
            train.main()
        target = NeuralDiffusionProcess.load_from_checkpoint(str(self.root / 'best-transfer.ckpt')).eval()
        self.assertEqual(target.diffusion.prediction_type, 'v')
        self.assertEqual(target.context_encoder.y_scale, 64.0)
        context, query = torch.arange(3), torch.arange(3, 18)
        torch.testing.assert_close(source.predict_task_mean(data.tasks['train'][0], context, query),
                                   target.predict_task_mean(data.tasks['train'][0], context, query),
                                   atol=1e-6, rtol=1e-5)

    @patch("src.features.rxnfp_features.generate_rxnfp", side_effect=lambda reactions, settings: torch.zeros(len(reactions), 4))
    def test_mean_then_residual_cli_freezes_the_complete_base_predictor(self, generate):
        self.build_data()
        self.config['training'].update(max_epochs=1, patience=2)
        config_file = self.root / 'config.yaml'
        config_file.write_text(yaml.safe_dump(self.config))
        checkpoint_dir = self.root / 'checkpoints'
        selected = {}
        for stage in ('mean', 'residual'):
            argv = ['train.py', '--config', str(config_file), '--stage', stage,
                    '--checkpoint-dir', str(checkpoint_dir), '--max-epochs', '1', '--cpu', '--no-wandb']
            if stage == 'residual':
                argv.extend(['--init-checkpoint', selected['mean']['evaluation']['checkpoint']])
            with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            config_name = 'config.yaml' if stage == 'mean' else 'config-v1.yaml'
            selected[stage] = yaml.safe_load((checkpoint_dir / config_name).read_text())
        mean = NeuralDiffusionProcess.load_from_checkpoint(selected['mean']['evaluation']['checkpoint'])
        residual = NeuralDiffusionProcess.load_from_checkpoint(selected['residual']['evaluation']['checkpoint'])
        self.assertEqual(residual.training_stage, 'residual')
        self.assertTrue((checkpoint_dir / 'last-v1.ckpt').exists())
        self.assertTrue(all(f.is_file() for f in checkpoint_dir.iterdir()))
        for name in ('condition_encoder', 'context_encoder', 'mean_predictor'):
            for key, value in getattr(mean, name).state_dict().items():
                torch.testing.assert_close(getattr(residual, name).state_dict()[key], value, atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(value, residual.denoiser.state_dict()[key])
                            for key, value in mean.denoiser.state_dict().items()))
        self.assertEqual(selected['residual']['training']['stage'], 'residual')
        self.assertFalse(selected['residual']['logging']['wandb']['enabled'])
        # The saved stage config also supports ordinary Lightning optimizer resume.
        argv = ['train.py', '--config', str(checkpoint_dir / 'config-v1.yaml'), '--resume',
                '--max-epochs', '2', '--cpu', '--no-wandb']
        with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
            train.main()
        last = torch.load(checkpoint_dir / 'last-v1.ckpt', weights_only=False)
        self.assertEqual(last['global_step'], 2)


if __name__ == '__main__':
    unittest.main()
