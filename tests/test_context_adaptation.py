from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.attention import ConditionalMeanPredictor
from src.model import NeuralDiffusionProcess
from src.utils import lightning_imports


class ContextAdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(52)
        self.task = {"task_id": "new-substrate", "rxnfp": torch.randn(4),
                     "categorical": {"ligand": torch.tensor([0, 1, 2, 1, 0, 2])},
                     "continuous": torch.randn(6, 1),
                     "y": torch.tensor([[0.2], [0.35], [0.6], [0.8], [0.4], [0.55]])}
        self.context = torch.tensor([0, 2, 3])
        self.target = torch.tensor([1, 4, 5])

    def model(self, center=False, stage="mean"):
        return NeuralDiffusionProcess(
            model_cfg={"hidden_dim": 8, "num_heads": 2, "context_layers": 1,
                       "target_layers": 1, "mean_layers": 1, "dropout": 0.0,
                       "time_embedding_dim": 4, "condition_embedding_dims": {"ligand": 2},
                       "mean_mode": "context_residual", "mean_target_self_attention": False},
            diffusion_cfg={"steps": 4, "schedule": "cosine", "beta_start": 0.0001,
                           "beta_end": 0.02, "prediction_type": "v", "residual_scale": 0.1,
                           "center_yields": center, "inpaint_context": True},
            training_cfg={"lr": 0.001, "stage": stage, "mean_loss_weight": 1.0,
                          "diffusion_loss_weight": 1.0, "mean_loss_on_unobserved": True,
                          "validation_context_percentages": [0, 20, 50]},
            vocab_sizes={"ligand": 3}, categorical_names=["ligand"], continuous_dim=1,
            rxnfp_dim=4, context_ratios=[0.0, 0.5], min_context=0, include_context_in_target=True,
        )

    def test_constant_label_shift_has_exact_shrunk_response(self):
        model = self.model().eval()
        x = model._encode_task_x(self.task)
        c, t = x[self.context][None], x[self.target][None]
        y = self.task["y"][self.context][None]
        first = model.mean_predictor(t, None, c, y)
        second = model.mean_predictor(t, None, c, y + 0.2)
        shrinkage = model.mean_predictor.residual_adapter.log_global_shrinkage.exp()
        expected = torch.full_like(first, (0.2 * len(self.context) / (len(self.context) + shrinkage)).item())
        torch.testing.assert_close(second - first, expected, atol=1e-6, rtol=1e-6)

    def test_pointwise_mean_is_independent_of_query_set_and_context_order(self):
        model = self.model().eval()
        all_predictions = model.predict_task_mean(self.task, self.context, torch.arange(6))
        for index in self.target:
            single = model.predict_task_mean(self.task, self.context.flip(0), index[None])
            torch.testing.assert_close(single, all_predictions[index][None], atol=1e-6, rtol=1e-6)

    def test_empty_context_equals_prior(self):
        model = self.model().eval()
        x = model._encode_task_x(self.task)[self.target][None]
        torch.testing.assert_close(model.mean_predictor(x, None), model.mean_predictor.prior(x))

    def test_local_attention_learns_from_heldout_error(self):
        model = self.model().train()
        loss = model.loss_for_indices(self.task, self.context, self.target, torch.tensor([1]))["loss"]
        loss.backward()
        metric_grad = model.mean_predictor.residual_adapter.metric.weight.grad
        self.assertIsNotNone(metric_grad)
        self.assertGreater(metric_grad.abs().sum().item(), 0)
        self.assertGreater(model.mean_predictor.residual_adapter.log_global_shrinkage.grad.abs().item(), 0)

    def test_mean_loss_excludes_observed_points_but_diffusion_keeps_them(self):
        model = self.model(stage="joint").eval()
        query = torch.arange(6)
        output = model.loss_for_indices(self.task, self.context, query, torch.tensor([2]))
        x = model._encode_task_x(self.task)
        predicted = model.mean_predictor(x[None], None, x[self.context][None], self.task["y"][self.context][None])
        expected = (predicted[:, self.target] - self.task["y"][self.target][None]).square().mean()
        torch.testing.assert_close(output["mean_loss"], expected)
        with patch.object(model.diffusion, "q_sample", wraps=model.diffusion.q_sample) as sample:
            model.loss_for_indices(self.task, self.context, query, torch.tensor([2]))
            self.assertEqual(sample.call_args.args[0].shape[1], len(query))

    def test_no_target_labels_or_parameter_updates_during_generation(self):
        model = self.model(stage="joint").eval()
        hidden = copy.deepcopy(self.task)
        hidden["y"][self.target] = float("nan")
        before = {name: value.clone() for name, value in model.state_dict().items()}
        torch.manual_seed(7)
        first = model.sample_task(self.task, self.context, self.target, 3, 4)
        torch.manual_seed(7)
        second = model.sample_task(hidden, self.context, self.target, 3, 4)
        self.assertTrue(torch.isfinite(second).all())
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        self.assertFalse(first.requires_grad)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_diffusion_uses_adapted_mean_and_does_not_train_its_head(self):
        for center in (False, True):
            model = self.model(center=center, stage="joint").eval()
            prediction = model.predict_task_mean(self.task, self.context, self.target)
            with patch.object(model.diffusion, "sample", return_value=torch.zeros(2, 6, 1)):
                draws = model.sample_task(self.task, self.context, self.target, 2, 4)
            torch.testing.assert_close(draws, prediction.expand(2, -1))
            output = model.loss_for_indices(self.task, self.context, self.target, torch.tensor([2]))
            output["diffusion_loss"].backward()
            self.assertTrue(all(parameter.grad is None for parameter in model.mean_predictor.parameters()))

    def test_task_augmentation_is_training_only_and_preserves_original(self):
        model = self.model()
        model.task_shift_std, model.task_scale_std = 0.1, 0.2
        original = self.task["y"].clone()
        with patch("src.model.torch.randn", side_effect=[torch.tensor(0.5), torch.tensor(0.0)]):
            augmented = model._augment_training_task(self.task)
        torch.testing.assert_close(augmented["y"], original + 0.05)
        torch.testing.assert_close(self.task["y"], original)
        first = model.eval().validation_task_loss(self.task, 0)
        second = model.validation_task_loss(self.task, 0)
        torch.testing.assert_close(first["loss"], second["loss"])
        model.set_training_stage("residual")
        self.assertIs(model._augment_training_task(self.task), self.task)

    def test_new_checkpoint_roundtrip_and_fixed_target_validation(self):
        model = self.model().eval()
        first = model.validation_mean_metrics(self.task)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.ckpt"
            pl, _, _ = lightning_imports()
            torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                        "pytorch-lightning_version": pl.__version__}, path)
            restored = NeuralDiffusionProcess.load_from_checkpoint(path).eval()
            second = restored.validation_mean_metrics(self.task)
        for key in first:
            torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)

    def test_residual_mean_rejects_set_dependent_prior(self):
        with self.assertRaisesRegex(ValueError, "pointwise"):
            ConditionalMeanPredictor(4, 8, 2, 1, 0, mode="context_residual")

    def test_residual_stage_trains_context_encoder_unused_by_mean_stage(self):
        model = self.model(stage="residual").train()
        self.assertTrue(model.context_encoder.training)
        self.assertTrue(all(p.requires_grad for p in model.context_encoder.parameters()))
        self.assertFalse(model.mean_predictor.training)
        self.assertTrue(all(not p.requires_grad for p in model.mean_predictor.parameters()))
        model.training_task_loss(self.task)["loss"].backward()
        # Force a nonempty context to exercise the conditioning encoder path.
        model.loss_for_indices(self.task, self.context, self.target, torch.tensor([2]))["loss"].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.context_encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
