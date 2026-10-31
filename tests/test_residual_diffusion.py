from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn

import evaluate
from src.diffusion import GaussianDiffusion, extract
from src.model import NeuralDiffusionProcess


class ConstantMean(nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))

    def forward(self, x, context):
        return self.value.expand(x.shape[0], x.shape[1], 1)


class ResidualDiffusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.task = {
            "task_id": "arbitrary-task-name",
            "rxnfp": torch.randn(4),
            "categorical": {"ligand": torch.tensor([0, 1, 2, 1, 0])},
            "continuous": torch.randn(5, 1),
            "y": torch.tensor([[0.1], [0.3], [0.5], [0.7], [0.9]]),
        }
        self.context = torch.tensor([0, 2])
        self.target = torch.tensor([1, 3, 4])

    def model(self, stage="joint", center=False, inpaint=False, include=True, prediction_type="epsilon", residual_scale=1.0):
        return NeuralDiffusionProcess(
            model_cfg={
                "hidden_dim": 8, "num_heads": 2, "context_layers": 1,
                "target_layers": 1, "mean_layers": 1, "dropout": 0.2,
                "time_embedding_dim": 4, "condition_embedding_dims": {"ligand": 2},
            },
            diffusion_cfg={
                "steps": 4, "beta_start": 0.0001, "beta_end": 0.02,
                "schedule": "cosine", "center_yields": center,
                "inpaint_context": inpaint, "clip_denoised": True,
                "prediction_type": prediction_type,
                "residual_scale": residual_scale,
                # Legacy configuration must not reintroduce sample recentering.
                "recenter_samples_to_mean": True,
            },
            training_cfg={
                "lr": 0.001, "stage": stage,
                "mean_loss_weight": 2.0, "diffusion_loss_weight": 3.0,
            },
            vocab_sizes={"ligand": 3}, categorical_names=["ligand"],
            continuous_dim=1, rxnfp_dim=4, context_ratios=[0.0, 0.4],
            min_context=0, include_context_in_target=include,
        )

    def test_training_diffuses_detached_residual_and_conditions_on_mean(self):
        for centered in (False, True):
            with self.subTest(centered=centered):
                model = self.model(center=centered).eval()
                model.mean_predictor = ConstantMean(0.25)
                time = torch.tensor([2])
                noise = torch.randn(1, 3, 1)
                expected = model._to_diffusion_y(self.task["y"][self.target]).unsqueeze(0) - 0.25
                with patch.object(model.diffusion, "q_sample", wraps=model.diffusion.q_sample) as q, patch.object(
                    model.denoiser, "forward", wraps=model.denoiser.forward,
                ) as denoiser:
                    losses = model.loss_for_indices(self.task, self.context, self.target, time, noise)
                torch.testing.assert_close(q.call_args.args[0], expected)
                noisy, _, _, context, base_mean = denoiser.call_args.args
                expected_noisy, _ = model.diffusion.q_sample(expected, time, noise)
                torch.testing.assert_close(noisy, expected_noisy)
                torch.testing.assert_close(base_mean, torch.full_like(expected, 0.25))
                self.assertFalse(base_mean.requires_grad)
                self.assertEqual(context.shape[1], len(self.context))
                torch.testing.assert_close(losses["loss"], 2 * losses["mean_loss"] + 3 * losses["diffusion_loss"])
                losses["diffusion_loss"].backward()
                self.assertIsNone(model.mean_predictor.value.grad)
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.denoiser.parameters()))

    def test_training_stages_freeze_parameters_and_dropout(self):
        for stage in ("mean", "residual", "joint"):
            with self.subTest(stage=stage):
                model = self.model(stage=stage).train()
                frozen_modules = (model.denoiser,) if stage == "mean" else (
                    (model.condition_encoder, model.context_encoder, model.mean_predictor)
                    if stage == "residual" else ()
                )
                for module in frozen_modules:
                    self.assertFalse(module.training)
                    self.assertTrue(all(not p.requires_grad for p in module.parameters()))
                losses = model.loss_for_indices(self.task, self.context, self.target, torch.tensor([1]))
                self.assertEqual(set(losses), {"loss", "mean_loss", "diffusion_loss"})
                losses["loss"].backward()
                for module in frozen_modules:
                    self.assertTrue(all(p.grad is None for p in module.parameters()))
                active = model.mean_predictor if stage == "mean" else model.denoiser
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in active.parameters()))
                if stage == "mean":
                    self.assertEqual(losses["diffusion_loss"].item(), 0.0)
                optimizer = model.configure_optimizers()
                self.assertTrue(all(p.requires_grad for group in optimizer.param_groups for p in group["params"]))

    def test_zero_context_ratio_overrides_minimum_context(self):
        model = self.model()
        model.context_ratios = [0.0]
        model.min_context = 3
        context, targets = model._draw_context_target(5, torch.device("cpu"))
        self.assertEqual(context.numel(), 0)
        self.assertEqual(targets.numel(), 5)

    def test_v_parameterization_reconstructs_clean_residual_and_noise(self):
        diffusion = GaussianDiffusion(steps=100, schedule="cosine", prediction_type="v", clip_denoised=False)
        clean, noise = torch.randn(3, 5, 1), torch.randn(3, 5, 1)
        times = torch.tensor([0, 50, 99])
        noisy, _ = diffusion.q_sample(clean, times, noise)
        velocity = diffusion.training_target(clean, noise, times)
        recovered, epsilon = diffusion.model_predictions(noisy, times, velocity)
        torch.testing.assert_close(recovered, clean)
        torch.testing.assert_close(epsilon, noise)

    def test_v_does_not_amplify_terminal_prediction_error(self):
        clean, noise = torch.zeros(1, 5, 1), torch.randn(1, 5, 1)
        time = torch.tensor([99])
        errors = {}
        for parameterization in ("epsilon", "v"):
            diffusion = GaussianDiffusion(steps=100, schedule="cosine", prediction_type=parameterization)
            noisy, _ = diffusion.q_sample(clean, time, noise)
            imperfect = diffusion.training_target(clean, noise, time) + 0.1
            recovered, _ = diffusion.model_predictions(noisy, time, imperfect)
            errors[parameterization] = (recovered - clean).abs().mean().item()
        self.assertGreater(errors["epsilon"], 200)
        self.assertLessEqual(errors["v"], 0.101)

    def test_v_training_uses_velocity_target(self):
        model = self.model(prediction_type="v").eval()
        noise = torch.randn(1, 3, 1)
        time = torch.tensor([99 % model.diffusion.steps])
        with patch.object(model.diffusion, "training_target", wraps=model.diffusion.training_target) as target, patch.object(
            model.denoiser, "forward", wraps=model.denoiser.forward,
        ) as denoiser:
            losses = model.loss_for_indices(self.task, self.context, self.target, time, noise)
        residual = target.call_args.args[0]
        expected = model.diffusion.training_target(residual, noise, time)
        # Reconstruct the same eval-mode output without drawing fresh noise.
        prediction = model.denoiser(*denoiser.call_args.args)
        torch.testing.assert_close(losses["diffusion_loss"], (prediction - expected).square().mean())

    def test_v_sampling_with_imperfect_predictions_remains_unclipped(self):
        diffusion = GaussianDiffusion(steps=100, schedule="cosine", prediction_type="v", clip_denoised=False)
        desired = torch.tensor([[[-2.0], [2.5]]])

        def imperfect(noisy, time):
            alpha = extract(diffusion.alpha_bars, time, noisy)
            return (alpha.sqrt() * noisy - desired) / (1.0 - alpha).sqrt() + 0.01

        for eta in (0.0, 1.0):
            result = diffusion.sample(imperfect, desired.shape, torch.device("cpu"), eta=eta)
            torch.testing.assert_close(result, desired, atol=0.0003, rtol=0)

    def test_validation_sample_metrics_are_repeatable_and_restore_rng(self):
        model = self.model(prediction_type="v").eval()
        model.validation_samples = 3
        before = torch.random.get_rng_state().clone()
        first = model.validation_sample_metrics(self.task)
        torch.testing.assert_close(torch.random.get_rng_state(), before)
        second = model.validation_sample_metrics(self.task)
        for key in first:
            torch.testing.assert_close(first[key], second[key])

    def test_residual_scale_is_consistent_in_training_sampling_and_inpainting(self):
        model = self.model(inpaint=True, prediction_type="v", residual_scale=0.1).eval()
        model.mean_predictor = ConstantMean(0.4)
        with patch.object(model.diffusion, "q_sample", wraps=model.diffusion.q_sample) as q:
            model.loss_for_indices(self.task, self.context, self.target, torch.tensor([2]))
        expected = (self.task["y"][self.target].unsqueeze(0) - 0.4) / 0.1
        torch.testing.assert_close(q.call_args.args[0], expected)

        def sample(**kwargs):
            expected_context = (self.task["y"][self.context] - 0.4) / 0.1
            torch.testing.assert_close(kwargs["known_y0"][0, :2], expected_context)
            return torch.full(kwargs["shape"], 0.2)

        with patch.object(model.diffusion, "sample", side_effect=sample):
            draws = model.sample_task(self.task, self.context, self.target, 3, 4)
        torch.testing.assert_close(draws, torch.full((3, 3), 0.42))

    def test_sampling_adds_residual_without_recentering_and_inpaints_residual(self):
        for centered in (False, True):
            for inpaint in (False, True):
                with self.subTest(centered=centered, inpaint=inpaint):
                    model = self.model(center=centered, inpaint=inpaint).eval()
                    model.mean_predictor = ConstantMean(0.4)
                    residual_draws = torch.tensor([-0.2, 0.1, 0.3]).reshape(3, 1, 1)

                    def sample(**kwargs):
                        self.assertFalse(model.diffusion.clip_denoised)
                        shape = kwargs["shape"]
                        noisy = torch.zeros(shape)
                        with patch.object(model.denoiser, "forward", wraps=model.denoiser.forward) as denoiser:
                            kwargs["denoise_fn"](noisy, torch.zeros(3, dtype=torch.long))
                        torch.testing.assert_close(denoiser.call_args.args[4], torch.full(shape, 0.4))
                        if inpaint:
                            expected_context = model._to_diffusion_y(self.task["y"][self.context]) - 0.4
                            torch.testing.assert_close(kwargs["known_y0"][0, :2], expected_context)
                            self.assertTrue(kwargs["known_mask"][:, :2].all())
                            self.assertFalse(kwargs["known_mask"][:, 2:].any())
                        return residual_draws.expand(shape)

                    with patch.object(model.diffusion, "sample", side_effect=sample), patch.object(
                        model.mean_predictor, "forward", wraps=model.mean_predictor.forward,
                    ) as mean:
                        samples = model.sample_task(self.task, self.context, self.target, 3, 2)
                    expected = model._from_diffusion_y(0.4 + residual_draws).expand(3, 3, 1).squeeze(-1)
                    torch.testing.assert_close(samples, expected)
                    self.assertEqual(mean.call_count, 1)

    def test_sampler_does_not_clip_negative_or_large_residuals(self):
        diffusion = GaussianDiffusion(steps=4, schedule="cosine", clip_denoised=False)
        desired = torch.tensor([[[-2.0], [2.5]]])

        def oracle(noisy, time):
            alpha_bar = extract(diffusion.alpha_bars, time, noisy)
            return (noisy - alpha_bar.sqrt() * desired) / (1.0 - alpha_bar).sqrt()

        for eta in (0.0, 1.0):
            result = diffusion.sample(oracle, desired.shape, torch.device("cpu"), sampling_steps=4, eta=eta)
            torch.testing.assert_close(result, desired, atol=1e-5, rtol=1e-5)

    def test_sampling_ignores_held_out_labels_for_all_task_modes(self):
        for inpaint, include in ((False, True), (True, True), (True, False)):
            for context in (self.context, torch.empty(0, dtype=torch.long)):
                with self.subTest(inpaint=inpaint, include=include, k=len(context)):
                    model = self.model(inpaint=inpaint, include=include).eval()
                    changed = copy.deepcopy(self.task)
                    changed["y"][self.target] = float("nan")
                    torch.manual_seed(17)
                    expected = model.sample_task(self.task, context, self.target, 2, 3)
                    torch.manual_seed(17)
                    actual = model.sample_task(changed, context, self.target, 2, 3)
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertTrue(((actual >= 0) & (actual <= 1)).all())
                    torch.testing.assert_close(actual, expected)

    def test_inpainting_deduplicates_context_already_in_target(self):
        model = self.model(inpaint=True).eval()
        targets = torch.arange(5)
        with patch.object(model.diffusion, "sample", wraps=model.diffusion.sample) as sample:
            values = model.sample_task(self.task, self.context, targets, 2, 3)
        self.assertEqual(sample.call_args.kwargs["shape"], (2, 5, 1))
        torch.testing.assert_close(values[:, self.context], self.task["y"][self.context, 0].expand(2, -1))

    def test_validation_is_reproducible_for_non_hexadecimal_task_id(self):
        model = self.model().eval()
        first = model.validation_task_loss(self.task, 0)
        torch.randn(100)
        second = model.validation_task_loss(self.task, 0)
        for key in first:
            torch.testing.assert_close(first[key], second[key])

    def test_optional_finetuning_restores_weights_and_generates_with_adapted_mean(self):
        model = self.model(stage="residual").eval()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        flags = [p.requires_grad for p in model.parameters()]
        with torch.no_grad(), evaluate._finetuned_model(model, self.task, self.context, n_steps=2):
            self.assertTrue(any(not torch.equal(value, before[key]) for key, value in model.state_dict().items()))
            draws = model.sample_task(self.task, self.context, self.target, 2, 2)
            self.assertEqual(draws.shape, (2, 3))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key])
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])


if __name__ == "__main__":
    unittest.main()
