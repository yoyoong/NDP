from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from src.diffusion import GaussianDiffusion
from src.evaluation import DEFAULT_CONTEXT_PERCENTAGES, evaluate_task
from src.model import NeuralDiffusionProcess


class ResidualDiffusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.task = {
            'task_id': 'synthetic_task', 'task_label': 'test', 'row_id': torch.arange(80),
            'rxnfp': torch.randn(4), 'categorical': {'ligand': torch.arange(80) % 3},
            'continuous': torch.linspace(-1, 1, 80).unsqueeze(-1),
            'y': torch.linspace(0.05, 0.95, 80).unsqueeze(-1),
            'condition_labels': [str(i) for i in range(80)],
        }
        self.context, self.target = torch.tensor([0, 20, 40]), torch.tensor([5, 25, 45, 65])

    def model(self, stage='joint', prediction_type='epsilon', task_shift_std=0.0, y_scale=1.0,
              **training_settings):
        return NeuralDiffusionProcess(
            model_cfg={'hidden_dim': 16, 'num_heads': 2, 'context_layers': 1, 'target_layers': 1,
                       'dropout': 0.1, 'context_y_scale': y_scale,
                       'time_embedding_dim': 8, 'condition_embedding_dims': {'ligand': 4}},
            diffusion_cfg={'steps': 8, 'schedule': 'cosine', 'sampling_steps': 4, 'ddim_eta': 0.0,
                           'prediction_type': prediction_type},
            training_cfg={'stage': stage, 'mean_loss_weight': 3, 'diffusion_loss_weight': 2,
                          'validation_draws': 2, 'validation_samples': 3, 'validation_sampling_steps': 4,
                          'task_shift_std': task_shift_std, **training_settings},
            vocab_sizes={'ligand': 3}, categorical_names=['ligand'], continuous_dim=1,
            rxnfp_dim=4, context_ratios=[0, 0.0125, 0.025, 0.05, 0.1], min_context=1,
        )

    def test_exact_residual_epsilon_target_and_weighted_losses(self):
        model = self.model().eval()
        mean = model._conditioning(self.task, self.context, self.target)[2]
        noise, time = torch.randn(1, 4, 1), torch.tensor([3])
        with patch.object(model.diffusion, 'q_sample', wraps=model.diffusion.q_sample) as forward, patch.object(
            model.denoiser, 'forward', wraps=model.denoiser.forward,
        ) as denoise:
            losses = model.loss_for_indices(self.task, self.context, self.target, time, noise)
        residual = self.task['y'][self.target].unsqueeze(0) - mean.detach()
        torch.testing.assert_close(forward.call_args.args[0], residual)
        self.assertFalse(forward.call_args.args[0].requires_grad)
        denoise_args = denoise.call_args.args
        torch.testing.assert_close(denoise_args[-1], mean.detach())
        self.assertFalse(denoise_args[-1].requires_grad)
        epsilon = model.denoiser(*denoise_args)
        torch.testing.assert_close(losses['mean_loss'], F.mse_loss(mean, self.task['y'][self.target].unsqueeze(0)))
        torch.testing.assert_close(losses['diffusion_loss'], F.mse_loss(epsilon, noise))
        torch.testing.assert_close(losses['loss'], 3 * losses['mean_loss'] + 2 * losses['diffusion_loss'])
        self.assertTrue(all(isinstance(value, torch.Tensor) and value.ndim == 0 for value in losses.values()))

    def test_diffusion_does_not_backpropagate_into_mean_head(self):
        model = self.model().eval()
        losses = model.loss_for_indices(self.task, self.context, self.target, torch.tensor([3]))
        losses['diffusion_loss'].backward()
        self.assertTrue(all(p.grad is None for p in model.mean_predictor.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.context_encoder.parameters()))
        model.zero_grad(set_to_none=True)
        model.loss_for_indices(self.task, self.context, self.target, torch.tensor([3]))['mean_loss'].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mean_predictor.parameters()))

    def test_stages_freeze_parameters_and_dropout(self):
        for stage in ('mean', 'residual', 'joint'):
            model = self.model(stage).train()
            for module in (model.condition_encoder, model.context_encoder, model.mean_predictor):
                self.assertEqual(module.training, stage != 'residual')
                self.assertTrue(all(p.requires_grad == (stage != 'residual') for p in module.parameters()))
            self.assertEqual(model.denoiser.training, stage != 'mean')
            losses = model.loss_for_indices(self.task, self.context, self.target, torch.tensor([3]))
            losses['loss'].backward()
            if stage == 'mean':
                self.assertEqual(float(losses['diffusion_loss']), 0)
                torch.testing.assert_close(losses['loss'], 3 * losses['mean_loss'])
                with self.assertRaisesRegex(ValueError, 'mean-stage'):
                    model.sample_task(self.task, self.context, self.target, 2)
            if stage == 'residual':
                torch.testing.assert_close(losses['loss'], 2 * losses['diffusion_loss'])
                self.assertTrue(all(p.grad is None for p in model.mean_predictor.parameters()))

    def test_zero_context_and_disjoint_unobserved_training_targets(self):
        model = self.model()
        model.context_ratios = [0]
        model.min_context = 5
        context, target = model._draw_context_target(80, torch.device('cpu'))
        self.assertEqual(len(context), 0)
        self.assertEqual(len(target), 80)
        model.context_ratios = [0.1]
        context, target = model._draw_context_target(80, torch.device('cpu'))
        self.assertEqual(len(context), 8)
        self.assertFalse(torch.isin(context, target).any())
        self.assertEqual(len(context) + len(target), 80)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            model.loss_for_indices(self.task, context, context, torch.tensor([3]))

    def test_sampling_adds_raw_residual_and_encodes_mean_once(self):
        model = self.model().eval()
        mean = torch.full((1, 4, 1), 0.4)
        conditioning = (torch.zeros(1, 4, model.condition_encoder.output_dim), None, mean)
        def residual_fn(fn, shape, device, *args):
            return torch.tensor([-0.3, 0.2, -0.8, 1.2], device=device).reshape(1, 4, 1).expand(shape)
        with patch.object(model, '_conditioning', return_value=conditioning) as encode, patch.object(
            model.diffusion, 'sample', side_effect=residual_fn,
        ):
            samples = model.sample_task(self.task, self.context, self.target, 5, sample_batch_size=2)
        self.assertEqual(encode.call_count, 1)
        torch.testing.assert_close(samples, torch.tensor([0.1, 0.6, 0, 1]).expand(5, -1))
        # No recentering toward 0.4: the residual distribution retains its mean.
        self.assertGreater(abs(float(samples.mean()) - 0.4), 0.01)

    def test_sampler_retains_negative_and_large_residuals(self):
        diffusion = GaussianDiffusion(steps=20, schedule='linear', beta_end=0.1)
        clean = torch.tensor([[[-2.0], [2.0]]])
        def oracle(noisy, time):
            alpha = diffusion.alpha_bars[time].reshape(-1, 1, 1)
            return (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        for eta in (0.0, 1.0):
            sample = diffusion.sample(oracle, (3, 2, 1), torch.device('cpu'), sampling_steps=20, eta=eta)
            torch.testing.assert_close(sample, clean.expand(3, -1, -1), atol=1e-5, rtol=1e-5)
        self.assertLess(float(GaussianDiffusion().alpha_bars[-1]), 1e-4)

    def test_preconditioned_head_does_not_amplify_terminal_prediction_error(self):
        stable = GaussianDiffusion(prediction_type='v')
        direct = GaussianDiffusion(prediction_type='epsilon')
        clean, noise = torch.randn(2, 4, 1) * 0.1, torch.randn(2, 4, 1)
        time = torch.tensor([999, 999])
        noisy, _ = stable.q_sample(clean, time, noise)
        alpha = stable.alpha_bars[999]
        velocity = alpha.sqrt() * noise - (1 - alpha).sqrt() * clean
        reconstructed, epsilon = stable.model_predictions(noisy, time, velocity)
        torch.testing.assert_close(reconstructed, clean, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(epsilon, noise, atol=1e-6, rtol=1e-5)
        stable_error = stable.model_predictions(noisy, time, velocity + 0.1)[0] - clean
        direct_error = direct.model_predictions(noisy, time, noise + 0.1)[0] - clean
        self.assertLess(float(stable_error.abs().max()), 0.10001)
        self.assertGreater(float(direct_error.abs().min()), 15)

    def test_preconditioned_training_still_minimizes_epsilon_mse(self):
        model = self.model(prediction_type='v').eval()
        time, noise = torch.tensor([6]), torch.randn(1, 4, 1)
        with patch.object(model.denoiser, 'forward', wraps=model.denoiser.forward) as denoise:
            losses = model.loss_for_indices(self.task, self.context, self.target, time, noise)
        args = denoise.call_args.args
        raw_output = model.denoiser(*args)
        _, epsilon = model.diffusion.model_predictions(args[0], time, raw_output)
        torch.testing.assert_close(losses['diffusion_loss'], F.mse_loss(epsilon, noise))
        losses['diffusion_loss'].backward()
        self.assertTrue(all(p.grad is None for p in model.mean_predictor.parameters()))

    def test_preconditioned_sampler_has_unclipped_residual_support(self):
        diffusion = GaussianDiffusion(steps=20, prediction_type='v', beta_end=0.1)
        clean = torch.tensor([[[-2.0], [2.0]]])
        def oracle(noisy, time):
            alpha = diffusion.alpha_bars[time].reshape(-1, 1, 1)
            return (alpha.sqrt() * noisy - clean) / (1 - alpha).sqrt()
        for eta in (0.0, 1.0):
            sample = diffusion.sample(oracle, (3, 2, 1), torch.device('cpu'), 20, eta)
            torch.testing.assert_close(sample, clean.expand_as(sample), atol=1e-5, rtol=1e-5)

    def test_task_perturbation_keeps_context_and_target_labels_consistent(self):
        model = self.model(stage='mean', task_shift_std=0.15).train()
        original = self.task['y'].clone()
        with patch.object(model, '_draw_context_target', return_value=(self.context, self.target)), patch(
            'torch.randn', return_value=torch.tensor(0.1),
        ), patch.object(model, 'loss_for_indices', wraps=model.loss_for_indices) as loss:
            model.training_task_loss(self.task)
        augmented = loss.call_args.args[0]['y']
        torch.testing.assert_close(augmented, (original + 0.015).clamp(0, 1))
        torch.testing.assert_close(self.task['y'], original, atol=0, rtol=0)
        # Zero-context, evaluation and a frozen residual stage use real labels.
        cases = [('mean', True, self.context[:0]), ('mean', False, self.context), ('residual', True, self.context)]
        for stage, training, context in cases:
            model.set_training_stage(stage)
            model.train(training)
            with patch.object(model, '_draw_context_target', return_value=(context, self.target)), patch.object(
                model, 'loss_for_indices', wraps=model.loss_for_indices,
            ) as loss:
                model.training_task_loss(self.task)
            torch.testing.assert_close(loss.call_args.args[0]['y'], original, atol=0, rtol=0)

    def test_sampling_ignores_unobserved_y_and_does_not_update_parameters(self):
        for row_wise_rxnfp in (False, True):
            model = self.model().eval()
            task = copy.deepcopy(self.task)
            if row_wise_rxnfp:
                task['rxnfp'] = task['rxnfp'].expand(80, -1).clone()
            weights = {key: value.clone() for key, value in model.state_dict().items()}
            torch.manual_seed(33)
            expected = model.sample_task(task, self.context, self.target, 2)
            task['y'][self.target] = float('nan')
            torch.manual_seed(33)
            actual = model.sample_task(task, self.context, self.target, 2)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(actual).all())
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, weights[key], atol=0, rtol=0)

    def test_output_head_adaptation_fits_context_without_updating_model(self):
        model = self.model(stage='mean').eval()
        before_fit = model.predict_task_mean(self.task, self.context, self.context)
        model.train()
        model.mean_predictor.target_mlp.eval()  # Preserve mixed submodule modes too.
        first = next(model.parameters())
        first.grad = torch.ones_like(first)
        parameters = {name: value.clone() for name, value in model.state_dict().items()}
        modes = [module.training for module in model.modules()]
        flags = [p.requires_grad for p in model.parameters()]
        gradients = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
        rng = torch.random.get_rng_state().clone()
        with torch.no_grad():
            fitted = model._adapt_conditioning(
                self.task, self.context, self.context, steps=40, lr=0.01,
            )[2]
        truth = self.task['y'][self.context].unsqueeze(0)
        self.assertLess(float(F.mse_loss(fitted, truth)), float(F.mse_loss(before_fit.reshape_as(truth), truth)))
        self.assertFalse(fitted.requires_grad)
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])
        torch.testing.assert_close(torch.random.get_rng_state(), rng, atol=0, rtol=0)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, parameters[name], atol=0, rtol=0)
        for parameter, gradient in zip(model.parameters(), gradients):
            if gradient is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(parameter.grad, gradient, atol=0, rtol=0)

    def test_output_head_adaptation_responds_to_context_labels_only(self):
        model = self.model().train()
        settings = dict(steps=20, lr=0.01)
        expected = model._adapt_conditioning(self.task, self.context, self.target, **settings)[2]
        task = copy.deepcopy(self.task)
        unobserved = ~torch.isin(torch.arange(len(task['y'])), self.context)
        task['y'][unobserved] = float('nan')
        actual = model._adapt_conditioning(task, self.context, self.target, **settings)[2]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        task['y'][self.context] += 0.2
        changed = model._adapt_conditioning(task, self.context, self.target, **settings)[2]
        self.assertGreater(float((changed - actual).abs().mean()), 0.01)

    def test_training_uses_only_mean_and_diffusion_losses_without_adaptation(self):
        for stage in ('mean', 'residual', 'joint'):
            for training in (True, False):
                for context in (self.context, self.context[:0]):
                    with self.subTest(stage=stage, training=training, context=len(context)):
                        model = self.model(stage=stage).train(training)
                        with patch.object(model, '_adapt_conditioning', side_effect=AssertionError('no adaptation in loss')):
                            losses = model.loss_for_indices(self.task, context, self.target, torch.tensor([3]))
                        self.assertEqual(set(losses), {'loss', 'mean_loss', 'diffusion_loss'})
                        expected = 2 * losses['diffusion_loss']
                        if stage != 'residual':
                            expected = expected + 3 * losses['mean_loss']
                        torch.testing.assert_close(losses['loss'], expected)

    def test_legacy_checkpoint_hyperparameters_do_not_enable_extra_training_loss(self):
        model = self.model().eval()
        hyperparameters = dict(model.hparams)
        hyperparameters['training_cfg'] = {
            **hyperparameters['training_cfg'], 'distillation_loss_weight': 1.0,
            'teacher_finetune_steps': 100, 'teacher_finetune_lr': 0.001,
        }
        restored = NeuralDiffusionProcess(**hyperparameters).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        noise, timestep = torch.randn(1, len(self.target), 1), torch.tensor([3])
        expected = model.loss_for_indices(self.task, self.context, self.target, timestep, noise)
        with patch.object(restored, '_adapt_conditioning', side_effect=AssertionError('obsolete settings are ignored')):
            actual = restored.loss_for_indices(self.task, self.context, self.target, timestep, noise)
        self.assertEqual(set(actual), {'loss', 'mean_loss', 'diffusion_loss'})
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)

    def test_validation_defaults_to_sampling_without_adaptation(self):
        model = self.model().eval()
        original = {key: value.clone() for key, value in model.state_dict().items()}
        with patch.object(model, '_adapt_conditioning', side_effect=AssertionError('no validation adaptation by default')):
            with torch.inference_mode():
                rows = evaluate_task(model, self.task, DEFAULT_CONTEXT_PERCENTAGES, repeats=1,
                                     num_samples=2, sampling_steps=4, eta=0, seed=42)
        self.assertEqual(len(rows), len(DEFAULT_CONTEXT_PERCENTAGES))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, original[key], atol=0, rtol=0)

    def test_output_head_adaptation_restores_dropout_modes_if_features_fail(self):
        model = self.model(stage='mean').train()
        modes = [module.training for module in model.modules()]
        with patch.object(model.mean_predictor, 'features', side_effect=RuntimeError('feature failure')):
            with self.assertRaisesRegex(RuntimeError, 'feature failure'):
                model._adapt_conditioning(self.task, self.context, self.target, steps=3, lr=0.001)
        self.assertEqual(modes, [module.training for module in model.modules()])

    def test_output_head_adaptation_works_inside_mixed_precision_inference(self):
        model = self.model(stage='mean').eval()
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            mean = model.predict_task_mean(self.task, self.context, self.target, finetune=True, finetune_steps=3)
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_sampling_adapts_once_and_uses_adapted_mean_for_denoising_and_reconstruction(self):
        model = self.model().eval()
        x = torch.zeros(1, len(self.target), model.condition_encoder.output_dim)
        adapted_mean = torch.full((1, len(self.target), 1), 0.6)

        def residual_fn(fn, shape, device, *args):
            fn(torch.zeros(shape), torch.zeros(shape[0], dtype=torch.long))
            return torch.full(shape, 0.1)

        with patch.object(model, '_adapt_conditioning', return_value=(x, None, adapted_mean)) as adapt, patch.object(
            model.diffusion, 'sample', side_effect=residual_fn,
        ) as sampler, patch.object(model.denoiser, 'forward', wraps=model.denoiser.forward) as denoise:
            samples, base = model.sample_task(self.task, self.context, self.target, 5, sample_batch_size=2,
                                              finetune=True, finetune_steps=7, finetune_lr=0.02,
                                              return_base_mean=True)
        self.assertEqual(adapt.call_count, 1)
        self.assertEqual(adapt.call_args.kwargs, {'steps': 7, 'lr': 0.02})
        self.assertEqual(sampler.call_count, 3)
        self.assertEqual(denoise.call_count, 3)
        for call in denoise.call_args_list:
            torch.testing.assert_close(call.args[-1], adapted_mean.expand(call.args[0].shape))
        torch.testing.assert_close(base, torch.full((len(self.target),), 0.6))
        torch.testing.assert_close(samples, torch.full((5, len(self.target)), 0.7))

    def test_sampling_finetune_supports_inference_tensors_and_preserves_global_state(self):
        model = self.model(stage='residual').eval()
        first = next(model.parameters())
        first.grad = torch.ones_like(first)
        weights = {key: value.clone() for key, value in model.state_dict().items()}
        flags = [p.requires_grad for p in model.parameters()]
        modes = [module.training for module in model.modules()]
        with torch.inference_mode():
            task = {key: ({name: value.clone() for name, value in values.items()}
                          if isinstance(values, dict) else values.clone() if torch.is_tensor(values) else values)
                    for key, values in self.task.items()}
            samples, base = model.sample_task(task, self.context.clone(), self.target.clone(), 2,
                                              finetune=True, finetune_steps=3, return_base_mean=True)
        self.assertTrue(torch.isfinite(samples).all())
        self.assertTrue(torch.isfinite(base).all())
        self.assertEqual(samples.shape, (2, len(self.target)))
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])
        self.assertEqual(modes, [module.training for module in model.modules()])
        torch.testing.assert_close(first.grad, torch.ones_like(first), atol=0, rtol=0)
        for parameter in list(model.parameters())[1:]:
            self.assertIsNone(parameter.grad)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, weights[key], atol=0, rtol=0)

    def test_sampling_finetune_never_reads_unobserved_labels(self):
        model = self.model().eval()
        settings = dict(num_samples=2, finetune=True, finetune_steps=5, return_base_mean=True)
        torch.manual_seed(93)
        expected, expected_base = model.sample_task(self.task, self.context, self.target, **settings)
        task = copy.deepcopy(self.task)
        task['y'][~torch.isin(torch.arange(len(task['y'])), self.context)] = float('nan')
        torch.manual_seed(93)
        actual, base = model.sample_task(task, self.context, self.target, **settings)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(base, expected_base, atol=0, rtol=0)

    def test_disabled_or_empty_context_sampling_preserves_original_behavior(self):
        model = self.model().eval()
        for context in (self.context, self.context[:0]):
            with patch.object(model, '_adapt_conditioning', side_effect=AssertionError('must not adapt')):
                torch.manual_seed(45)
                expected = model.sample_task(self.task, context, self.target, 2)
                torch.manual_seed(45)
                actual, base = model.sample_task(self.task, context, self.target, 2,
                                                finetune=not len(context), return_base_mean=True)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(base, model.predict_task_mean(self.task, context, self.target))

    def test_evaluation_uses_the_sampling_mean_without_finetuning_twice(self):
        model = self.model().eval()
        with patch.object(model, '_adapt_conditioning', wraps=model._adapt_conditioning) as adapt, patch.object(
            model, 'predict_task_mean', side_effect=AssertionError('sampling returns its own mean'),
        ):
            rows = evaluate_task(model, self.task, [0, 10], repeats=2, num_samples=3,
                                 sampling_steps=4, eta=0, seed=42, sample_batch_size=1,
                                 finetune=True, finetune_steps=3)
        self.assertEqual(adapt.call_count, 2)  # One per positive context, not per sample chunk.
        for row in rows:
            self.assertAlmostEqual(row['base_r2'],
                                   1 - np.sum((row['base_mean']-row['truth'])**2) /
                                   np.sum((row['truth']-row['truth'].mean())**2), places=5)
            self.assertAlmostEqual(row['mae'], np.abs(row['samples'].mean(0)-row['truth']).mean())
            self.assertAlmostEqual(row['mean_predictive_std'], row['samples'].std(0).mean())

    def test_finetuned_mean_only_prediction_works_with_single_target(self):
        model = self.model(stage='mean').eval()
        with torch.inference_mode():
            result = model.predict_task_mean(self.task, self.context, self.target[:1],
                                              finetune=True, finetune_steps=3)
        self.assertEqual(result.shape, (1,))
        self.assertTrue(torch.isfinite(result).all())

    def test_mean_evaluation_bounds_predictions_without_sampling_diffusion(self):
        model = self.model(stage='mean').eval()

        def unbounded_mean(task, context, targets, **kwargs):
            return torch.linspace(-0.2, 1.2, len(targets))

        with patch.object(model, 'predict_task_mean', side_effect=unbounded_mean), patch.object(
            model, 'sample_task', side_effect=AssertionError('mean evaluation must skip diffusion'),
        ):
            rows = evaluate_task(model, self.task, [0, 10], repeats=1, num_samples=1,
                                 sampling_steps=0, eta=0, seed=42, mean_only=True)
        for row in rows:
            self.assertGreaterEqual(row['samples'].min(), 0)
            self.assertLessEqual(row['samples'].max(), 1)
            np.testing.assert_array_equal(row['samples'][0], row['base_mean'])
            self.assertEqual(row['r2'], row['base_r2'])

    def test_validation_uses_configured_context_adaptation_inside_inference_mode(self):
        model = self.model(stage='mean').eval()
        model.hparams['evaluation_cfg'].update(finetune=True, finetune_steps=3, finetune_lr=0.002)
        expected = evaluate_task(model, self.task, model.validation_context_percentages,
                                 repeats=model.validation_draws, num_samples=model.validation_samples,
                                 sampling_steps=model.validation_sampling_steps, eta=0,
                                 seed=model.validation_seed, mean_only=True,
                                 finetune=True, finetune_steps=3, finetune_lr=0.002)
        with patch.object(model, '_adapt_conditioning', wraps=model._adapt_conditioning) as adapt, patch.object(model, 'log'):
            with torch.inference_mode():
                actual = model.validation_step([self.task], 0)
        self.assertAlmostEqual(float(actual), np.mean([row['r2'] for row in expected]), places=5)
        self.assertEqual(adapt.call_count, sum(row['context_size'] > 0 for row in expected))
        self.assertTrue(all(call.kwargs['steps'] == 3 and call.kwargs['lr'] == 0.002 for call in adapt.call_args_list))

    def test_invalid_sampling_finetune_settings_are_rejected(self):
        model = self.model().eval()
        for settings in ({'finetune': 'false'}, {'finetune': True, 'finetune_steps': 0},
                         {'finetune': True, 'finetune_steps': 1.5},
                         {'finetune': True, 'finetune_lr': 0}, {'finetune': True, 'finetune_lr': float('nan')}):
            with self.assertRaises(ValueError):
                model.sample_task(self.task, self.context, self.target, 2, **settings)

    def test_context_labels_affect_mean_and_context_order_is_irrelevant(self):
        model = self.model().eval()
        original = model.predict_task_mean(self.task, self.context, self.target)
        permuted = model.predict_task_mean(self.task, self.context.flip(0), self.target)
        torch.testing.assert_close(original, permuted, atol=1e-6, rtol=1e-5)
        task = copy.deepcopy(self.task)
        task['y'][self.context] += 0.7
        changed = model.predict_task_mean(task, self.context, self.target)
        self.assertGreater(float((original - changed).abs().max()), 1e-6)

    def test_validation_is_reproducible_and_includes_zero_in_macro_r2(self):
        model = self.model().eval()
        settings = dict(repeats=2, num_samples=3, sampling_steps=4, eta=0, seed=42)
        before = torch.random.get_rng_state().clone()
        first = evaluate_task(model, self.task, DEFAULT_CONTEXT_PERCENTAGES, **settings)
        second = evaluate_task(model, self.task, DEFAULT_CONTEXT_PERCENTAGES, **settings)
        torch.testing.assert_close(torch.random.get_rng_state(), before, atol=0, rtol=0)
        self.assertEqual(len(first), 10)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a['samples'], b['samples'])
            self.assertEqual(a['r2'], b['r2'])
        for repeat in (0, 1):
            rows = [row for row in first if row['context_repeat'] == repeat]
            self.assertEqual(set(row['context_percentage'] for row in rows), set(DEFAULT_CONTEXT_PERCENTAGES))
            self.assertEqual(rows[0]['context_size'], 0)
            for row in rows:
                torch.testing.assert_close(row['target_indices'], rows[0]['target_indices'])
                self.assertFalse(torch.isin(row['context_indices'], row['target_indices']).any())
            self.assertEqual(rows[-1]['target_points'], 72)
        # Deliberately make K=0 worse, so excluding it cannot pass by coincidence.
        def fixed_samples(task, context, target, num_samples, **kwargs):
            offset = 0.2 if len(context) == 0 else 0.01
            samples = (task['y'][target, 0] + offset).clamp(0, 1).expand(num_samples, -1)
            return (samples, model.predict_task_mean(task, context, target)) if kwargs.get('return_base_mean') else samples
        logged = {}
        with patch.object(model, 'sample_task', side_effect=fixed_samples), patch.object(
            model, 'log', side_effect=lambda key, value, **kw: logged.update({key: float(value)}),
        ):
            expected_rows = evaluate_task(model, self.task, DEFAULT_CONTEXT_PERCENTAGES, **settings)
            actual = model.validation_step([self.task], 0)
        self.assertAlmostEqual(float(actual), np.mean([row['r2'] for row in expected_rows]), places=5)
        nonzero_mean = np.mean([row['r2'] for row in expected_rows if row['context_percentage'] > 0])
        self.assertGreater(nonzero_mean - float(actual), 0.02)
        self.assertIn('val/r2_context_0', logged)
        self.assertIn('val/r2_context_1.25', logged)


if __name__ == '__main__':
    unittest.main()
