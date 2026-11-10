from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .attention import ConditionalMeanPredictor, ConditionalTargetDenoiser, ContextEncoder
from .diffusion import GaussianDiffusion
from .evaluation import DEFAULT_CONTEXT_PERCENTAGES, context_count, evaluate_task
from .utils import lightning_imports

pl, _, _ = lightning_imports()


class ConditionEncoder(nn.Module):
    def __init__(
        self,
        rxnfp_dim: int,
        categorical_names: Sequence[str],
        vocab_sizes: Mapping[str, int],
        embedding_dims: Mapping[str, int],
        continuous_dim: int,
    ):
        super().__init__()
        self.rxnfp_dim = rxnfp_dim
        self.categorical_names = list(categorical_names)
        missing_dims = [name for name in self.categorical_names if name not in embedding_dims]
        if missing_dims:
            raise ValueError(
                "model.condition_embedding_dims is missing required categorical conditions: "
                f"{', '.join(missing_dims)}. Add an explicit embedding dimension for each "
                "condition used by the selected dataset/task mode."
            )
        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(int(vocab_sizes[name]), int(embedding_dims[name]))
                for name in self.categorical_names
            }
        )
        self.output_dim = rxnfp_dim + continuous_dim + sum(
            int(embedding_dims[name]) for name in self.categorical_names
        )

    def forward(
        self,
        rxnfp: torch.Tensor,
        categorical: Mapping[str, torch.Tensor],
        continuous: torch.Tensor,
    ) -> torch.Tensor:
        count = continuous.shape[0]
        if rxnfp.ndim == 1:
            rxnfp_values = rxnfp.reshape(1, -1).expand(count, -1)
        elif rxnfp.ndim == 2 and rxnfp.shape[0] == count:
            rxnfp_values = rxnfp
        else:
            raise ValueError(
                f"RXNFP shape {tuple(rxnfp.shape)} is incompatible with {count} conditions"
            )
        pieces = [rxnfp_values]
        pieces.extend(self.embeddings[name](categorical[name]) for name in self.categorical_names)
        pieces.append(continuous)
        return torch.cat(pieces, dim=-1)


class NeuralDiffusionProcess(pl.LightningModule):
    """ANP conditional mean plus epsilon-prediction residual diffusion."""

    def __init__(self, model_cfg: Mapping[str, Any], diffusion_cfg: Mapping[str, Any],
                 training_cfg: Mapping[str, Any], vocab_sizes: Mapping[str, int],
                 categorical_names: Sequence[str], continuous_dim: int, rxnfp_dim: int,
                 context_ratios: Sequence[float], min_context: int = 1,
                 evaluation_cfg: Mapping[str, Any] | None = None,
                 feature_metadata: Mapping[str, Any] | None = None):
        super().__init__()
        model_cfg, diffusion_cfg, training_cfg = dict(model_cfg), dict(diffusion_cfg), dict(training_cfg)
        vocab_sizes, categorical_names = dict(vocab_sizes), list(categorical_names)
        context_ratios = list(context_ratios)
        evaluation_cfg = dict(evaluation_cfg or {})
        self.save_hyperparameters()
        self.condition_encoder = ConditionEncoder(
            rxnfp_dim, categorical_names, vocab_sizes, model_cfg["condition_embedding_dims"], continuous_dim,
        )
        x_dim = self.condition_encoder.output_dim
        hidden, heads = int(model_cfg["hidden_dim"]), int(model_cfg["num_heads"])
        dropout = float(model_cfg.get("dropout", 0.0))
        self.context_encoder = ContextEncoder(
            x_dim, hidden, heads, int(model_cfg["context_layers"]), dropout,
            y_scale=float(model_cfg.get("context_y_scale", 1.0)),
        )
        self.mean_predictor = ConditionalMeanPredictor(x_dim, hidden, heads, dropout)
        self.denoiser = ConditionalTargetDenoiser(
            x_dim, hidden, heads, int(model_cfg["target_layers"]), int(model_cfg["time_embedding_dim"]), dropout,
        )
        self.diffusion = GaussianDiffusion(
            steps=int(diffusion_cfg.get("steps", 1000)), beta_start=float(diffusion_cfg.get("beta_start", 1e-4)),
            beta_end=float(diffusion_cfg.get("beta_end", 0.02)), schedule=str(diffusion_cfg.get("schedule", "linear")),
            prediction_type=str(diffusion_cfg.get("prediction_type", "epsilon")),
        )
        if self.diffusion.prediction_type == "v":
            nn.init.zeros_(self.denoiser.output[-1].weight)
            nn.init.zeros_(self.denoiser.output[-1].bias)
        if not context_ratios or any(not 0 <= ratio < 1 for ratio in context_ratios) or min_context < 0:
            raise ValueError("Require context_ratios in [0, 1) and nonnegative min_context")
        self.context_ratios, self.min_context = context_ratios, min_context
        self.mean_loss_weight = float(training_cfg.get("mean_loss_weight", 1.0))
        self.diffusion_loss_weight = float(training_cfg.get("diffusion_loss_weight", 1.0))
        self.task_shift_std = float(training_cfg.get("task_shift_std", 0.0))
        if not math.isfinite(self.task_shift_std) or self.task_shift_std < 0:
            raise ValueError("training.task_shift_std must be finite and nonnegative")
        if min(self.mean_loss_weight, self.diffusion_loss_weight) < 0:
            raise ValueError("Loss weights must be nonnegative")
        self.validation_context_percentages = list(map(float, training_cfg.get(
            "validation_context_percentages", DEFAULT_CONTEXT_PERCENTAGES,
        )))
        if (not self.validation_context_percentages or
                len(set(self.validation_context_percentages)) != len(self.validation_context_percentages) or
                any(not 0 <= p < 100 for p in self.validation_context_percentages)):
            raise ValueError("validation_context_percentages must be distinct values in [0, 100)")
        self.validation_draws = int(training_cfg.get("validation_draws", 3))
        self.validation_samples = int(training_cfg.get("validation_samples", 8))
        self.validation_sampling_steps = int(training_cfg.get(
            "validation_sampling_steps", diffusion_cfg.get("sampling_steps", self.diffusion.steps),
        ))
        self.validation_seed = int(training_cfg.get("validation_seed", 42))
        if min(self.validation_draws, self.validation_samples) < 1:
            raise ValueError("validation_draws and validation_samples must be positive")
        self.set_training_stage(str(training_cfg.get("stage", "joint")))

    def set_training_stage(self, stage: str) -> None:
        if stage not in {"mean", "residual", "joint"}:
            raise ValueError("training.stage must be mean, residual or joint")
        if stage in {"mean", "joint"} and self.mean_loss_weight <= 0:
            raise ValueError("Mean/joint training requires mean_loss_weight > 0")
        if stage in {"residual", "joint"} and self.diffusion_loss_weight <= 0:
            raise ValueError("Residual/joint training requires diffusion_loss_weight > 0")
        self.training_stage = stage
        self.hparams["training_cfg"]["stage"] = stage
        for module in (self.condition_encoder, self.context_encoder, self.mean_predictor):
            module.requires_grad_(stage != "residual")
        self.denoiser.requires_grad_(stage != "mean")
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        # A frozen mean must also have deterministic dropout during residual training.
        if self.training_stage == "residual":
            for module in (self.condition_encoder, self.context_encoder, self.mean_predictor):
                module.eval()
        elif self.training_stage == "mean":
            self.denoiser.eval()
        return self

    def _encode_task_x(self, task: Mapping[str, Any]) -> torch.Tensor:
        return self.condition_encoder(task["rxnfp"], task["categorical"], task["continuous"])

    def _conditioning(self, task, context_indices, target_indices):
        x = self._encode_task_x(task)
        context = self.context_encoder(
            x[context_indices].unsqueeze(0), task["y"][context_indices].unsqueeze(0),
        ) if context_indices.numel() else None
        x_target = x[target_indices].unsqueeze(0)
        return x_target, context, self.mean_predictor(x_target, context)

    def _draw_context_target(self, count: int, device: torch.device):
        if count < 2:
            raise ValueError("Each training task needs at least two observations")
        ratio = self.context_ratios[int(torch.randint(len(self.context_ratios), (1,), device=device))]
        size = context_count(count, ratio * 100, self.min_context)
        permutation = torch.randperm(count, device=device)
        return permutation[:size], permutation[size:]

    @torch.inference_mode(False)
    def _adapt_conditioning(self, task, context_indices, target_indices, *, steps: int, lr: float):
        """Adapt a local output head on Y_C and return (X_T, H_C, mu_T).

        Features are deterministic and detached. The local Adam optimizer and
        head are discarded after this call, with no higher-order gradients.
        Disabling inference mode here allows adaptation inside inference callers.
        """
        if not context_indices.numel() or not target_indices.numel():
            raise ValueError("Output-head adaptation requires nonempty context and targets")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("finetune_steps must be a positive integer")
        lr = float(lr)
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("finetune_lr must be finite and positive")
        modules = (self.condition_encoder, self.context_encoder, self.mean_predictor)
        modes = [(child, child.training) for module in modules for child in module.modules()]
        try:
            for module in modules:
                module.eval()
            with torch.no_grad(), torch.autocast(device_type=task["y"].device.type, enabled=False):
                x = self._encode_task_x(task)
                context = self.context_encoder(
                    x[context_indices].unsqueeze(0), task["y"][context_indices].unsqueeze(0),
                )
                context_features = self.mean_predictor.features(x[context_indices].unsqueeze(0), context).float()
                x_target = x[target_indices].unsqueeze(0)
                target_features = self.mean_predictor.features(x_target, context).float()
                context_y = task["y"][context_indices].unsqueeze(0).detach().float()
        finally:
            # Preserve individual dropout modes as well as frozen-stage modes.
            for module, mode in modes:
                module.training = mode
        adapted_head = deepcopy(self.mean_predictor.output).float().eval().requires_grad_(True)
        optimizer = torch.optim.Adam(adapted_head.parameters(), lr=lr)
        with torch.enable_grad(), torch.autocast(device_type=context_features.device.type, enabled=False):
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                inner_loss = F.mse_loss(adapted_head(context_features), context_y)
                if not torch.isfinite(inner_loss):
                    raise FloatingPointError("Non-finite output-head context loss")
                inner_loss.backward()
                optimizer.step()
            with torch.no_grad():
                mean = adapted_head(target_features).detach()
        if not torch.isfinite(mean).all():
            raise FloatingPointError("Non-finite adapted target mean")
        return x_target, context, mean

    def _sampling_conditioning(self, task, context_indices, target_indices, *,
                               finetune: bool, finetune_steps: int, finetune_lr: float):
        if not isinstance(finetune, bool):
            raise ValueError("finetune must be a boolean")
        if finetune and context_indices.numel():
            return self._adapt_conditioning(
                task, context_indices, target_indices, steps=finetune_steps, lr=finetune_lr,
            )
        return self._conditioning(task, context_indices, target_indices)

    def loss_for_indices(self, task, context_indices, target_indices, timestep, noise=None) -> dict:
        if target_indices.numel() == 0 or torch.isin(target_indices, context_indices).any():
            raise ValueError("Loss targets must be nonempty and disjoint from context")
        x_target, context, mean = self._conditioning(task, context_indices, target_indices)
        truth = task["y"][target_indices].unsqueeze(0)
        mean_loss = F.mse_loss(mean, truth)
        diffusion_loss = mean_loss.new_zeros(())
        if self.training_stage != "mean":
            base_mean = mean.detach()
            residual = truth - base_mean
            noisy_residual, epsilon = self.diffusion.q_sample(residual, timestep, noise)
            output = self.denoiser(noisy_residual, x_target, timestep, context, base_mean)
            _, predicted_epsilon = self.diffusion.model_predictions(noisy_residual, timestep, output)
            diffusion_loss = F.mse_loss(predicted_epsilon, epsilon)
        loss = self.diffusion_loss_weight * diffusion_loss
        if self.training_stage != "residual":
            loss = loss + self.mean_loss_weight * mean_loss
        return {"loss": loss, "mean_loss": mean_loss, "diffusion_loss": diffusion_loss}

    def training_task_loss(self, task) -> dict:
        context, target = self._draw_context_target(len(task["y"]), task["y"].device)
        time = torch.randint(self.diffusion.steps, (1,), device=task["y"].device)
        if self.training and self.training_stage != "residual" and context.numel() and self.task_shift_std:
            # With only a few unique substrate fingerprints, memorizing task IDs
            # can solve the training set without using Y_C. Give the SAME task a
            # different response each episode; both C and T share that response.
            # K=0 remains unaugmented because its shift cannot be inferred.
            shift = torch.randn((), device=task["y"].device) * self.task_shift_std
            task = {**task, "y": (task["y"] + shift).clamp(0, 1)}
        return self.loss_for_indices(task, context, target, time)

    def training_step(self, batch, batch_idx):
        outputs = [self.training_task_loss(task) for task in batch]
        losses = {key: torch.stack([row[key] for row in outputs]).mean() for key in outputs[0]}
        self.log_dict({f"train/{key}": value for key, value in losses.items()},
                      on_step=True, on_epoch=True, prog_bar=True, batch_size=len(batch))
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        # Equal weight for each task, repeat and context percentage, including K=0.
        evaluation = self.hparams["evaluation_cfg"]
        rows = [row for task in batch for row in evaluate_task(
            self, task, self.validation_context_percentages, repeats=self.validation_draws,
            num_samples=self.validation_samples, sampling_steps=self.validation_sampling_steps,
            eta=float(self.hparams["diffusion_cfg"].get("ddim_eta", 0.0)), seed=self.validation_seed,
            mean_only=self.training_stage == "mean",
            finetune=evaluation.get("finetune", False),
            finetune_steps=evaluation.get("finetune_steps", 100),
            finetune_lr=evaluation.get("finetune_lr", 1e-3),
        )]
        r2 = self._metric_mean([row["r2"] for row in rows])
        self.log("val/r2", r2, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch), sync_dist=True)
        for name in ("base_r2", "base_rmse", "sample_boundary_fraction", "mean_predictive_std"):
            self.log(f"val/{name}", self._metric_mean([row[name] for row in rows]),
                     on_step=False, on_epoch=True, batch_size=len(batch), sync_dist=True,
                     prog_bar=name in {"base_r2", "sample_boundary_fraction"})
        for percentage in self.validation_context_percentages:
            score = self._metric_mean([row["r2"] for row in rows if row["context_percentage"] == percentage])
            self.log(f"val/r2_context_{percentage:g}", score, on_step=False, on_epoch=True,
                     batch_size=len(batch), sync_dist=True)
        return r2

    def _metric_mean(self, values):
        return torch.tensor(values, dtype=torch.float32, device=self.device).mean()

    def configure_optimizers(self):
        settings = self.hparams["training_cfg"]
        return torch.optim.AdamW(
            (p for p in self.parameters() if p.requires_grad), lr=float(settings.get("lr", 1e-4)),
            weight_decay=float(settings.get("weight_decay", 1e-4)),
        )

    @torch.no_grad()
    def predict_task_mean(self, task, context_indices, target_indices, *, finetune: bool = False,
                          finetune_steps: int = 100, finetune_lr: float = 1e-3):
        return self._sampling_conditioning(
            task, context_indices, target_indices, finetune=finetune,
            finetune_steps=finetune_steps, finetune_lr=finetune_lr,
        )[2][0, :, 0]

    @torch.no_grad()
    def sample_task(self, task, context_indices, target_indices, num_samples: int,
                    sampling_steps: int | None = None, eta: float | None = None,
                    sample_batch_size: int | None = None, *, finetune: bool = False,
                    finetune_steps: int = 100, finetune_lr: float = 1e-3,
                    return_base_mean: bool = False):
        """Sample yields, optionally adapting a local output head once on Y_C.

        return_base_mean also returns the exact mean used by the denoiser so
        diagnostics never need a second adaptation or a different prediction.
        """
        if self.training_stage == "mean":
            raise ValueError("A mean-stage checkpoint has no trained diffusion; train residual or joint first")
        if num_samples < 1 or (sample_batch_size is not None and sample_batch_size < 1):
            raise ValueError("Sample counts must be positive")
        # Adapt at most once per context set, before the sample chunks/time steps.
        x_target, context, mean = self._sampling_conditioning(
            task, context_indices, target_indices, finetune=finetune,
            finetune_steps=finetune_steps, finetune_lr=finetune_lr,
        )
        sampling_steps = int(self.hparams["diffusion_cfg"].get("sampling_steps", self.diffusion.steps)) if sampling_steps is None else sampling_steps
        eta = float(self.hparams["diffusion_cfg"].get("ddim_eta", 0.0)) if eta is None else eta
        batch_size = sample_batch_size or num_samples
        samples = []
        for start in range(0, num_samples, batch_size):
            size = min(batch_size, num_samples - start)
            target_batch = x_target.expand(size, -1, -1)
            mean_batch = mean.expand(size, -1, -1)
            context_batch = context.expand(size, -1, -1) if context is not None else None
            def denoise(residual, time):
                return self.denoiser(residual, target_batch, time, context_batch, mean_batch)
            residual = self.diffusion.sample(
                denoise, (size, len(target_indices), 1), x_target.device, sampling_steps, eta,
            )
            if not torch.isfinite(residual).all() or not torch.isfinite(mean_batch).all():
                raise FloatingPointError("Non-finite residual or mean before yield reconstruction")
            # Physical yield bounds apply to the reconstructed samples only.
            samples.append((mean_batch + residual).clamp(0, 1)[..., 0])
        result = torch.cat(samples, dim=0)
        return (result, mean[0, :, 0]) if return_base_mean else result
