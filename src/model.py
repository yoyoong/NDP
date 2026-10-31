from __future__ import annotations

import hashlib
from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from .attention import ConditionalMeanPredictor, ConditionalTargetDenoiser, ContextEncoder
from .diffusion import GaussianDiffusion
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
    """Conditional residual diffusion neural process (R-DNP)."""

    def __init__(
        self,
        model_cfg: Mapping[str, Any],
        diffusion_cfg: Mapping[str, Any],
        training_cfg: Mapping[str, Any],
        vocab_sizes: Mapping[str, int],
        categorical_names: Sequence[str],
        continuous_dim: int,
        rxnfp_dim: int,
        context_ratios: Sequence[float],
        min_context: int = 3,
        include_context_in_target: bool = True,
    ):
        super().__init__()
        # Plain containers make checkpoint restoration independent of the YAML loader.
        model_cfg = dict(model_cfg)
        diffusion_cfg = dict(diffusion_cfg)
        training_cfg = dict(training_cfg)
        vocab_sizes = dict(vocab_sizes)
        categorical_names = list(categorical_names)
        context_ratios = list(context_ratios)
        self.save_hyperparameters()

        self.condition_encoder = ConditionEncoder(
            rxnfp_dim=rxnfp_dim,
            categorical_names=categorical_names,
            vocab_sizes=vocab_sizes,
            embedding_dims=model_cfg["condition_embedding_dims"],
            continuous_dim=continuous_dim,
        )
        x_dim = self.condition_encoder.output_dim
        hidden = int(model_cfg["hidden_dim"])
        heads = int(model_cfg["num_heads"])
        dropout = float(model_cfg.get("dropout", 0.0))
        self.context_encoder = ContextEncoder(
            x_dim=x_dim,
            hidden_dim=hidden,
            num_heads=heads,
            layers=int(model_cfg["context_layers"]),
            dropout=dropout,
            y_scale=float(model_cfg.get("context_y_scale", 1.0)),
        )
        self.denoiser = ConditionalTargetDenoiser(
            x_dim=x_dim,
            hidden_dim=hidden,
            num_heads=heads,
            target_layers=int(model_cfg["target_layers"]),
            time_embedding_dim=int(model_cfg["time_embedding_dim"]),
            dropout=dropout,
        )
        self.mean_predictor = ConditionalMeanPredictor(
            x_dim=x_dim,
            hidden_dim=hidden,
            num_heads=heads,
            layers=int(model_cfg.get("mean_layers", 2)),
            dropout=dropout,
            mode=str(model_cfg.get("mean_mode", "attention")),
            target_self_attention=bool(model_cfg.get("mean_target_self_attention", True)),
            adapter_local=bool(model_cfg.get("adapter_local", True)),
            global_shrinkage=float(model_cfg.get("adapter_global_shrinkage", 4.0)),
            local_shrinkage=float(model_cfg.get("adapter_local_shrinkage", 8.0)),
        )
        self.center_yields = bool(diffusion_cfg.get("center_yields", False))
        self.residual_scale = float(diffusion_cfg.get("residual_scale", 1.0))
        if self.residual_scale <= 0.0:
            raise ValueError("diffusion.residual_scale must be positive")
        self.inpaint_context = bool(diffusion_cfg.get("inpaint_context", False))
        self.diffusion = GaussianDiffusion(
            steps=int(diffusion_cfg["steps"]),
            beta_start=float(diffusion_cfg["beta_start"]),
            beta_end=float(diffusion_cfg["beta_end"]),
            schedule=diffusion_cfg.get("schedule", "linear"),
            # Residuals have no yield bounds, even when old configs request clipping.
            clip_denoised=False,
            prediction_type=str(diffusion_cfg.get("prediction_type", "epsilon")),
        )
        self.context_ratios = context_ratios
        self.min_context = int(min_context)
        self.include_context_in_target = bool(include_context_in_target)
        self.learning_rate = float(training_cfg["lr"])
        self.weight_decay = float(training_cfg.get("weight_decay", 0.0))
        self.validation_draws = int(training_cfg.get("validation_draws", 1))
        self.validation_samples = int(training_cfg.get("validation_samples", 0))
        self.validation_sampling_steps = int(training_cfg.get("validation_sampling_steps", self.diffusion.steps))
        self.validation_context_percentage = float(training_cfg.get("validation_context_percentage", 10.0))
        self.mean_loss_weight = float(training_cfg.get("mean_loss_weight", 1.0))
        self.mean_loss_on_unobserved = bool(training_cfg.get("mean_loss_on_unobserved", False))
        self.prior_loss_weight = float(training_cfg.get("prior_loss_weight", 0.0))
        self.task_shift_std = float(training_cfg.get("task_shift_std", 0.0))
        self.task_scale_std = float(training_cfg.get("task_scale_std", 0.0))
        self.validation_context_percentages = list(training_cfg.get("validation_context_percentages", []))
        self.diffusion_loss_weight = float(training_cfg.get("diffusion_loss_weight", 1.0))
        if min(self.mean_loss_weight, self.diffusion_loss_weight) < 0.0:
            raise ValueError("Loss weights must be non-negative")
        if min(self.prior_loss_weight, self.task_shift_std, self.task_scale_std) < 0.0:
            raise ValueError("Prior loss weight and task augmentation scales must be non-negative")
        if any(not 0.0 <= p < 100.0 for p in self.validation_context_percentages):
            raise ValueError("validation_context_percentages must lie in [0,100)")
        if not context_ratios or any(ratio < 0.0 or ratio >= 1.0 for ratio in context_ratios):
            raise ValueError("context_ratios must contain values in [0, 1)")
        if self.validation_draws < 1:
            raise ValueError("validation_draws must be positive")
        if self.validation_samples < 0 or not 0.0 <= self.validation_context_percentage < 100.0:
            raise ValueError("Invalid validation sample count or context percentage")
        self.set_training_stage(str(training_cfg.get("stage", "joint")))

    def set_training_stage(self, stage: str) -> None:
        if stage not in {"mean", "residual", "joint"}:
            raise ValueError("training.stage must be 'mean', 'residual' or 'joint'")
        if (stage == "mean" and self.mean_loss_weight == 0.0) or (
            stage == "residual" and self.diffusion_loss_weight == 0.0
        ) or (stage == "joint" and self.mean_loss_weight + self.diffusion_loss_weight == 0.0):
            raise ValueError("The active training stage requires a positive loss weight")
        self.training_stage = stage
        self.hparams["training_cfg"]["stage"] = stage
        for module in (self.condition_encoder, self.mean_predictor):
            module.requires_grad_(stage != "residual")
        # The explicit mean does not use this encoder. It must be trained by
        # diffusion rather than frozen at its mean-stage random initialization.
        self.context_encoder.requires_grad_(
            stage != "residual" or getattr(self.mean_predictor, "mode", "attention") == "context_residual"
        )
        self.denoiser.requires_grad_(stage != "mean")
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        # Freezing parameters alone does not disable dropout in the base predictor.
        if self.training_stage == "residual":
            frozen = [self.condition_encoder, self.mean_predictor]
            if getattr(self.mean_predictor, "mode", "attention") != "context_residual":
                frozen.append(self.context_encoder)
            for module in frozen:
                module.eval()
        elif self.training_stage == "mean":
            self.denoiser.eval()
        return self

    def _encode_task_x(self, task: Mapping[str, Any]) -> torch.Tensor:
        return self.condition_encoder(task["rxnfp"], task["categorical"], task["continuous"])

    def _to_diffusion_y(self, y: torch.Tensor) -> torch.Tensor:
        return y * 2.0 - 1.0 if self.center_yields else y

    def _from_diffusion_y(self, y: torch.Tensor) -> torch.Tensor:
        return (y + 1.0) / 2.0 if self.center_yields else y

    def _predict_mean(self, x_target, context, x_context, y_context):
        # Keep the legacy two-argument interface and checkpoints fully usable.
        if getattr(self.mean_predictor, "mode", "attention") == "context_residual":
            return self.mean_predictor(x_target, context, x_context, y_context)
        return self.mean_predictor(x_target, context)

    def _draw_context_target(
        self, count: int, device: torch.device, generator: torch.Generator | None = None,
    ):
        if count < 2:
            raise ValueError("Each task needs at least two observations")
        ratio_index = int(torch.randint(
            len(self.context_ratios), (1,), device=device, generator=generator,
        ).item())
        ratio = self.context_ratios[ratio_index]
        context_count = max(self.min_context, int(round(count * ratio))) if ratio > 0.0 else 0
        context_count = min(context_count, count - 1)
        permutation = torch.randperm(count, device=device, generator=generator)
        context_indices = permutation[:context_count]
        target_indices = torch.arange(count, device=device) if self.include_context_in_target else permutation[context_count:]
        return context_indices, target_indices

    def loss_for_indices(
        self,
        task: Mapping[str, Any],
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
        timestep: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> Dict[str, Tensor]:
        x = self._encode_task_x(task)
        y = task["y"]
        x_context = x[context_indices].unsqueeze(0)
        y_context = self._to_diffusion_y(y[context_indices]).unsqueeze(0)
        x_target = x[target_indices].unsqueeze(0)
        y0 = self._to_diffusion_y(y[target_indices]).unsqueeze(0)
        context = (
            self.context_encoder(x_context, y_context)
            if context_indices.numel() > 0
            else None
        )
        predicted_mean = self._predict_mean(x_target, context, x_context, y_context)
        supervised = (~torch.isin(target_indices, context_indices)
                      if self.mean_loss_on_unobserved else torch.ones_like(target_indices, dtype=torch.bool))
        if not supervised.any():
            raise ValueError("Mean supervision requires at least one unobserved target")
        mean_loss = F.mse_loss(predicted_mean[:, supervised], y0[:, supervised])
        if self.prior_loss_weight > 0.0:
            # Retain an identifiable task-independent prior while the adapter is
            # trained through held-out prediction error, never context fitting.
            prior = self.mean_predictor.prior(x_target)
            mean_loss = mean_loss + self.prior_loss_weight * F.mse_loss(prior[:, supervised], y0[:, supervised])
        diffusion_loss = mean_loss.new_zeros(())
        if self.training_stage != "mean":
            # The supervised mean head defines a fixed residual target. Diffusion
            # cannot improve its objective by moving the mean through either path.
            base_mean = predicted_mean.detach()
            residual = (y0 - base_mean) / self.residual_scale
            noisy_residual, noise = self.diffusion.q_sample(residual, timestep, noise=noise)
            prediction = self.denoiser(
                noisy_residual, x_target, timestep, context, base_mean,
            )
            target = self.diffusion.training_target(residual, noise, timestep)
            diffusion_loss = F.mse_loss(prediction, target)

        if self.training_stage == "mean":
            loss = self.mean_loss_weight * mean_loss
        elif self.training_stage == "residual":
            loss = self.diffusion_loss_weight * diffusion_loss
        else:
            loss = self.diffusion_loss_weight * diffusion_loss + self.mean_loss_weight * mean_loss
        return {
            'loss': loss,
            'diffusion_loss': diffusion_loss,
            'mean_loss': mean_loss
        }

    def _augment_training_task(self, task: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.training_stage != "residual" and (self.task_shift_std or self.task_scale_std):
            # A single transform applies to the ENTIRE training task. The model
            # must infer the changed response from observed labels only.
            task = dict(task)
            y = task["y"]
            shift = torch.randn((), device=y.device) * self.task_shift_std
            scale = (torch.randn((), device=y.device) * self.task_scale_std).exp()
            task["y"] = (y * scale + shift).clamp(0.0, 1.0)
        return task

    def training_task_loss(self, task: Mapping[str, Any]) -> Dict[str, Tensor]:
        task = self._augment_training_task(task)
        y = task["y"]
        context_indices, target_indices = self._draw_context_target(len(y), y.device)
        timestep = torch.randint(self.diffusion.steps, (1,), device=y.device)
        return self.loss_for_indices(task, context_indices, target_indices, timestep)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        task_outputs = [self.training_task_loss(task) for task in batch]
        loss = torch.stack([output["loss"] for output in task_outputs]).mean()
        diffusion_loss = torch.stack([output["diffusion_loss"] for output in task_outputs]).mean()
        mean_loss = torch.stack([output["mean_loss"] for output in task_outputs]).mean()
        self.log_dict(
            {
                "train/loss": loss,
                "train/diffusion_loss": diffusion_loss,
                "train/mean_loss": mean_loss,
            },
            on_step=True, on_epoch=False, prog_bar=True, batch_size=len(batch)
        )
        return loss

    def validation_task_loss(self, task: Mapping[str, Any], draw: int) -> Dict[str, Tensor]:
        y = task["y"]
        generator = torch.Generator(device=y.device)
        task_seed = int(hashlib.sha1(str(task["task_id"]).encode("utf-8")).hexdigest()[:8], 16)
        validation_seed = task_seed + draw * 1009
        generator.manual_seed(validation_seed)

        context_indices, target_indices = self._draw_context_target(len(y), y.device, generator)
        # Keep the context split, noise and timestep fixed across epochs.
        if self.validation_draws == 1:
            time_value = self.diffusion.steps // 2
        else:
            time_value = round(draw * (self.diffusion.steps - 1) / (self.validation_draws - 1))
        timestep = torch.tensor([time_value], dtype=torch.long, device=y.device)

        target_y = self._to_diffusion_y(y[target_indices]).unsqueeze(0)
        noise = torch.randn(target_y.shape, generator=generator, device=y.device, dtype=target_y.dtype)
        return self.loss_for_indices(task, context_indices, target_indices, timestep, noise)

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        task_outputs = [self.validation_task_loss(task, draw) for task in batch
            for draw in range(self.validation_draws)
        ]
        loss = torch.stack([output["loss"] for output in task_outputs]).mean()
        self.log_dict(
            {f"val/{key}": torch.stack([output[key] for output in task_outputs]).mean()
             for key in ("loss", "mean_loss", "diffusion_loss")},
            on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch),
        )
        if self.validation_context_percentages:
            mean_metrics = [self.validation_mean_metrics(task) for task in batch]
            self.log_dict(
                {f"val/{key}": torch.stack([row[key] for row in mean_metrics]).mean()
                 for key in mean_metrics[0]},
                on_step=False, on_epoch=True, batch_size=len(batch),
            )
        if self.validation_samples > 0 and self.training_stage != "mean":
            sample_metrics = [self.validation_sample_metrics(task) for task in batch]
            self.log_dict(
                {f"val/{key}": torch.stack([row[key] for row in sample_metrics]).mean()
                 for key in sample_metrics[0]},
                on_step=False, on_epoch=True, batch_size=len(batch),
            )
        return loss

    @torch.no_grad()
    def validation_mean_metrics(self, task: Mapping[str, Any]) -> Dict[str, Tensor]:
        """Equal-weight context levels, identical held-out points and query grid."""
        y = task["y"]
        seed = int(hashlib.sha1(str(task["task_id"]).encode()).hexdigest()[:8], 16) + 1543
        generator = torch.Generator(device=y.device).manual_seed(seed)
        permutation = torch.randperm(len(y), device=y.device, generator=generator)
        percentages = sorted(set([0.0, *self.validation_context_percentages]))
        counts = [min(max(self.min_context, round(len(y) * p / 100)), len(y) - 1) if p else 0
                  for p in percentages]
        probe = permutation[max(counts):]
        query = torch.arange(len(y), device=y.device)
        mse, mae = [], []
        prior_mse = None
        for count in counts:
            prediction = self.predict_task_mean(task, permutation[:count], query)[probe]
            error = prediction - y[probe, 0]
            if count == 0:
                prior_mse = error.square().mean()
            else:
                mse.append(error.square().mean())
                mae.append(error.abs().mean())
        context_mse = torch.stack(mse).mean() if mse else prior_mse
        return {"context_mse": context_mse,
                "context_mae": torch.stack(mae).mean() if mae else error.abs().mean(),
                "prior_mse": prior_mse, "context_gain_mse": prior_mse - context_mse}

    @torch.no_grad()
    def validation_sample_metrics(self, task: Mapping[str, Any]) -> Dict[str, Tensor]:
        """Check generation on held-out points, using validation data only."""
        y = task["y"]
        seed = int(hashlib.sha1(str(task["task_id"]).encode()).hexdigest()[:8], 16) + 7919
        generator = torch.Generator(device=y.device).manual_seed(seed)
        ratio = self.validation_context_percentage / 100.0 if any(self.context_ratios) else 0.0
        count = min(max(self.min_context, round(len(y) * ratio)), len(y) - 1) if ratio > 0 else 0
        permutation = torch.randperm(len(y), device=y.device, generator=generator)
        context_indices, target_indices = permutation[:count], permutation[count:]
        devices = [y.device.index] if y.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if y.is_cuda:
                torch.cuda.default_generators[y.device.index].manual_seed(seed)
            samples = self.sample_task(
                task, context_indices, target_indices, self.validation_samples,
                self.validation_sampling_steps, eta=float(self.hparams["diffusion_cfg"].get("ddim_eta", 1.0)),
            )
        truth = y[target_indices, 0]
        mean = self.predict_task_mean(task, context_indices, target_indices)
        error = samples.mean(dim=0) - truth
        return {
            "sample_mse": error.square().mean(),
            "sample_mae": error.abs().mean(),
            "base_mse": (mean - truth).square().mean(),
            "base_mae": (mean - truth).abs().mean(),
            "sample_boundary_fraction": ((samples == 0.0) | (samples == 1.0)).float().mean(),
        }

    def configure_optimizers(self):
        return torch.optim.AdamW(
            (parameter for parameter in self.parameters() if parameter.requires_grad),
            lr=self.learning_rate, weight_decay=self.weight_decay,
        )

    def _sampling_conditioning(
        self,
        task: Mapping[str, Any],
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
    ):
        x = self._encode_task_x(task)
        y = task["y"]
        context_indices = context_indices.to(y.device)
        target_indices = target_indices.to(y.device)
        context = None
        if context_indices.numel() > 0:
            context = self.context_encoder(
                x[context_indices].unsqueeze(0),
                self._to_diffusion_y(y[context_indices]).unsqueeze(0),
            )

        if self.inpaint_context and self.include_context_in_target:
            # Avoid duplicate tokens if callers already include context in targets.
            extra_context = context_indices[~torch.isin(context_indices, target_indices)]
            diffusion_indices = torch.cat([extra_context, target_indices])
            context_count = len(extra_context)
        else:
            diffusion_indices = target_indices
            context_count = 0
        x_target = x[diffusion_indices].unsqueeze(0)
        # One base prediction is shared by every joint residual draw.
        base_mean = self._predict_mean(
            x_target, context, x[context_indices].unsqueeze(0),
            self._to_diffusion_y(y[context_indices]).unsqueeze(0),
        )
        return x_target, context, base_mean, diffusion_indices, context_count

    @torch.no_grad()
    def predict_task_mean(
        self, task: Mapping[str, Any], context_indices: torch.Tensor, target_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Base predictor diagnostic, with the same attention set as generation."""
        _, _, base_mean, _, context_count = self._sampling_conditioning(task, context_indices, target_indices)
        return self._from_diffusion_y(base_mean)[0, context_count:, 0].clamp(0.0, 1.0)

    @torch.no_grad()
    def sample_task(
        self,
        task: Mapping[str, Any],
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
        num_samples: int,
        sampling_steps: int,
        eta: float = 1.0,
    ) -> torch.Tensor:
        """Draw complete, joint target yield functions with shape [S, N_target]."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        y = task["y"]
        context_indices = context_indices.to(y.device)
        x_target, context, base_mean, diffusion_indices, context_count = self._sampling_conditioning(
            task, context_indices, target_indices,
        )

        known_residual = None
        known_mask = None
        if self.inpaint_context and self.include_context_in_target:
            observed = torch.isin(diffusion_indices, context_indices)
            known_residual = torch.zeros_like(base_mean)
            # Read observed yields only. Target labels never condition generation.
            known_residual[:, observed] = (
                self._to_diffusion_y(y[diffusion_indices[observed]]).unsqueeze(0)
                - base_mean[:, observed]
            ) / self.residual_scale
            known_residual = known_residual.expand(num_samples, -1, -1)
            known_mask = observed.reshape(1, -1, 1).expand_as(known_residual)

        x_target = x_target.expand(num_samples, -1, -1)
        base_mean = base_mean.expand(num_samples, -1, -1)
        if context is not None:
            context = context.expand(num_samples, -1, -1)

        def denoise(noisy_residual: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            return self.denoiser(noisy_residual, x_target, timestep, context, base_mean)

        samples = self.diffusion.sample(
            denoise_fn=denoise,
            # Inpainting includes observed context points in target self-attention.
            # This matches the train-time set structure and clamps their diffusion path.
            shape=(num_samples, len(diffusion_indices), 1),
            device=y.device,
            sampling_steps=sampling_steps,
            eta=eta,
            known_y0=known_residual,
            known_mask=known_mask,
        )

        samples = self._from_diffusion_y(base_mean + self.residual_scale * samples)[:, context_count:]
        return samples.clamp(0.0, 1.0).squeeze(-1)
