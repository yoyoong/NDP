from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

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
        pointwise_mode: bool = False,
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
        )
        self.center_yields = bool(diffusion_cfg.get("center_yields", False))
        self.inpaint_context = bool(diffusion_cfg.get("inpaint_context", False))
        self.diffusion = GaussianDiffusion(
            steps=int(diffusion_cfg["steps"]),
            beta_start=float(diffusion_cfg["beta_start"]),
            beta_end=float(diffusion_cfg["beta_end"]),
            schedule=diffusion_cfg.get("schedule", "linear"),
            clip_denoised=bool(diffusion_cfg.get("clip_denoised", True)),
            data_min=-1.0 if self.center_yields else 0.0,
            data_max=1.0,
        )
        self.context_ratios = context_ratios
        self.min_context = int(min_context)
        self.include_context_in_target = bool(include_context_in_target)
        self.pointwise_mode = bool(pointwise_mode)
        self.learning_rate = float(training_cfg["lr"])
        self.weight_decay = float(training_cfg.get("weight_decay", 0.0))
        self.validation_draws = int(training_cfg.get("validation_draws", 1))
        self.mean_loss_weight = float(training_cfg.get("mean_loss_weight", 0.0))
        self.recenter_samples_to_mean = bool(diffusion_cfg.get("recenter_samples_to_mean", False))
        self.context_mean_shrinkage = float(diffusion_cfg.get("context_mean_shrinkage", 0.0))

    def _encode_task_x(self, task: Mapping[str, Any]) -> torch.Tensor:
        return self.condition_encoder(task["rxnfp"], task["categorical"], task["continuous"])

    def _encode_point_batch(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return self.condition_encoder(
            batch["rxnfp"], batch["categorical"], batch["continuous"]
        )

    def _to_diffusion_y(self, y: torch.Tensor) -> torch.Tensor:
        return y * 2.0 - 1.0 if self.center_yields else y

    def _from_diffusion_y(self, y: torch.Tensor) -> torch.Tensor:
        return (y + 1.0) / 2.0 if self.center_yields else y

    def _draw_context_target(self, count: int, device: torch.device):
        ratio_index = int(torch.randint(len(self.context_ratios), (1,), device=device).item())
        context_count = max(self.min_context, int(round(count * self.context_ratios[ratio_index])))
        context_count = min(context_count, count - 1)
        permutation = torch.randperm(count, device=device)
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
    ) -> Tensor | dict[str, Tensor]:
        x = self._encode_task_x(task)
        y = task["y"]
        x_context = x[context_indices].unsqueeze(0)
        y_context = self._to_diffusion_y(y[context_indices]).unsqueeze(0)
        x_target = x[target_indices].unsqueeze(0)
        y0 = self._to_diffusion_y(y[target_indices]).unsqueeze(0)
        noisy_y, noise = self.diffusion.q_sample(y0, timestep, noise=noise)
        context = (
            self.context_encoder(x_context, y_context)
            if context_indices.numel() > 0
            else None
        )
        predicted_noise = self.denoiser(noisy_y, x_target, timestep, context)
        diffusion_loss = F.mse_loss(predicted_noise, noise)
        if self.mean_loss_weight <= 0.0:
            return diffusion_loss
        predicted_mean = self.mean_predictor(x_target, context) # Deterministic module
        mean_loss = F.mse_loss(predicted_mean, y0)

        loss = diffusion_loss + self.mean_loss_weight * mean_loss
        return {
            'loss': loss,
            'diffusion_loss': diffusion_loss,
            'mean_loss': mean_loss
        }

    def training_task_loss(self, task: Mapping[str, Any]) -> Tensor | dict[str, Tensor]:
        y = task["y"]
        if self.pointwise_mode:
            context_indices = torch.empty(0, dtype=torch.long, device=y.device)
            target_indices = torch.arange(len(y), device=y.device)
        else:
            context_indices, target_indices = self._draw_context_target(len(y), y.device)
        timestep = torch.randint(self.diffusion.steps, (1,), device=y.device)
        return self.loss_for_indices(task, context_indices, target_indices, timestep)

    def pointwise_loss(
        self,
        batch: Mapping[str, Any],
        timestep: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> Dict[str, Tensor]:
        """Vectorized no-context loss for independent reaction rows."""
        x = self._encode_point_batch(batch).unsqueeze(1)
        y0 = self._to_diffusion_y(batch["y"].reshape(-1, 1)).unsqueeze(1)
        noisy_y, noise = self.diffusion.q_sample(y0, timestep, noise=noise)
        predicted_noise = self.denoiser(noisy_y, x, timestep, None)
        diffusion_loss = F.mse_loss(predicted_noise, noise)
        if self.mean_loss_weight > 0.0:
            predicted_mean = self.mean_predictor(x, None)
            mean_loss = F.mse_loss(predicted_mean, y0)
        else:
            mean_loss = diffusion_loss.new_zeros(())
        return {
            "loss": diffusion_loss + self.mean_loss_weight * mean_loss,
            "diffusion_loss": diffusion_loss,
            "mean_loss": mean_loss,
        }

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        if self.pointwise_mode:
            batch_size = int(batch["y"].shape[0])
            timestep = torch.randint(
                self.diffusion.steps, (batch_size,), device=batch["y"].device
            )
            output = self.pointwise_loss(batch, timestep)
            self.log_dict(
                {
                    "train/loss": output["loss"],
                    "train/diffusion_loss": output["diffusion_loss"],
                    "train/mean_loss": output["mean_loss"],
                },
                on_step=True,
                on_epoch=False,
                prog_bar=True,
                batch_size=batch_size,
            )
            return output["loss"]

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

    def validation_task_loss(self, task: Mapping[str, Any], draw: int) -> Tensor | dict[str, Tensor]:
        y = task["y"]
        generator = torch.Generator(device=y.device)
        task_seed = int(str(task["task_id"]).split("_")[-1][:8], 16)
        validation_seed = task_seed + draw * 1009
        generator.manual_seed(validation_seed)

        context_indices, target_indices = self._draw_context_target(len(y), y.device)
        # 把validation timestep固定下来，让不同epoch的val/loss可直接比较
        if self.validation_draws == 1:
            time_value = self.diffusion.steps // 2
        else:
            time_value = round(draw * (self.diffusion.steps - 1) / (self.validation_draws - 1))
        timestep = torch.tensor([time_value], dtype=torch.long, device=y.device)

        target_y = self._to_diffusion_y(y[target_indices]).unsqueeze(0)
        noise = torch.randn(target_y.shape, generator=generator, device=y.device, dtype=target_y.dtype)
        return self.loss_for_indices(task, context_indices, target_indices, timestep, noise)

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        if self.pointwise_mode:
            batch_size = int(batch["y"].shape[0])
            timestep = torch.full(
                (batch_size,),
                self.diffusion.steps // 2,
                dtype=torch.long,
                device=batch["y"].device,
            )
            generator = torch.Generator(device=batch["y"].device)
            generator.manual_seed(17_029 + batch_idx)
            target_shape = (batch_size, 1, 1)
            noise = torch.randn(
                target_shape,
                generator=generator,
                device=batch["y"].device,
                dtype=batch["y"].dtype,
            )
            output = self.pointwise_loss(batch, timestep, noise)
            self.log(
                "val/loss",
                output["loss"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )
            return output["loss"]

        task_outputs = [self.validation_task_loss(task, draw) for task in batch
            for draw in range(self.validation_draws)
        ]
        loss = torch.stack([output["loss"] for output in task_outputs]).mean()
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch))
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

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
        x = self._encode_task_x(task)
        y = task["y"]
        context_indices = context_indices.to(y.device)
        target_indices = target_indices.to(y.device)
        context = None
        if context_indices.numel() > 0:
            context = self.context_encoder(
                x[context_indices].unsqueeze(0),
                self._to_diffusion_y(y[context_indices]).unsqueeze(0),
            ).expand(num_samples, -1, -1)

        if self.inpaint_context:
            diffusion_indices = torch.cat([context_indices, target_indices])
            context_count = len(context_indices)
        else:
            diffusion_indices = target_indices
            context_count = 0
        x_target = x[diffusion_indices].unsqueeze(0).expand(num_samples, -1, -1)

        known_y0 = None
        known_mask = None
        if self.inpaint_context:
            known_y0 = torch.zeros((num_samples, len(diffusion_indices), 1), device=y.device, dtype=y.dtype)
            known_y0[:, :context_count] = self._to_diffusion_y(y[context_indices]).unsqueeze(0)
            known_mask = torch.zeros_like(known_y0, dtype=torch.bool)
            known_mask[:, :context_count] = True

        def denoise(noisy_y: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            return self.denoiser(noisy_y, x_target, timestep, context)

        samples = self.diffusion.sample(
            denoise_fn=denoise,
            # Inpainting includes observed context points in target self-attention.
            # This matches the train-time set structure and clamps their diffusion path.
            shape=(num_samples, len(diffusion_indices), 1),
            device=y.device,
            sampling_steps=sampling_steps,
            eta=eta,
            known_y0=known_y0,
            known_mask=known_mask,
        )

        calibrated_mean = None
        if self.recenter_samples_to_mean:
            mean_context = context[:1] if context is not None else None
            deterministic_mean = self._from_diffusion_y(
                self.mean_predictor(x_target[:1], mean_context)
            )
            if self.inpaint_context:
                context_mean = deterministic_mean[:, :context_count]
                calibrated_mean = deterministic_mean[:, context_count:]
                if context_count > 0 and self.context_mean_shrinkage > 0.0:
                    residual = y[context_indices].unsqueeze(0) - context_mean
                    weight = context_count / (context_count + self.context_mean_shrinkage)
                    calibrated_mean = calibrated_mean + weight * residual.mean(dim=1, keepdim=True)
            else:
                calibrated_mean = deterministic_mean

        if self.inpaint_context:
            samples = samples[:, context_count:]
        samples = self._from_diffusion_y(samples)
        if calibrated_mean is not None:
            samples = samples - samples.mean(dim=0, keepdim=True) + calibrated_mean
        return samples.clamp(0.0, 1.0).squeeze(-1)

    @torch.no_grad()
    def sample_points(
        self,
        batch: Mapping[str, Any],
        num_samples: int,
        sampling_steps: int,
        eta: float = 1.0,
    ) -> torch.Tensor:
        """Sample independent row-level yields with shape [samples, batch]."""
        x = self._encode_point_batch(batch)
        batch_size = x.shape[0]
        x_target = (
            x.unsqueeze(0)
            .expand(num_samples, -1, -1)
            .reshape(num_samples * batch_size, 1, -1)
        )

        def denoise(noisy_y: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            return self.denoiser(noisy_y, x_target, timestep, None)

        samples = self.diffusion.sample(
            denoise_fn=denoise,
            shape=(num_samples * batch_size, 1, 1),
            device=x.device,
            sampling_steps=sampling_steps,
            eta=eta,
        )
        samples = self._from_diffusion_y(samples.reshape(num_samples, batch_size))
        if self.recenter_samples_to_mean:
            deterministic_mean = self._from_diffusion_y(
                self.mean_predictor(x.unsqueeze(1), None).reshape(batch_size)
            )
            samples = samples - samples.mean(dim=0, keepdim=True) + deterministic_mean
        return samples.clamp(0.0, 1.0)
