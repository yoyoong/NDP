from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn


def extract(values: torch.Tensor, timesteps: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return values.gather(0, timesteps).reshape(timesteps.shape[0], *([1] * (target.ndim - 1)))


class GaussianDiffusion(nn.Module):
    """VP residual diffusion; epsilon loss with a direct or preconditioned head."""

    def __init__(self, steps: int = 1000, beta_start: float = 1e-4,
                 beta_end: float = 0.02, schedule: str = "linear",
                 prediction_type: str = "epsilon"):
        super().__init__()
        if steps < 2:
            raise ValueError("diffusion.steps must be at least 2")
        if prediction_type not in {"epsilon", "v"}:
            raise ValueError("diffusion.prediction_type must be epsilon or v")
        self.prediction_type = prediction_type
        if schedule == "linear":
            if not 0 < beta_start <= beta_end < 1:
                raise ValueError("Require 0 < beta_start <= beta_end < 1")
            betas = torch.linspace(beta_start, beta_end, steps)
        elif schedule == "cosine":
            grid = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
            alpha_bars = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
            alpha_bars = alpha_bars / alpha_bars[0]
            betas = (1 - alpha_bars[1:] / alpha_bars[:-1]).clamp(max=0.999).float()
        else:
            raise ValueError("diffusion.schedule must be linear or cosine")
        self.steps = steps
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1 - betas)
        self.register_buffer("alpha_bars", torch.cumprod(1 - betas, dim=0))

    def q_sample(self, residual: torch.Tensor, timesteps: torch.Tensor,
                 noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn_like(residual) if noise is None else noise
        alpha = extract(self.alpha_bars, timesteps, residual)
        return alpha.sqrt() * residual + (1 - alpha).sqrt() * noise, noise

    def model_predictions(self, noisy: torch.Tensor, timesteps: torch.Tensor,
                          output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = extract(self.alpha_bars, timesteps, noisy)
        if self.prediction_type == "v":
            # Epsilon is predicted with an analytic skip connection. Recovering
            # the clean residual uses the same rotation, with no 1/sqrt(alpha)
            # amplification. The training objective is still epsilon MSE.
            clean = alpha.sqrt() * noisy - (1 - alpha).sqrt() * output
            epsilon = (1 - alpha).sqrt() * noisy + alpha.sqrt() * output
            return clean, epsilon
        return (noisy - (1 - alpha).sqrt() * output) / alpha.sqrt(), output

    @torch.no_grad()
    def sample(self, denoise_fn: Callable, shape: tuple[int, ...], device: torch.device,
               sampling_steps: int | None = None, eta: float = 0.0) -> torch.Tensor:
        """DDIM updates; eta=1 with every time step gives DDPM posterior sampling."""
        sampling_steps = self.steps if sampling_steps is None else int(sampling_steps)
        if not 2 <= sampling_steps <= self.steps:
            raise ValueError(f"sampling_steps must lie in [2, {self.steps}]")
        if not 0 <= eta <= 1:
            raise ValueError("ddim_eta must lie in [0, 1]")
        times = torch.linspace(0, self.steps - 1, sampling_steps, device=device).round().long().flip(0)
        residual = torch.randn(shape, device=device)
        for index, time in enumerate(times):
            timesteps = time.expand(shape[0])
            clean, epsilon = self.model_predictions(residual, timesteps, denoise_fn(residual, timesteps))
            if index == len(times) - 1:
                return clean
            alpha = self.alpha_bars[time]
            previous_alpha = self.alpha_bars[times[index + 1]]
            sigma = eta * ((1 - previous_alpha) / (1 - alpha) * (1 - alpha / previous_alpha)).clamp_min(0).sqrt()
            direction = (1 - previous_alpha - sigma.square()).clamp_min(0).sqrt() * epsilon
            residual = previous_alpha.sqrt() * clean + direction
            if eta:
                residual = residual + sigma * torch.randn_like(residual)
        raise RuntimeError("Empty sampling schedule")
