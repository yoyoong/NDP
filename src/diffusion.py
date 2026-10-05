from __future__ import annotations

import math
from typing import Callable, Optional

import torch
from torch import nn


def extract(values: torch.Tensor, timesteps: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    selected = values.gather(0, timesteps)
    return selected.reshape(timesteps.shape[0], *([1] * (target.ndim - 1)))


class GaussianDiffusion(nn.Module):
    """VP diffusion over a complete target yield vector.

    The denoiser sees all target points simultaneously; Gaussian noise is sampled
    per yield coordinate, while one diffusion time is shared by the function draw.
    """

    def __init__(
        self,
        steps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        schedule: str = "linear",
        clip_denoised: bool = True,
        data_min: float = -1.0,
        data_max: float = 1.0,
    ):
        super().__init__()
        if steps < 2:
            raise ValueError("diffusion steps must be at least 2")
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float32)
        elif schedule == "cosine":
            offset = 0.008
            grid = torch.linspace(0, steps, steps + 1, dtype=torch.float64) / steps
            alpha_bars = torch.cos(((grid + offset) / (1.0 + offset)) * math.pi / 2.0).square()
            alpha_bars = alpha_bars / alpha_bars[0]
            betas = (1.0 - alpha_bars[1:] / alpha_bars[:-1]).clamp(max=0.999).float()
        else:
            raise ValueError(f"Unknown VP schedule: {schedule!r}")
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.steps = steps
        self.clip_denoised = clip_denoised
        self.data_min = float(data_min)
        self.data_max = float(data_max)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def q_sample(self, y0: torch.Tensor, timesteps: torch.Tensor, noise: Optional[torch.Tensor] = None):
        noise = torch.randn_like(y0) if noise is None else noise
        alpha_bar = extract(self.alpha_bars, timesteps, y0)
        noisy = alpha_bar.sqrt() * y0 + (1.0 - alpha_bar).sqrt() * noise
        return noisy, noise

    def _sampling_schedule(self, sampling_steps: int, device: torch.device) -> torch.Tensor:
        sampling_steps = min(max(int(sampling_steps), 2), self.steps)
        # Rounding can duplicate points; unique keeps a valid monotonic subsequence.
        times = torch.linspace(0, self.steps - 1, sampling_steps, device=device).round().long()
        return torch.unique(times, sorted=True).flip(0)

    @torch.no_grad()
    def sample(
        self,
        denoise_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        shape: tuple[int, ...],
        device: torch.device,
        sampling_steps: Optional[int] = None,
        eta: float = 1.0,
        known_y0: Optional[torch.Tensor] = None,
        known_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        y = torch.randn(shape, device=device)
        times = self._sampling_schedule(sampling_steps or self.steps, device)
        known_noise = torch.randn_like(y) if known_y0 is not None else None
        for index, current in enumerate(times):
            if known_y0 is not None:
                if known_mask is None or known_y0.shape != y.shape or known_mask.shape != y.shape:
                    raise ValueError("known_y0 and known_mask must both match the sample shape")
                known_at_t = (
                    self.alpha_bars[current].sqrt() * known_y0
                    + (1.0 - self.alpha_bars[current]).sqrt() * known_noise
                )
                y = torch.where(known_mask, known_at_t, y)
            t = torch.full((shape[0],), int(current.item()), device=device, dtype=torch.long)
            predicted_noise = denoise_fn(y, t)
            alpha_bar = self.alpha_bars[current]
            predicted_y0 = (y - (1.0 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()
            if self.clip_denoised:
                predicted_y0 = predicted_y0.clamp(self.data_min, self.data_max)
            if index == len(times) - 1:
                y = predicted_y0
                continue
            previous = times[index + 1]
            alpha_bar_previous = self.alpha_bars[previous]
            sigma = eta * torch.sqrt(
                ((1.0 - alpha_bar_previous) / (1.0 - alpha_bar))
                * (1.0 - alpha_bar / alpha_bar_previous)
            )
            direction = torch.sqrt(torch.clamp(1.0 - alpha_bar_previous - sigma.square(), min=0.0))
            y = (
                alpha_bar_previous.sqrt() * predicted_y0
                + direction * predicted_noise
                + sigma * torch.randn_like(y)
            )
        if known_y0 is not None:
            y = torch.where(known_mask, known_y0, y)
        return y.clamp(self.data_min, self.data_max)
