"""Gaussian diffusion of yield/continuous conditions and categorical diffusion.

The state contains the yield itself. There is no residual or learned mean shift.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from torch import nn


def extract(values, timesteps, target):
    return values[timesteps].reshape(len(timesteps), *([1] * (target.ndim - 1)))


class GaussianDiffusion(nn.Module):
    def __init__(self, steps=100, beta_start=1e-4, beta_end=0.02,
                 schedule="cosine", prediction_type="x0"):
        super().__init__()
        if steps < 2 or prediction_type not in {"x0", "epsilon", "v"}:
            raise ValueError("Require steps >= 2 and prediction_type in x0/epsilon/v")
        if schedule == "cosine":
            grid = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
            abar = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
            betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999).float()
        elif schedule == "linear" and 0 < beta_start <= beta_end < 1:
            betas = torch.linspace(beta_start, beta_end, steps)
        else:
            raise ValueError("Invalid diffusion schedule")
        self.steps, self.prediction_type = steps, prediction_type
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bars", (1 - betas).cumprod(0))
        if self.alpha_bars[-1] > 0.01:
            raise ValueError("Terminal alpha_bar must be <= .01 for standard-noise initialization")

    def q_sample(self, clean, timesteps, noise=None):
        noise = torch.randn_like(clean) if noise is None else noise
        a = extract(self.alpha_bars, timesteps, clean)
        return a.sqrt() * clean + (1 - a).sqrt() * noise, noise

    def training_target(self, clean, noise, timesteps):
        if self.prediction_type == "x0":
            return clean
        if self.prediction_type == "epsilon":
            return noise
        a = extract(self.alpha_bars, timesteps, clean)
        return a.sqrt() * noise - (1 - a).sqrt() * clean

    def model_predictions(self, noisy, timesteps, output):
        a = extract(self.alpha_bars, timesteps, noisy)
        if self.prediction_type == "x0":
            return output, (noisy - a.sqrt() * output) / (1 - a).sqrt()
        if self.prediction_type == "v":
            return a.sqrt() * noisy - (1 - a).sqrt() * output, (1 - a).sqrt() * noisy + a.sqrt() * output
        return (noisy - (1 - a).sqrt() * output) / a.sqrt(), output

    def schedule(self, sampling_steps=None):
        n = self.steps if sampling_steps is None else int(sampling_steps)
        if not 2 <= n <= self.steps:
            raise ValueError(f"sampling_steps must be in [2, {self.steps}]")
        return torch.linspace(self.steps - 1, 0, n, device=self.alpha_bars.device).round().long()

    def step(self, noisy, output, time, previous, eta=0.0):
        if not 0 <= eta <= 1:
            raise ValueError("eta must be in [0, 1]")
        t = torch.full((noisy.shape[0],), int(time), device=noisy.device, dtype=torch.long)
        clean, eps = self.model_predictions(noisy, t, output)
        if previous < 0:
            return clean
        a, ap = self.alpha_bars[time], self.alpha_bars[previous]
        sigma = eta * ((1 - ap) / (1 - a) * (1 - a / ap)).clamp_min(0).sqrt()
        result = ap.sqrt() * clean + (1 - ap - sigma.square()).clamp_min(0).sqrt() * eps
        return result + sigma * torch.randn_like(noisy) if eta else result

    @torch.no_grad()
    def sample(self, denoise_fn, shape, device, sampling_steps=None, eta=0.0):
        state = torch.randn(shape, device=device)
        times = self.schedule(sampling_steps).tolist()
        for i, t in enumerate(times):
            ts = torch.full((shape[0],), t, device=device, dtype=torch.long)
            state = self.step(state, denoise_fn(state, ts), t, times[i+1] if i+1 < len(times) else -1, eta)
        return state


def categorical_q_sample(clean, alpha_bar, classes):
    """q(c_t|c_0) = alpha_bar delta(c_0) + (1-alpha_bar) Uniform."""
    a = alpha_bar.reshape(-1, *([1] * (clean.ndim - 1)))
    return torch.where(torch.rand(clean.shape, device=clean.device) < a,
                       clean, torch.randint(classes, clean.shape, device=clean.device))


def categorical_posterior(current, clean_probabilities, alpha_t, alpha_previous):
    """Exact mixture sum_c0 q(c_s|c_t,c0) p_theta(c0|c_t), also for skipped steps.

    Normalize each c0 posterior BEFORE mixing; inserting soft x0 into q differs.
    """
    k = clean_probabilities.shape[-1]
    if float(alpha_previous) == 1.0:
        return clean_probabilities
    ratio = alpha_t / alpha_previous
    onehot = F.one_hot(current, k).to(clean_probabilities)
    likelihood = (1 - ratio) / k + ratio * onehot
    denom = (1 - alpha_t) / k + alpha_t * onehot
    weights = clean_probabilities / denom.clamp_min(1e-20)
    prior_mixture = (1 - alpha_previous) / k * weights.sum(-1, keepdim=True) + alpha_previous * weights
    posterior = likelihood * prior_mixture
    return posterior / posterior.sum(-1, keepdim=True).clamp_min(1e-20)


def categorical_step(current, logits, alpha_t, alpha_previous):
    probabilities = categorical_posterior(current, logits.softmax(-1), alpha_t, alpha_previous)
    return torch.multinomial(probabilities.reshape(-1, probabilities.shape[-1]), 1).reshape(current.shape)
