from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        if dimension < 4:
            raise ValueError("time embedding dimension must be at least 4")
        self.dimension = dimension

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = timesteps.float().unsqueeze(-1) * frequencies.unsqueeze(0)
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.dimension % 2:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return embedding


def transformer_encoder(hidden_dim: int, num_heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=hidden_dim,
        nhead=num_heads,
        dim_feedforward=4 * hidden_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    # Sets are processed without padding, so nested tensors provide no benefit.
    # Explicitly disabling them also avoids PyTorch's norm_first warning.
    return nn.TransformerEncoder(
        layer,
        num_layers=layers,
        norm=nn.LayerNorm(hidden_dim),
        enable_nested_tensor=False,
    )


class ContextEncoder(nn.Module):
    def __init__(self, x_dim: int, hidden_dim: int, num_heads: int, layers: int, dropout: float,
                 y_scale: float = 1.0):
        super().__init__()
        if y_scale <= 0:
            raise ValueError("context_y_scale must be positive")
        self.y_scale = y_scale
        self.token_mlp = nn.Sequential(
            nn.Linear(x_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.encoder = transformer_encoder(hidden_dim, num_heads, layers, dropout)

    def forward(self, x_context: torch.Tensor, y_context: torch.Tensor) -> torch.Tensor:
        tokens = self.token_mlp(torch.cat([x_context, y_context * self.y_scale], dim=-1))
        return self.encoder(tokens)


class ConditionalTargetDenoiser(nn.Module):
    def __init__(
        self,
        x_dim: int,
        hidden_dim: int,
        num_heads: int,
        target_layers: int,
        time_embedding_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_embedding_dim),
            nn.Linear(time_embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.target_mlp = nn.Sequential(
            nn.Linear(x_dim + 2 + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.self_attention = transformer_encoder(hidden_dim, num_heads, target_layers, dropout)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(
        self,
        noisy_residual: torch.Tensor,
        x_target: torch.Tensor,
        timesteps: torch.Tensor,
        context_representation: Optional[torch.Tensor],
        base_mean: torch.Tensor,
    ) -> torch.Tensor:
        time = self.time_embedding(timesteps).unsqueeze(1).expand(-1, x_target.size(1), -1)
        target = self.target_mlp(torch.cat([x_target, noisy_residual, base_mean, time], dim=-1))
        target = self.self_attention(target)
        if context_representation is None or context_representation.size(1) == 0:
            target = self.cross_norm(target)
        else:
            attended, _ = self.cross_attention(
                query=target,
                key=context_representation,
                value=context_representation,
                need_weights=False,
            )
            target = self.cross_norm(target + attended)
        target = target + self.feed_forward(target)
        return self.output(target)


class ContextResidualAdapter(nn.Module):
    """Learn a condition metric and propagate observed prior errors in one pass.

    Attention keys depend on X only; scalar residuals are its values. A uniform
    label shift therefore changes the global correction even before training.
    """

    def __init__(self, x_dim: int, hidden_dim: int, local: bool = True,
                 global_shrinkage: float = 4.0, local_shrinkage: float = 8.0):
        super().__init__()
        if min(global_shrinkage, local_shrinkage) <= 0:
            raise ValueError("Residual adapter shrinkage must be positive")
        self.metric = nn.Linear(x_dim, hidden_dim, bias=False)
        self.log_global_shrinkage = nn.Parameter(torch.tensor(math.log(global_shrinkage)))
        self.log_local_shrinkage = nn.Parameter(torch.tensor(math.log(local_shrinkage)))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.2)))
        self.local_logit = nn.Parameter(torch.tensor(0.0))
        self.local = local

    def forward(self, x_target: torch.Tensor, x_context: torch.Tensor,
                context_errors: torch.Tensor) -> torch.Tensor:
        count = context_errors.size(1)
        average = context_errors.mean(dim=1, keepdim=True)
        global_weight = count / (count + self.log_global_shrinkage.exp())
        correction = (global_weight * average).expand(-1, x_target.size(1), -1)
        if self.local:
            query = torch.nn.functional.normalize(self.metric(x_target), dim=-1)
            key = torch.nn.functional.normalize(self.metric(x_context), dim=-1)
            temperature = self.log_temperature.exp().clamp(min=0.01, max=10.0)
            weights = (query @ key.transpose(-1, -2) / temperature).softmax(dim=-1)
            local = weights @ (context_errors - average)
            local_weight = count / (count + self.log_local_shrinkage.exp())
            correction = correction + 2.0 * self.local_logit.sigmoid() * local_weight * local
        return correction


class ConditionalMeanPredictor(nn.Module):
    """Context-conditioned base mean for residual diffusion."""

    def __init__(self, x_dim: int, hidden_dim: int, num_heads: int, layers: int, dropout: float,
                 mode: str = "attention", target_self_attention: bool = True,
                 adapter_local: bool = True, global_shrinkage: float = 4.0,
                 local_shrinkage: float = 8.0):
        super().__init__()
        if mode not in {"attention", "context_residual"}:
            raise ValueError("mean_mode must be attention or context_residual")
        if mode == "context_residual" and target_self_attention:
            raise ValueError("context_residual mean requires pointwise queries (mean_target_self_attention=false)")
        self.mode = mode
        self.target_mlp = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.self_attention = (transformer_encoder(hidden_dim, num_heads, layers, dropout)
                               if target_self_attention else nn.Identity())
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        if mode == "context_residual":
            self.residual_adapter = ContextResidualAdapter(
                x_dim, hidden_dim, adapter_local, global_shrinkage, local_shrinkage,
            )

    def prior_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.self_attention(self.target_mlp(x)))

    def prior(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.prior_features(x))

    def forward(
        self,
        x_target: torch.Tensor,
        context_representation: Optional[torch.Tensor],
        x_context: Optional[torch.Tensor] = None,
        y_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.mode == "context_residual":
            prior = self.prior(x_target)
            if x_context is None or x_context.size(1) == 0:
                return prior
            if y_context is None:
                raise ValueError("Observed context yields are required for residual adaptation")
            errors = y_context - self.prior(x_context)
            return prior + self.residual_adapter(x_target, x_context, errors)
        target = self.self_attention(self.target_mlp(x_target))
        if context_representation is None or context_representation.size(1) == 0:
            return self.output(self.norm(target))
        attended, _ = self.cross_attention(
            query=target,
            key=context_representation,
            value=context_representation,
            need_weights=False,
        )
        return self.output(self.norm(target + attended))
