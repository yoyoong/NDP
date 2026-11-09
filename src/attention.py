from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        if dimension < 4:
            raise ValueError("time_embedding_dim must be at least 4")
        self.dimension = dimension

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / (half - 1)
        )
        angles = timesteps.float().unsqueeze(-1) * frequencies
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return torch.nn.functional.pad(embedding, (0, self.dimension % 2))


def transformer_encoder(hidden_dim: int, num_heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    if layers < 1:
        raise ValueError("Attention layer counts must be positive")
    layer = nn.TransformerEncoderLayer(
        d_model=hidden_dim, nhead=num_heads, dim_feedforward=4 * hidden_dim,
        dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, num_layers=layers, norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False,
    )


class ContextEncoder(nn.Module):
    """Encode the observed (X_C, Y_C) set, without positional embeddings."""

    def __init__(self, x_dim: int, hidden_dim: int, num_heads: int, layers: int, dropout: float,
                 y_scale: float = 1.0):
        super().__init__()
        if not math.isfinite(y_scale) or y_scale <= 0:
            raise ValueError("model.context_y_scale must be finite and positive")
        self.y_scale = y_scale
        self.token_mlp = nn.Sequential(
            nn.Linear(x_dim + 1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.encoder = transformer_encoder(hidden_dim, num_heads, layers, dropout)

    def forward(self, x_context: torch.Tensor, y_context: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.token_mlp(torch.cat([x_context, y_context * self.y_scale], dim=-1)))


class ConditionalMeanPredictor(nn.Module):
    """ANP cross-attention mean mu_T = g(X_T, H_C)."""

    def __init__(self, x_dim: int, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.target_mlp = nn.Sequential(
            nn.Linear(x_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1),
        )

    def features(self, x_target: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        """Encode target queries for the mean output head and context adaptation."""
        target = self.target_mlp(x_target)
        if context is not None and context.size(1):
            attended, _ = self.cross_attention(target, context, context, need_weights=False)
            target = target + attended
        # K=0 uses the same predictor with no cross-attention contribution.
        return self.norm(target)

    def forward(self, x_target: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        return self.output(self.features(x_target, context))


class ConditionalTargetDenoiser(nn.Module):
    """Conditional head for (Delta_t, t, X_T, H_C, mu_T).

    GaussianDiffusion converts its output to epsilon and the clean residual.
    """

    def __init__(self, x_dim: int, hidden_dim: int, num_heads: int, target_layers: int,
                 time_embedding_dim: int, dropout: float):
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_embedding_dim), nn.Linear(time_embedding_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.target_mlp = nn.Sequential(
            nn.Linear(x_dim + 2 + hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.self_attention = transformer_encoder(hidden_dim, num_heads, target_layers, dropout)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, noisy_residual: torch.Tensor, x_target: torch.Tensor, timesteps: torch.Tensor,
                context_representation: torch.Tensor | None, base_mean: torch.Tensor) -> torch.Tensor:
        time = self.time_embedding(timesteps).unsqueeze(1).expand(-1, x_target.size(1), -1)
        target = self.target_mlp(torch.cat([x_target, noisy_residual, base_mean, time], dim=-1))
        target = self.self_attention(target)
        if context_representation is not None and context_representation.size(1):
            attended, _ = self.cross_attention(
                target, context_representation, context_representation, need_weights=False,
            )
            target = target + attended
        target = self.cross_norm(target)
        return self.output(target + self.feed_forward(target))
