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
    def __init__(self, x_dim: int, hidden_dim: int, num_heads: int, layers: int, dropout: float):
        super().__init__()
        self.token_mlp = nn.Sequential(
            nn.Linear(x_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.encoder = transformer_encoder(hidden_dim, num_heads, layers, dropout)

    def forward(self, x_context: torch.Tensor, y_context: torch.Tensor) -> torch.Tensor:
        tokens = self.token_mlp(torch.cat([x_context, y_context], dim=-1))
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
            nn.Linear(x_dim + 1 + hidden_dim, hidden_dim),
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
        noisy_y: torch.Tensor,
        x_target: torch.Tensor,
        timesteps: torch.Tensor,
        context_representation: Optional[torch.Tensor],
    ) -> torch.Tensor:
        time = self.time_embedding(timesteps).unsqueeze(1).expand(-1, x_target.size(1), -1)
        target = self.target_mlp(torch.cat([x_target, noisy_y, time], dim=-1))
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


class ConditionalMeanPredictor(nn.Module):
    """Deterministic neural-process mean used to anchor diffusion samples."""

    def __init__(self, x_dim: int, hidden_dim: int, num_heads: int, layers: int, dropout: float):
        super().__init__()
        self.target_mlp = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.self_attention = transformer_encoder(hidden_dim, num_heads, layers, dropout)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x_target: torch.Tensor,
        context_representation: Optional[torch.Tensor],
    ) -> torch.Tensor:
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
