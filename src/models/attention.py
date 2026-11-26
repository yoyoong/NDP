"""Conditional denoiser with clean context and optional noisier auxiliary context.

NDP motivates exchangeable attention and shared denoising heads; DANP motivates
typed noisy auxiliary datasets. Chemical fields retain fixed semantic identities.
"""
from __future__ import annotations
import math
import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        if dimension < 4:
            raise ValueError("time_embedding_dim must be >= 4")
        self.dimension = dimension

    def forward(self, t):
        half = self.dimension // 2
        freq = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000) / (half - 1)))
        out = torch.cat([(t[:, None] * freq).sin(), (t[:, None] * freq).cos()], -1)
        return torch.nn.functional.pad(out, (0, self.dimension % 2))


class ResidualBlock(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(2 * hidden, hidden))

    def forward(self, x):
        return (x + self.net(x)) / math.sqrt(2)


class JointDenoiser(nn.Module):
    def __init__(self, core_dim, numeric_dim, vocab_sizes, hidden=128, heads=4,
                 layers=3, embedding_dim=16, dropout=0.0, target_attention=False,
                 auxiliary_context=True, yield_head="linear", context_y_scale=1.0,
                 context_layers=0):
        super().__init__()
        self.names = list(vocab_sizes)
        self.embeddings = nn.ModuleDict({n: nn.Embedding(k, embedding_dim) for n,k in vocab_sizes.items()})
        self.core = nn.Sequential(nn.Linear(core_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.input = nn.Linear(3 * numeric_dim + len(vocab_sizes) * (embedding_dim + 1), hidden)
        self.time = nn.Sequential(SinusoidalTimeEmbedding(hidden), nn.Linear(hidden, hidden), nn.SiLU())
        self.context_input = nn.Linear(numeric_dim + len(vocab_sizes) * embedding_dim, hidden)
        self.context_type = nn.Embedding(2, hidden)
        context_y_scale = float(context_y_scale)
        if not math.isfinite(context_y_scale) or context_y_scale < 0:
            raise ValueError("context_y_scale must be finite and nonnegative")
        if isinstance(context_layers, bool) or not isinstance(context_layers, int) or context_layers < 0:
            raise ValueError("context_layers must be a nonnegative integer")
        self.context_y_scale = float(context_y_scale)
        self.context_encoder = (nn.TransformerEncoder(nn.TransformerEncoderLayer(
            hidden, heads, dim_feedforward=2*hidden, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True), context_layers, enable_nested_tensor=False)
            if context_layers else None)
        self.blocks = nn.ModuleList([ResidualBlock(hidden, dropout) for _ in range(layers)])
        self.cross = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden)
        self.target_attention = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True) if target_attention else None
        self.auxiliary_context = auxiliary_context
        if yield_head not in {"linear", "mlp"}:
            raise ValueError("model.yield_head must be linear or mlp")
        self.yield_head_type = yield_head
        if yield_head == "linear":
            self.numeric_output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, numeric_dim))
        else:
            self.numeric_norm = nn.LayerNorm(hidden)
            self.continuous_output = nn.Linear(hidden, numeric_dim-1) if numeric_dim>1 else None
            self.yield_output = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.category_output = nn.ModuleDict({n: nn.Linear(hidden, k) for n,k in vocab_sizes.items()})

    @property
    def yield_head(self):
        return self.yield_output if self.yield_head_type == "mlp" else self.numeric_output[-1]

    def numeric_features(self, hidden):
        return self.numeric_norm(hidden) if self.yield_head_type == "mlp" else self.numeric_output[0](hidden)

    def category_features(self, categorical):
        return [self.embeddings[n](categorical[n]) for n in self.names]

    def encode_context(self, core, numeric, categorical):
        if self.context_y_scale != 1.0:
            numeric = torch.cat([numeric[...,:-1], numeric[...,-1:]*self.context_y_scale], -1)
        context = self.core(core) + self.context_input(torch.cat([numeric, *self.category_features(categorical)], -1)) + self.context_type.weight[0]
        return self.context_encoder(context) if self.context_encoder is not None else context

    def features(self, core, noisy_numeric, categorical, time, known_numeric,
                 numeric_mask, category_mask, context=None, auxiliary=None):
        h = self.core(core) + self.input(torch.cat([
            noisy_numeric, known_numeric, numeric_mask.to(noisy_numeric),
            *self.category_features(categorical), category_mask.to(noisy_numeric),
        ], -1)) + self.time(time)[:, None]
        for block in self.blocks:
            h = block(h)
        memories = []
        if context is not None and context.shape[1]:
            memories.append(context.expand(h.shape[0], -1, -1))
        if auxiliary is not None and self.auxiliary_context:
            # Built only from the current noisy state, including at inference.
            acore, anum, acat, atime = auxiliary
            memories.append(self.core(acore) + self.context_input(torch.cat([
                anum, *self.category_features(acat)], -1)) + self.time(atime)[:, None] + self.context_type.weight[1])
        if memories:
            memory = torch.cat(memories, 1)
            attended, _ = self.cross(h, memory, memory, need_weights=False)
            h = self.cross_norm(h + attended)
        if self.target_attention is not None:
            attended, _ = self.target_attention(h, h, h, need_weights=False)
            h = h + attended
        return h

    def forward(self, core, noisy_numeric, categorical, time, known_numeric,
                numeric_mask, category_mask, context=None, auxiliary=None):
        h = self.features(core, noisy_numeric, categorical, time, known_numeric,
                          numeric_mask, category_mask, context, auxiliary)
        if self.yield_head_type == "mlp":
            features = self.numeric_features(h)
            y = self.yield_output(features)
            numeric = torch.cat([self.continuous_output(features), y], -1) if self.continuous_output is not None else y
        else:
            numeric = self.numeric_output(h)
        return numeric, {n: self.category_output[n](h) for n in self.names}
