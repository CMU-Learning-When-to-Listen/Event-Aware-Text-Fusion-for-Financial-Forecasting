"""Shared residual readers for already price-conditioned future tokens.

These modules do not load backbones, fit scalers, construct targets or select
checkpoints. The runner controls units and whether price features are frozen.
"""
import math
import torch
from torch import nn
from .compact_return import JointResidualHead


def validate_queries(queries, price_dim):
    if queries.ndim != 3 or queries.shape[-1] != price_dim or not torch.isfinite(queries).all():
        raise ValueError('Expected finite [batch, future_positions, price_dim] queries')


class ForecastJointMLP(nn.Module):
    """The existing joint MLP, shared over all price-conditioned positions."""
    def __init__(self, price_dim=128, text_dim=1024, text_width=32, hidden_width=32):
        super().__init__()
        self.price_dim, self.text_dim = price_dim, text_dim
        self.head = JointResidualHead(price_dim, text_dim, 1, text_width, hidden_width, 1)

    def forward(self, queries, text):
        validate_queries(queries, self.price_dim)
        if text.shape != (len(queries), self.text_dim) or not torch.isfinite(text).all():
            raise ValueError('Expected finite pooled text aligned with price queries')
        batch, horizons, _ = queries.shape
        expanded = text[:, None].expand(-1, horizons, -1)
        return self.head(queries.reshape(-1, self.price_dim),
                         expanded.reshape(-1, self.text_dim)).reshape(batch, horizons)


class PriceQueryTextResidual(nn.Module):
    """One price-query cross-attention block, ordered chunks and public age.

    available=True denotes a text chunk already available at the decision.
    Negative age on an available chunk fails. No-text rows return exactly zero
    correction. Padded values/metadata cannot affect output, including NaN pads.
    """
    def __init__(self, price_dim=128, text_dim=1024, d_model=128, nhead=4,
                 hidden_width=32, dropout=.1):
        super().__init__()
        if d_model % 2 or d_model % nhead:
            raise ValueError('Reader width must be even and divisible by heads')
        self.price_dim, self.text_dim = price_dim, text_dim
        self.query_projection = nn.Linear(price_dim, d_model)
        self.text_projection = nn.Linear(text_dim, d_model)
        self.query_norm, self.text_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(price_dim + d_model, hidden_width),
                                     nn.GELU(), nn.Linear(hidden_width, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer('frequencies', torch.exp(
            -math.log(10000.) * torch.arange(0, d_model, 2).float() / d_model))

    def positional_encoding(self, value):
        phase = value.float().unsqueeze(-1) * self.frequencies
        return torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(-2)

    def forward(self, queries, chunks, available, chunk_order, age_minutes):
        validate_queries(queries, self.price_dim)
        if chunks.ndim != 3 or chunks.shape[0] != len(queries) or chunks.shape[-1] != self.text_dim:
            raise ValueError('Expected aligned [batch, chunks, text_dim] text')
        shape = chunks.shape[:2]
        if available.dtype != torch.bool or available.shape != shape:
            raise ValueError('Expected boolean available mask matching text chunks')
        if chunk_order.shape != shape or age_minutes.shape != shape:
            raise ValueError('Chunk order/age must match text chunks')
        if (not torch.isfinite(chunks[available]).all()
                or not torch.isfinite(chunk_order[available]).all()
                or not torch.isfinite(age_minutes[available]).all()
                or (chunk_order[available] < 0).any() or (age_minutes[available] < 0).any()):
            raise ValueError('Available text must be finite, ordered and not from the future')
        if not chunks.shape[1]:
            return queries.new_zeros(queries.shape[:2])
        active = available.any(dim=1)
        safe_available = available.clone()
        safe_available[~active, 0] = True  # Avoid an all-masked attention softmax.
        safe_text = torch.where(available[..., None], chunks, torch.zeros_like(chunks))
        order = torch.where(available, chunk_order, torch.zeros_like(chunk_order))
        age = torch.where(available, age_minutes, torch.zeros_like(age_minutes))
        encoded = self.text_projection(safe_text)
        encoded = self.text_norm(encoded + self.positional_encoding(order).to(encoded.dtype)
                                 + self.positional_encoding(age / 60).to(encoded.dtype))
        query = self.query_norm(self.query_projection(queries))
        context, _ = self.attention(query, encoded, encoded,
                                    key_padding_mask=~safe_available, need_weights=False)
        correction = self.readout(torch.cat([queries, context], dim=-1)).squeeze(-1)
        return correction * active[:, None].to(correction.dtype)
