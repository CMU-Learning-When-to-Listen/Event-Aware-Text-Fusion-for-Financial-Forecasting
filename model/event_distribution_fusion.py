"""Distributional price forecasting with optional event-token early fusion.

Text embeddings are supplied by a frozen external encoder. No target or future
outcome is accepted. Masks use True for padding. All forecasts are in basis
points, using per-horizon positive scales fitted on training data only.
"""
from __future__ import annotations

import math
import copy
import torch
from torch import nn
from torch.nn import functional as F
from model.prediction_token_transformer import PredictionTokenTransformer


class DistributionPriceTransformer(nn.Module):
    """Four-block price backbone with ordered q10/median/q90 readouts."""

    def __init__(self, target_scales, *, d_model=128, nhead=4, dim_feedforward=512, dropout=.1):
        super().__init__()
        scales = torch.as_tensor(target_scales, dtype=torch.float32)
        if scales.shape != (6,) or not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError('target_scales must contain six finite positive fit-only scales')
        self.register_buffer('target_scales', scales)
        self.backbone = PredictionTokenTransformer(d_model=d_model, depth=4, nhead=nhead,
                                                    dim_feedforward=dim_feedforward, dropout=dropout)
        # Reuse the original shared scalar readout as the median head.
        self.width_head = nn.Linear(d_model, 2)

    def distribution(self, hidden):
        median = self.backbone.readout(hidden).squeeze(-1) * self.target_scales
        widths = F.softplus(self.width_head(hidden)) * self.target_scales[:, None]
        return median, widths

    @staticmethod
    def pack(median, widths, hidden):
        return {'median': median, 'quantiles': torch.stack((median - widths[..., 0], median,
                                                             median + widths[..., 1]), dim=-1),
                'price_hidden': hidden}

    def forward(self, history, past_minutes):
        hidden = self.backbone.encode(history, past_minutes)[:, history.shape[-1]:]
        median, widths = self.distribution(hidden)
        return self.pack(median, widths, hidden)


def sinusoidal(values, width):
    """Fixed continuous positional embedding; order and age have separate channels."""
    frequencies = torch.exp(-math.log(10000.) * torch.arange(0, width, 2, device=values.device,
                                                               dtype=torch.float32) / width)
    phase = values.float().unsqueeze(-1) * frequencies
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class JointEarlyFusion(nn.Module):
    """Shared price blocks with event tokens inserted after block two.

    Text tensors are [B,N,1024], masks [B,N] (True=padding), and ages [B,N]
    in caller-defined, consistently scaled time units. Order is the supplied
    sequence order in each source. `metadata_only=True` keeps the exact token
    layout, ages, masks and metadata while replacing semantic vectors with zero.
    Availability flags, if desired, belong in the 15 metadata features and must
    be supplied identically in both arms. The price foundation is immutable; two copied tail blocks adapt to events.
    Metadata-only and real-text arms preserve identical slots, masks and ages.
    """

    def __init__(self, target_scales, *, d_model=128, nhead=4, dim_feedforward=512, dropout=.1, foundation=None):
        super().__init__()
        if foundation is None:
            self.price = DistributionPriceTransformer(target_scales, d_model=d_model, nhead=nhead,
                                                      dim_feedforward=dim_feedforward, dropout=dropout)
        else:
            if not isinstance(foundation, DistributionPriceTransformer):
                raise TypeError('foundation must be a DistributionPriceTransformer')
            if not torch.equal(foundation.target_scales.cpu(), torch.as_tensor(target_scales, dtype=torch.float32).cpu()):
                raise ValueError('foundation target scales mismatch')
            self.price = copy.deepcopy(foundation)
            d_model = self.price.backbone.d_model
        self.event_tail = copy.deepcopy(self.price.backbone.layers[2:])
        for param in self.price.parameters(): param.requires_grad_(False)
        self.price.eval()
        self.text_projection = nn.Sequential(nn.Linear(1024, 16), nn.Linear(16, d_model))
        self.metadata_projection = nn.Sequential(nn.Linear(15, 32), nn.GELU(), nn.Linear(32, d_model))
        # 0 metadata, 1 current text, 2 past text; order and age are fixed PE.
        self.source_embedding = nn.Embedding(3, d_model)
        self.order_projection = nn.Linear(d_model, d_model, bias=False)
        self.age_projection = nn.Linear(d_model, d_model, bias=False)
        self.residual_head = nn.Linear(d_model, 1)
        self.width_modulation = nn.Linear(d_model, 2)
        nn.init.zeros_(self.residual_head.weight); nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.width_modulation.weight); nn.init.zeros_(self.width_modulation.bias)

    def train(self, mode=True):
        """The frozen price foundation remains deterministic even during adaptation."""
        super().train(mode)
        self.price.eval()
        return self

    def price_only(self, history, past_minutes):
        with torch.no_grad():
            return self.price(history, past_minutes)

    def dense_replay(self, history, past_minutes, metadata, current_embeddings, current_padding_mask,
                     past_embeddings, past_padding_mask, current_age, past_age):
        """Apply the adapted tail/heads with null metadata and semantics, preserving slots and masks."""
        return self(history, past_minutes, torch.zeros_like(metadata), current_embeddings,
                    current_padding_mask, past_embeddings, past_padding_mask, current_age, past_age,
                    metadata_only=True)

    @staticmethod
    def attention_mask(past_length, event_length, future_length, device):
        """Observed (price and event) queries cannot attend to future keys."""
        observed = past_length + event_length
        mask = torch.zeros(observed + future_length, observed + future_length, dtype=torch.bool, device=device)
        mask[:observed, observed:] = True
        return mask

    def _text_tokens(self, embeddings, padding, age, source, metadata_only):
        b, n, dim = embeddings.shape
        if dim != 1024 or padding.shape != (b, n) or padding.dtype != torch.bool or age.shape != (b, n):
            raise ValueError('text requires [B,N,1024], boolean [B,N] mask, and [B,N] age')
        # Remove invalid values before the projection so even NaNs in padded slots cannot leak.
        vectors = embeddings.masked_fill(padding.unsqueeze(-1), 0)
        age = age.masked_fill(padding, 0)
        if metadata_only: vectors = torch.zeros_like(vectors)
        order = torch.arange(n, device=embeddings.device, dtype=torch.float32).expand(b, -1)
        source_id = torch.full((b, n), source, device=embeddings.device, dtype=torch.long)
        return (self.text_projection(vectors) + self.source_embedding(source_id)
                + self.order_projection(sinusoidal(order, self.price.backbone.d_model))
                + self.age_projection(sinusoidal(age, self.price.backbone.d_model)))

    def forward(self, history, past_minutes, metadata, current_embeddings, current_padding_mask,
                past_embeddings, past_padding_mask, current_age, past_age, *, metadata_only=False):
        b, _, length = history.shape
        if metadata.shape != (b, 15): raise ValueError('metadata must be [B,15]')
        for x in (current_embeddings, past_embeddings):
            if x.ndim != 3 or x.shape[0] != b: raise ValueError('text batch mismatch')
        backbone = self.price.backbone
        # The first two blocks use precisely the original price attention mask.
        past = backbone.input_embedding(history.transpose(1, 2))
        past = past + backbone.time_embedding(past_minutes).to(past.dtype)
        future = backbone.prediction_token.expand(b, len(backbone.future_minutes), -1)
        future = future + backbone.time_embedding(backbone.future_minutes).to(past.dtype).unsqueeze(0)
        hidden = torch.cat((past, future), dim=1)
        initial_mask = backbone.attention_mask(length, len(backbone.future_minutes), history.device)
        with torch.no_grad():
            for layer in backbone.layers[:2]: hidden = layer(hidden, src_mask=initial_mask)
        current = self._text_tokens(current_embeddings, current_padding_mask, current_age, 1, metadata_only)
        prior = self._text_tokens(past_embeddings, past_padding_mask, past_age, 2, metadata_only)
        meta = self.metadata_projection(metadata).unsqueeze(1) + self.source_embedding.weight[0].view(1, 1, -1)
        event = torch.cat((meta, current, prior), dim=1)
        joint = torch.cat((hidden[:, :length], event, hidden[:, length:]), dim=1)
        pad = torch.cat((torch.zeros((b, length + 1), dtype=torch.bool, device=history.device),
                         current_padding_mask, past_padding_mask,
                         torch.zeros((b, len(backbone.future_minutes)), dtype=torch.bool, device=history.device)), dim=1)
        mask = self.attention_mask(length, event.shape[1], len(backbone.future_minutes), history.device)
        for layer in self.event_tail: joint = layer(joint, src_mask=mask, src_key_padding_mask=pad)
        joint_future = backbone.final_norm(joint[:, -len(backbone.future_minutes):])
        # Compute the full price path independently, preserving exact initialization equality in eval.
        price = self.price_only(history, past_minutes)
        with torch.no_grad():
            _, base_widths = self.price.distribution(price['price_hidden'])
        scale = base_widths.mean(dim=-1).detach()
        median = price['median'] + scale * torch.tanh(self.residual_head(joint_future).squeeze(-1))
        widths = base_widths * torch.exp(torch.tanh(self.width_modulation(joint_future)))
        result = self.price.pack(median, widths, price['price_hidden'])
        result['joint_hidden'] = joint_future
        return result
