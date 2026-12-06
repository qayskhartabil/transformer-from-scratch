"""Attention from scratch.

Scaled dot-product attention:

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V

where M is 0 for allowed positions and -inf for masked ones. Dividing by
sqrt(d_k) keeps the dot products from growing with the head dimension, which
would otherwise push the softmax into regions with tiny gradients.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    return_weights: bool = False,
):
    """q, k, v: (..., seq, d). mask: bool tensor broadcastable to (..., seq_q, seq_k),
    True where attention is allowed."""
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ v
    return (out, weights) if return_weights else out


def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """Lower-triangular boolean mask: position i may attend to positions <= i."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


class MultiHeadAttention(nn.Module):
    """Multi-head attention with separate Q, K, V projections.

    Each head attends in its own d_model / n_heads dimensional subspace, so the
    model can track several kinds of relationships at once for the same cost as
    one full-width head.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_head).transpose(1, 2)  # (b, h, t, d_head)

    def forward(self, query, key=None, value=None, mask: Optional[torch.Tensor] = None):
        key = query if key is None else key
        value = key if value is None else value
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        out = scaled_dot_product_attention(q, k, v, mask=mask)
        b, h, t, d = out.shape
        out = out.transpose(1, 2).contiguous().view(b, t, h * d)
        return self.dropout(self.w_o(out))
