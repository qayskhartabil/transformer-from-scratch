"""Building blocks: layer norm, positional encodings, feed-forward, transformer block."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn

from .attention import MultiHeadAttention


class LayerNorm(nn.Module):
    """y = gamma * (x - mean) / sqrt(var + eps) + beta, over the last dimension.

    Uses the biased variance (divide by n), matching torch.nn.LayerNorm.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


def sinusoidal_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)),  PE[pos, 2i+1] = cos(pos / 10000^(2i/d)).

    Each dimension is a sinusoid with a different wavelength, so relative
    offsets correspond to fixed linear transformations of the encoding.
    """
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class PositionalEncoding(nn.Module):
    """Adds position information. kind: 'sinusoidal', 'learned', or 'none'."""

    def __init__(self, max_len: int, d_model: int, kind: str = "learned"):
        super().__init__()
        self.kind = kind
        if kind == "learned":
            self.table = nn.Embedding(max_len, d_model)
        elif kind == "sinusoidal":
            self.register_buffer("table_fixed", sinusoidal_encoding(max_len, d_model), persistent=False)
        elif kind != "none":
            raise ValueError("kind must be 'sinusoidal', 'learned', or 'none'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if self.kind == "learned":
            return x + self.table(torch.arange(t, device=x.device))
        if self.kind == "sinusoidal":
            return x + self.table_fixed[:t]
        return x


class FeedForward(nn.Module):
    """Position-wise MLP: Linear(d -> 4d), GELU, Linear(4d -> d)."""

    def __init__(self, d_model: int, d_ff: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm block:  x = x + MHA(LN(x));  x = x + FFN(LN(x)).

    Pre-norm (normalizing before each sublayer) trains more stably than the
    original post-norm arrangement, especially without learning-rate warmup.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout=dropout)

    def forward(self, x, mask: Optional[torch.Tensor] = None):
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.ffn(self.ln2(x))
        return x
