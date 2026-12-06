"""Vision Transformer (ViT): an image is split into patches, each patch becomes a
token, and a standard (non-causal) transformer encoder processes the sequence.
A learned [CLS] token's final state is used for classification."""

from __future__ import annotations

import torch
from torch import nn

from .layers import LayerNorm, TransformerBlock


class PatchEmbedding(nn.Module):
    """Cut a (B, C, H, W) image into non-overlapping p x p patches and project each
    flattened patch to d_model. Equivalent to a Conv2d with kernel = stride = p."""

    def __init__(self, img_size: int, patch: int, in_ch: int, d_model: int):
        super().__init__()
        if img_size % patch != 0:
            raise ValueError("img_size must be divisible by patch")
        self.patch = patch
        self.n_patches = (img_size // patch) ** 2
        self.proj = nn.Linear(in_ch * patch * patch, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch
        x = x.unfold(2, p, p).unfold(3, p, p)            # (b, c, h/p, w/p, p, p)
        x = x.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, c * p * p)
        return self.proj(x)                              # (b, n_patches, d_model)


class ViT(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, n_classes=10, d_model=128, n_heads=4, n_layers=4, dropout=0.1):
        super().__init__()
        self.patch_emb = PatchEmbedding(img_size, patch, in_ch, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, self.patch_emb.n_patches + 1, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln = LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_emb(x)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)
        x = self.drop(x + self.pos)
        for block in self.blocks:
            x = block(x)  # no mask: every patch can attend to every other patch
        return self.head(self.ln(x[:, 0]))
