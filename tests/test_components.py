"""Every from-scratch component is checked against PyTorch's built-in version."""

import torch
from torch import nn
from torch.nn import functional as F

from transformer import (GPT, GPTConfig, LayerNorm, MultiHeadAttention, PatchEmbedding, ViT,
                         causal_mask, scaled_dot_product_attention, sinusoidal_encoding)

torch.manual_seed(0)


def test_attention_matches_pytorch():
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    ours = scaled_dot_product_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(ours, ref, atol=1e-6)


def test_causal_attention_matches_pytorch():
    q, k, v = (torch.randn(2, 3, 6, 8) for _ in range(3))
    ours = scaled_dot_product_attention(q, k, v, mask=causal_mask(6))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, ref, atol=1e-6)


def test_attention_weights_rows_sum_to_one():
    q, k, v = (torch.randn(1, 4, 8) for _ in range(3))
    _, w = scaled_dot_product_attention(q, k, v, return_weights=True)
    assert torch.allclose(w.sum(-1), torch.ones(1, 4), atol=1e-6)


def test_multihead_matches_nn_multiheadattention():
    d, h = 16, 4
    ours = MultiHeadAttention(d, h)
    ref = nn.MultiheadAttention(d, h, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        ref.in_proj_bias.copy_(torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]))
        ref.out_proj.weight.copy_(ours.w_o.weight)
        ref.out_proj.bias.copy_(ours.w_o.bias)
    x = torch.randn(2, 7, d)
    mask = causal_mask(7)
    out_ours = ours(x, mask=mask)
    out_ref, _ = ref(x, x, x, attn_mask=~mask)  # PyTorch: True = blocked
    assert torch.allclose(out_ours, out_ref, atol=1e-5)


def test_layernorm_matches_pytorch():
    x = torch.randn(4, 10, 32)
    ours, ref = LayerNorm(32), nn.LayerNorm(32)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_sinusoidal_encoding_values():
    pe = sinusoidal_encoding(50, 16)
    assert pe.shape == (50, 16)
    assert torch.allclose(pe[0, 0::2], torch.zeros(8))   # sin(0) = 0
    assert torch.allclose(pe[0, 1::2], torch.ones(8))    # cos(0) = 1
    assert pe.abs().max() <= 1.0


def test_patch_embedding_matches_conv():
    pe = PatchEmbedding(img_size=8, patch=4, in_ch=3, d_model=10)
    conv = nn.Conv2d(3, 10, kernel_size=4, stride=4)
    with torch.no_grad():
        conv.weight.copy_(pe.proj.weight.view(10, 3, 4, 4))
        conv.bias.copy_(pe.proj.bias)
    x = torch.randn(2, 3, 8, 8)
    ref = conv(x).flatten(2).transpose(1, 2)
    assert torch.allclose(pe(x), ref, atol=1e-5)


def test_gpt_is_causal():
    """Changing a future token must not change predictions for earlier positions."""
    model = GPT(GPTConfig(vocab_size=20, block_size=16, d_model=32, n_heads=4, n_layers=2, dropout=0.0)).eval()
    a = torch.randint(0, 20, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % 20
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[:, :8], lb[:, :8], atol=1e-5)
    assert not torch.allclose(la[:, 8:], lb[:, 8:])


def test_gpt_can_overfit_one_batch():
    torch.manual_seed(1)
    model = GPT(GPTConfig(vocab_size=10, block_size=8, d_model=32, n_heads=2, n_layers=2, dropout=0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 10, (4, 8))
    y = torch.roll(x, -1, dims=1)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1


def test_vit_output_shape():
    model = ViT(img_size=8, patch=2, in_ch=1, n_classes=10, d_model=32, n_heads=4, n_layers=2)
    assert model(torch.randn(5, 1, 8, 8)).shape == (5, 10)
