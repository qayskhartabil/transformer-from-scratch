# Transformer from Scratch

> **A small transformer built in PyTorch one component at a time, with each piece checked against PyTorch's own implementation.**

Attention, multi-head attention, layer norm, positional encodings, a GPT-style decoder, and a Vision Transformer, all written from basic tensor operations. Every component has a unit test showing it produces the same output as the corresponding `torch.nn` module.

## What's inside

| File | What it implements |
|---|---|
| [`transformer/attention.py`](transformer/attention.py) | Scaled dot-product attention, causal mask, multi-head attention |
| [`transformer/layers.py`](transformer/layers.py) | LayerNorm, sinusoidal and learned positional encodings, feed-forward MLP, pre-norm transformer block |
| [`transformer/model.py`](transformer/model.py) | Decoder-only GPT with weight tying and sampling (`generate`) |
| [`transformer/vit.py`](transformer/vit.py) | Patch embedding and a Vision Transformer classifier with a [CLS] token |
| [`notebooks/01_attention_by_hand.ipynb`](notebooks/01_attention_by_hand.ipynb) | Attention computed step by step on a 3-token example, plus why the √d<sub>k</sub> scaling matters |
| [`tests/test_components.py`](tests/test_components.py) | Checks against `F.scaled_dot_product_attention`, `nn.MultiheadAttention`, `nn.LayerNorm`, and `nn.Conv2d` patch embedding, plus causality and overfitting tests |

## Results

### Character-level GPT on Tiny Shakespeare

818K parameters (4 layers, 4 heads, d<sub>model</sub> = 128, context 128). Trained for 2,000 steps on 2 CPU cores in about 13 minutes.

| | Train loss | Validation loss |
|---|---|---|
| Step 0 | 4.23 | 4.23 |
| Step 2,000 | 1.61 | **1.77** nats/char (≈ 2.56 bits/char) |

![Loss curve](results/char_lm_loss.svg)

A sample from the trained model (temperature 0.8, top-k 20). It has learned the play format, speaker names, line breaks, and English-like words, but not meaning:

```
SICINIUS:
Thy dang. So I fearful him will moon, he say,
I scome deal of with the me head,
As to burk your for good them made herst, do hearth
```

### Vision Transformer on 8×8 handwritten digits

102K parameters (2 layers, 4 heads, 2×2 patches → 16 tokens + [CLS]). Trained for 60 epochs on the scikit-learn digits dataset, with a 25% held-out test split: **95.8% test accuracy**.

**Ablation: attention heads × depth** (40 epochs, mean of 2 seeds):

![ViT ablation](results/vit_ablation.svg)

- **More heads help most when the model is shallow.** With one layer, accuracy rises from 73% with 1 head to 92% with 8 heads.
- **Two layers worked best for this tiny dataset.** Four layers did not improve on two within 40 epochs, which is consistent with a small dataset (1,347 training images) not rewarding extra depth.

## Run it

```bash
pip install -r requirements.txt
pytest -q                       # component tests
python train_char_lm.py         # downloads Tiny Shakespeare (public domain) to data/
python train_vit_digits.py      # main ViT + ablation, no download needed
python plot_results.py          # regenerate figures in results/
```

The scripts use a GPU automatically if one is available (for example in Google Colab), which makes the character model train in about a minute.

## Roadmap

- [x] Scaled dot-product attention, checked against PyTorch
- [x] Multi-head attention, positional encodings, layer norm, residual blocks
- [x] Decoder-only transformer trained as a character-level language model
- [x] Small Vision Transformer, trained on 8×8 digits
- [x] Ablation over attention heads and depth
- [x] Notebook working through attention by hand
- [ ] ViT on CIFAR-10 with a GPU
- [ ] Positional encoding ablation (learned vs. sinusoidal vs. none) for the language model

## License

MIT
