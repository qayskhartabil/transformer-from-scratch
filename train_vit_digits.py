"""Train a small Vision Transformer on the scikit-learn handwritten digits dataset
(8x8 grayscale, 1,797 images, bundled with scikit-learn so no download is needed),
plus a small ablation over the number of attention heads and layers.

Usage:
    python train_vit_digits.py              # main model + ablation
    python train_vit_digits.py --no-ablation
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

from transformer import ViT


def get_data(seed=0):
    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)[:, None]          # (N, 1, 8, 8) in [0, 1]
    xtr, xte, ytr, yte = train_test_split(x, d.target, test_size=0.25, random_state=seed, stratify=d.target)
    mean, std = xtr.mean(), xtr.std()
    to_t = lambda a: torch.tensor((a - mean) / std)
    return to_t(xtr), torch.tensor(ytr), to_t(xte), torch.tensor(yte)


def train_eval(heads=4, layers=2, d_model=64, epochs=60, seed=0, verbose=False):
    torch.manual_seed(seed)
    xtr, ytr, xte, yte = get_data()
    model = ViT(img_size=8, patch=2, in_ch=1, n_classes=10, d_model=d_model, n_heads=heads, n_layers=layers, dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n, bs = len(xtr), 64
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss, n_seen = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = xtr[idx]
            # light augmentation: random 1-pixel shifts
            if torch.rand(1).item() < 0.5:
                xb = torch.roll(xb, shifts=(int(torch.randint(-1, 2, (1,))), int(torch.randint(-1, 2, (1,)))), dims=(2, 3))
            loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            epoch_loss += loss.item() * len(idx)
            n_seen += len(idx)
        sched.step()
        if verbose and (ep + 1) % 10 == 0:
            print(f"epoch {ep + 1:3d}  mean train loss {epoch_loss / n_seen:.3f}", flush=True)
    model.eval()
    with torch.no_grad():
        acc = (model(xte).argmax(1) == yte).float().mean().item()
    return acc, sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    t0 = time.time()
    acc, params = train_eval(verbose=True)
    print(f"Main ViT (4 heads, 2 layers): test accuracy {acc:.4f}, {params:,} params ({time.time() - t0:.0f}s)")
    out = {"main": {"heads": 4, "layers": 2, "d_model": 64, "test_accuracy": acc, "params": params}}

    if not args.no_ablation:
        rows = []
        for heads in (1, 2, 4, 8):
            for layers in (1, 2, 4):
                accs = [train_eval(heads, layers, epochs=40, seed=s)[0] for s in (0, 1)]
                rows.append({"heads": heads, "layers": layers, "mean_acc": float(np.mean(accs)), "accs": accs})
                print(f"heads={heads} layers={layers}  acc={np.mean(accs):.4f}", flush=True)
        out["ablation"] = rows

    with open("results/vit_digits.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
