"""Train a small character-level GPT on Tiny Shakespeare.

Usage:
    python train_char_lm.py                    # default run
    python train_char_lm.py --steps 300 --pos sinusoidal --tag sin
Data: downloads Tiny Shakespeare (public domain) to data/ if missing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request

import torch

from transformer import GPT, GPTConfig

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(path="data/tinyshakespeare.txt") -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    with open(path, encoding="utf-8") as f:
        return f.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos", default="learned", choices=["learned", "sinusoidal", "none"])
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = load_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]

    def batch(split):
        src = train if split == "train" else val
        ix = torch.randint(len(src) - args.block - 1, (args.batch,))
        x = torch.stack([src[i:i + args.block] for i in ix])
        y = torch.stack([src[i + 1:i + args.block + 1] for i in ix])
        return x.to(device), y.to(device)

    cfg = GPTConfig(vocab_size=len(chars), block_size=args.block, d_model=args.d_model,
                    n_heads=args.heads, n_layers=args.layers, dropout=0.1, pos_encoding=args.pos)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))

    @torch.no_grad()
    def evaluate(iters=20):
        model.eval()
        out = {}
        for split in ("train", "val"):
            out[split] = sum(model(*batch(split))[1].item() for _ in range(iters)) / iters
        model.train()
        return out

    history = []
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            losses = evaluate()
            history.append({"step": step, **losses})
            print(f"step {step:5d}  train {losses['train']:.3f}  val {losses['val']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if step == args.steps:
            break
        _, loss = model(*batch("train"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    os.makedirs("results", exist_ok=True)
    model.eval()
    torch.manual_seed(0)
    start = torch.tensor([[stoi["\n"]]], device=device)
    sample = "".join(itos[i] for i in model.generate(start, 600, temperature=0.8, top_k=20)[0].tolist())
    with open(f"results/char_lm_{args.tag}_sample.txt", "w") as f:
        f.write(sample)
    with open(f"results/char_lm_{args.tag}.json", "w") as f:
        json.dump({"config": vars(args), "params": model.num_params(), "history": history,
                   "train_seconds": round(time.time() - t0, 1)}, f, indent=2)
    print(f"params: {model.num_params():,}\n--- sample ---\n{sample}")


if __name__ == "__main__":
    main()
