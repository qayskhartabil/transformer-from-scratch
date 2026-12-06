"""Make small, dependency-free SVG figures from the JSON results in results/."""

import json
import os

W, H = 560, 320
L, R, T, B = 60, 20, 36, 46           # plot margins
INK, ACCENT, MUTED, GRID = "#1A1A1A", "#2F4F5F", "#9AA9B0", "#E6EAEC"
SHADES = ["#C9D3D8", "#7E97A3", "#2F4F5F"]
FONT = 'font-family="Arial, sans-serif"'


def _scale(v, lo, hi, a, b):
    return a + (v - lo) / (hi - lo) * (b - a)


def _frame(title, xlabel, ylabel, yticks, ylo, yhi):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="#fff"/>',
           f'<text x="{W / 2}" y="20" text-anchor="middle" font-size="14" {FONT} fill="{INK}">{title}</text>']
    for t in yticks:
        y = _scale(t, ylo, yhi, H - B, T)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" {FONT} fill="{INK}">{t:g}</text>')
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="{INK}"/>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" font-size="12" {FONT} fill="{INK}">{xlabel}</text>')
    out.append(f'<text transform="translate(16 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle" font-size="12" {FONT} fill="{INK}">{ylabel}</text>')
    return out


def _legend(items, x, y):
    out = []
    for i, (label, color, kind) in enumerate(items):
        xi = x + i * 110
        if kind == "line":
            out.append(f'<line x1="{xi}" x2="{xi + 18}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2.5"/>')
        else:
            out.append(f'<rect x="{xi}" y="{y - 6}" width="14" height="12" fill="{color}"/>')
        out.append(f'<text x="{xi + 24}" y="{y + 4}" font-size="11" {FONT} fill="{INK}">{label}</text>')
    return out


def plot_char_lm(path="results/char_lm_main.json", out="results/char_lm_loss.svg"):
    h = json.load(open(path))["history"]
    steps = [r["step"] for r in h]
    ylo, yhi = 1.5, 4.5
    svg = _frame("Character-level GPT on Tiny Shakespeare", "Training step",
                 "Cross-entropy loss (nats/char)", [1.5, 2, 2.5, 3, 3.5, 4, 4.5], ylo, yhi)
    for s in (0, 500, 1000, 1500, 2000):
        x = _scale(s, 0, max(steps), L, W - R)
        svg.append(f'<text x="{x:.1f}" y="{H - B + 16}" text-anchor="middle" font-size="11" {FONT} fill="{INK}">{s}</text>')
    for key, color in (("train", MUTED), ("val", ACCENT)):
        pts = " ".join(f"{_scale(s, 0, max(steps), L, W - R):.1f},{_scale(r[key], ylo, yhi, H - B, T):.1f}" for s, r in zip(steps, h))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    svg += _legend([("train", MUTED, "line"), ("validation", ACCENT, "line")], W - R - 220, T + 10)
    svg.append("</svg>")
    open(out, "w").write("\n".join(svg) + "\n")


def plot_vit_ablation(path="results/vit_digits.json", out="results/vit_ablation.svg"):
    data = json.load(open(path))
    if "ablation" not in data:
        return
    rows = data["ablation"]
    heads = sorted({r["heads"] for r in rows})
    layers = sorted({r["layers"] for r in rows})
    ylo, yhi = 0.7, 1.0
    svg = _frame("ViT on 8x8 digits: attention heads x depth", "Attention heads", "Test accuracy",
                 [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0], ylo, yhi)
    group_w = (W - L - R) / len(heads)
    bar_w = group_w * 0.8 / len(layers)
    for i, hd in enumerate(heads):
        gx = L + i * group_w + group_w * 0.1
        svg.append(f'<text x="{L + (i + 0.5) * group_w:.1f}" y="{H - B + 16}" text-anchor="middle" font-size="11" {FONT} fill="{INK}">{hd}</text>')
        for j, ly in enumerate(layers):
            acc = next(r["mean_acc"] for r in rows if r["heads"] == hd and r["layers"] == ly)
            y = _scale(acc, ylo, yhi, H - B, T)
            svg.append(f'<rect x="{gx + j * bar_w:.1f}" y="{y:.1f}" width="{bar_w * 0.92:.1f}" height="{H - B - y:.1f}" fill="{SHADES[j % 3]}"><title>{hd} heads, {ly} layers: {acc:.3f}</title></rect>')
    svg += _legend([(f"{ly} layer{'s' if ly > 1 else ''}", SHADES[j % 3], "bar") for j, ly in enumerate(layers)], L + 10, T + 10)
    svg.append("</svg>")
    open(out, "w").write("\n".join(svg) + "\n")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    plot_char_lm()
    plot_vit_ablation()
    print("figures written to results/")
