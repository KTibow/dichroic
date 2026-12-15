"""Draw what each Dichroic model cut from Voc_FT, as one U-Net silhouette per model.

    uv run --no-project --with matplotlib python src/plot_anatomy.py               # results/anatomy.png
    uv run --no-project --with matplotlib python src/plot_anatomy.py --cards DIR   # plus DIR/<short>/anatomy.png per model

Each bar is one level of the U-Net (encoder on the left, decoder on the right, deepest level at the bottom).
Bar width is the level's channel count, bar height the frequency band the model keeps, and the diamond at its
outer end is that level's TDF block. Outlines are full Voc_FT. Widths come from the `layout` strings in
results/models.json, arithmetic from its `gmac` counts. A card shows its model next to Voc_FT; the card for
Voc_FT_litert, which is Voc_FT itself, gets the full lineup.
"""
import argparse
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from chart_style import BG, BLUE, MUTED, ROOT, TEXT, use_inter

FULL_BAND = 17.6
FULL_H0 = 384
TDF_BLUE = "#b3b6ff"  # TDF diamonds on a model's blue bars
DIM = "#3a3d55"       # Voc_FT's own bars, when it's the reference
DIM_TDF = "#6b6f8f"
GHOST = "#2f3248"     # Voc_FT's outline behind every pruned model
ROW_H = 0.62          # bar height at Voc_FT's 17.6 kHz band, in rows
XMAX = 520


def blocks(layout):
    """(level, side, channels) for the 11 blocks (side -1 = encoder, +1 = decoder, 0 = bottom) and the top TDF width."""
    l0 = [int(v) for v in re.search(r"L0 (\d+)/(\d+)/(\d+)/(\d+)", layout).groups()]
    l1 = int(re.search(r"L1 (\d+)/\d+", layout).group(1))
    deep = [int(v) for v in re.search(r"L2–L5 (\d+)/(\d+)/(\d+)/(\d+)", layout).groups()]
    h0 = re.search(r"h0=(\d+)", layout)
    # L0 a/b/c/d: encoder convs, the skip between the halves, decoder convs, the decoder's last conv.
    # Each half is drawn at the width most of its three convs have: a on the way down, c on the way up.
    enc = [l0[0], l1] + deep[:3]
    dec = [l0[2], l1] + deep[:3]
    out = [(d, -1, enc[d]) for d in range(5)] + [(5, 0, deep[3])] + [(d, 1, dec[d]) for d in range(5)]
    return out, (int(h0.group(1)) if h0 else None)


def xc(level, side):
    return 0 if side == 0 else side * (150 + (4 - level) * 72)


def bar(ax, x, y, w, h, **kw):
    ax.add_patch(FancyBboxPatch((x - w / 2, y), w, h, boxstyle="round,pad=0,rounding_size=3",
                                mutation_aspect=1 / 120, **kw))


def caption(m, full):
    if m["run"] is None:
        return "The original, unchanged", f"17.6 kHz band  ·  48 to 288 channels  ·  {m['x_htd']:.1f}× HTDemucs speed"
    mine, h0 = blocks(m["layout"])
    ref, _ = blocks(full["layout"])
    bits = [f"{m['band_khz']} kHz band", "every channel kept" if mine == ref else "slimmer levels"]
    if h0 is None:
        bits.append("top TDFs removed")
    elif h0 < FULL_H0:
        bits.append(f"top TDFs 1/{FULL_H0 // h0} size")
    return ("  ·  ".join(bits),
            f"{m['gmac'] / full['gmac']:.0%} of the arithmetic  ·  {m['x_htd']:.1f}× HTDemucs speed")


def panel(ax, m, full, style, numbers, fs=1.0, name=None):
    """style: "hi" (blue), "dim" (grey, another model), "ref" (Voc_FT drawn grey as the reference)."""
    fill = BLUE if style == "hi" else DIM
    tdf_fill = TDF_BLUE if style == "hi" else DIM_TDF
    h = ROW_H * m["band_khz"] / FULL_BAND
    ref, _ = blocks(full["layout"])
    mine, h0 = blocks(m["layout"])
    for (lv, side, wf), (_, _, w) in zip(ref, mine):
        x, y = xc(lv, side), -lv
        if m is not full:
            bar(ax, x, y, wf, ROW_H, facecolor="none", edgecolor=GHOST, lw=1.0, zorder=1)
        bar(ax, x, y, w, h, facecolor=fill, edgecolor="none", zorder=2)

        # Channel counts: down the left side, plus the top level on the right, which can differ from the left.
        if numbers and (side <= 0 or lv == 0):
            ink = BG if style == "hi" else TEXT
            if w >= 56 / fs:
                ax.text(x, y + h / 2, str(w), fontsize=6.5 * fs, color=ink, ha="center", va="center",
                        fontweight="semibold", zorder=3)
            else:  # too narrow: put it on the inner side
                ax.text(x - side * (w / 2 + 7), y + h / 2, str(w), fontsize=6.5 * fs, color=TEXT if style == "hi" else MUTED,
                        ha="right" if side > 0 else "left", va="center", fontweight="semibold", zorder=3)

        # The level's TDF block sits just past the outer end of the bar (the right end, for the bottom level).
        tx = x + (side or 1) * (wf / 2 + 26)
        ty = y + ROW_H / 2
        s = 30 * fs ** 2
        if lv == 0 and h0 != FULL_H0:
            ax.scatter([tx], [ty], s=s, marker="D", facecolors="none", linewidths=1.0, zorder=3,
                       edgecolors=MUTED if h0 is None else GHOST, linestyle=(0, (2, 1.5)) if h0 is None else "-")
            if h0 is None:
                continue
            s *= h0 / FULL_H0
        ax.scatter([tx], [ty], s=max(s, 4), marker="D", color=tdf_fill, linewidths=0, zorder=3)

    ax.set_xlim(-XMAX, XMAX)
    ax.set_ylim(-5.1, 0.75)
    ax.axis("off")
    line1, line2 = caption(m, full)
    lit = style == "hi"
    for text, dy, size, color, weight in ((line2, 8, 8, MUTED, "normal"),
                                          (line1, 8 + 13.5 * fs, 8, TEXT if lit else MUTED, "normal"),
                                          (name or m["short"], 8 + 27 * fs, 11.5, TEXT if lit else MUTED, "semibold")):
        ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                    fontsize=size * fs, color=color, fontweight=weight, va="bottom", annotation_clip=False)


KEY = ("Bar width: channels at that level   ·   bar height: frequency band kept   ·   "
       "◆ TDF block, which looks across all frequencies at once   ·   "
       "arithmetic: multiply-adds per 11.9 s chunk, vs Voc_FT")
FLOW = "The spectrogram goes down the left side, losing half its detail at each step, and comes back up the right."


def finish(fig, out, title, sub):
    fig.text(0.03, 0.94, title, fontsize=15, fontweight="semibold", color=TEXT)
    fig.text(0.03, 0.895, sub, fontsize=9.5, color=MUTED)
    fig.text(0.03, 0.03, KEY, fontsize=8, color=MUTED)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def draw_lineup(data, out, title="How each Voc_FT-family model was carved out of Voc_FT"):
    models = data["models"]
    full = next(m for m in models if m["run"] is None)
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.6), dpi=200)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.745, bottom=0.075, wspace=0.10, hspace=0.62)
    for ax, m in zip(axes.flat, models):
        panel(ax, m, full, "hi", numbers=m is full)
    finish(fig, out, title, FLOW + " Outlines are the full Voc_FT.")


def draw_pair(data, m, out):
    full = next(x for x in data["models"] if x["run"] is None)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.3), dpi=200)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.70, bottom=0.10, wspace=0.10)
    panel(axes[0], full, full, "ref", numbers=True, fs=1.25, name="Voc_FT")
    panel(axes[1], m, full, "hi", numbers=True, fs=1.25)
    finish(fig, out, f"How {m['short']} was carved out of Voc_FT", FLOW + " Outlines on the right are Voc_FT.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "results/models.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/anatomy.png"))
    ap.add_argument("--cards", help="also write <cards>/<short>/anatomy.png for each model's card")
    a = ap.parse_args()
    use_inter()
    data = json.load(open(a.data))
    data["models"] = [m for m in data["models"] if m.get("family", "Voc_FT") == "Voc_FT"]  # anatomy of the Voc_FT family
    draw_lineup(data, a.out)
    if a.cards:
        for m in data["models"]:
            path = os.path.join(a.cards, m["short"], "anatomy.png")
            if m["run"] is None:
                draw_lineup(data, path, title="What the faster Dichroic models cut from Voc_FT")
            else:
                draw_pair(data, m, path)


if __name__ == "__main__":
    main()
