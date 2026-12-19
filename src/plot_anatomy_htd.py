"""Draw what each HTDemucs-family model cut from HTDemucs. The Voc_FT family's version is plot_anatomy.py.

    uv run --extra plot src/plot_anatomy_htd.py               # results/anatomy_htd.png
    uv run --extra plot src/plot_anatomy_htd.py --cards DIR   # plus DIR/<short>/anatomy.png per model

HTDemucs is two U-shaped networks side by side (spectrogram, waveform) with a five-layer transformer under each.
Bar width is a level's channel count, bar height the frequency band kept, diamonds are DConv blocks, squares are
transformer layers (the hollow-centred ones look across at the other network). HTDemucs's shape is read off its
checkpoint; the cuts come from results/models.json.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chart_style import BG, BLUE, MUTED, ROOT, TEXT, use_inter
from plot_anatomy import DIM, DIM_TDF, GHOST, TDF_BLUE, bar

CHS = (48, 96, 192, 384)
BINS = 2048
ROW_H = 0.62
X = (236, 218, 182, 108)   # distance of each level's bar from its network's middle
HALF = 292                 # distance of each network's middle from the panel's
W = 0.5                    # drawn width per channel
DASH = (0, (2, 1.5))


def diamond(ax, x, y, size, fill=None, gone=False, fs=1.0):
    ax.scatter([x], [y], s=size * fs ** 2, marker="D", zorder=3, linewidths=1.0 if gone else 0,
               facecolors="none" if gone else fill, edgecolors=GHOST if gone else "none", linestyle=DASH if gone else "-")


def panel(ax, m, htd, style, fs=1.0, name=None, numbers=False):
    """m None draws HTDemucs itself. style: "hi" (blue) or "ref" (grey)."""
    full = m is None
    fill, dots = (BLUE, TDF_BLUE) if style == "hi" else (DIM, DIM_TDF)
    ink = BG if style == "hi" else TEXT
    band = 1.0 if full else m["dim_f"] / BINS
    for net, cx in (("spectrogram", -HALF), ("waveform", HALF)):
        kept = full or net == "spectrogram"
        for lv, ch in enumerate(CHS):
            for side in (-1, 1):
                x, w = cx + side * X[lv], ch * W
                if not full:
                    bar(ax, x, -lv, w, ROW_H, facecolor="none", edgecolor=GHOST, lw=0.9, zorder=1)
                if kept:
                    h = ROW_H * (band if net == "spectrogram" else 1)
                    bar(ax, x, -lv, w, h, facecolor=fill, edgecolor="none", zorder=2)
                    if numbers and net == "spectrogram" and side < 0:
                        inside = w >= 60 / fs
                        ax.text(x if inside else x + w / 2 + 8, -lv + h / 2, str(ch), fontsize=6.5 * fs, zorder=4,
                                color=ink if inside else MUTED, ha="center" if inside else "left", va="center",
                                fontweight="semibold")
                # DConv, at the bar's outer end
                dx, dy = x + side * (w / 2 + 17), -lv + ROW_H / 2
                if full:
                    diamond(ax, dx, dy, 20, dots, fs=fs)
                elif kept:
                    gone = side > 0 and not m["dec_dconv"]  # side > 0 is the decoder
                    diamond(ax, dx, dy, 20 if m["dconv"] == 2 or side > 0 else 7, dots, gone=gone, fs=fs)
        # Transformer: layers 0, 2, 4 look within a network, 1 and 3 across at the other one
        for i in range(5):
            x, y, w0 = cx + (i - 2) * 74, -4.35, 56
            across = i % 2 == 1
            if not full:
                bar(ax, x, y, w0, ROW_H, facecolor="none", edgecolor=GHOST, lw=0.9, zorder=1,
                    linestyle=DASH if across else "-")
            if full or (kept and not across):
                w, h = (w0, ROW_H) if full else (w0 / m["tpool"], ROW_H * m["ffn"] / 2048)
                bar(ax, x, y, w, h, facecolor=fill, edgecolor="none", zorder=2)
                if across:
                    bar(ax, x, y + ROW_H * 0.26, w0 * 0.5, ROW_H * 0.48, facecolor=BG, edgecolor="none", zorder=3)
        if full:
            ax.text(cx, 0.31, net, fontsize=7.4 * fs, color=TEXT if style == "hi" else MUTED, ha="center", va="center")

    ax.set_xlim(-590, 590)
    ax.set_ylim(-4.45, 0.75)
    ax.axis("off")
    if full:
        line1, line2 = "The original", "two networks, one transformer under each"
    else:
        bits = [f"{m['band_khz']:g} kHz band", f"transformer {m['tpool']}× coarser in time"]
        if m["dconv"] == 1:
            bits = [f"{m['band_khz']:g} kHz band", "half the DConvs", f"transformer {m['tpool']}× coarser"]
        line1 = "  ·  ".join(bits)
        line2 = f"{m['gmac'] / htd['gmac']:.0%} of the arithmetic  ·  {m['x_htd']:.1f}× HTDemucs speed"
    lit = style == "hi"
    for text, dy, size, color, weight in ((line2, 8, 8, MUTED, "normal"),
                                          (line1, 8 + 13.5 * fs, 8, TEXT if lit else MUTED, "normal"),
                                          (name or (m["short"] if m else "HTDemucs"), 8 + 27 * fs, 11.5,
                                           TEXT if lit else MUTED, "semibold")):
        ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                    fontsize=size * fs, color=color, fontweight=weight, va="bottom", annotation_clip=False)


STORY = ("HTDemucs listens twice, to a spectrogram and to the raw waveform, and its transformer compares the two. "
         "We kept the spectrogram half.")
KEY = ("Bar width: channels   ·   bar height: frequency band kept   ·   ◆ DConv, small filters that run along time   ·   "
       "bottom row: transformer layers, the hollow ones comparing the two halves")


def finish(fig, out, title):
    fig.text(0.03, 0.94, title, fontsize=15, fontweight="semibold", color=TEXT)
    fig.text(0.03, 0.895, STORY, fontsize=9.5, color=MUTED)
    fig.text(0.03, 0.03, KEY, fontsize=8, color=MUTED)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results/anatomy_htd.png"))
    ap.add_argument("--cards", help="also write <cards>/<short>/anatomy.png for each model's card")
    a = ap.parse_args()
    use_inter()
    data = json.load(open(os.path.join(ROOT, "results/models.json")))
    htd, models = data["htdemucs"], [m for m in data["models"] if m["family"] == "HTDemucs"]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.6), dpi=200)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.745, bottom=0.09, wspace=0.10, hspace=0.58)
    for ax, m in zip(axes.flat, [None] + models):
        panel(ax, m, htd, "hi", numbers=m is None)
    finish(fig, a.out, "How the HTDemucs family was carved out of HTDemucs")
    for m in models if a.cards else []:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.3), dpi=200)
        fig.subplots_adjust(left=0.03, right=0.985, top=0.70, bottom=0.11, wspace=0.10)
        panel(axes[0], None, htd, "ref", fs=1.25, numbers=True)
        panel(axes[1], m, htd, "hi", fs=1.25, numbers=True)
        finish(fig, os.path.join(a.cards, m["short"], "anatomy.png"), f"How {m['short']} was carved out of HTDemucs")


if __name__ == "__main__":
    main()
