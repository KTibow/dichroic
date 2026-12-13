"""Draw the Dichroic frontier against HTDemucs.

    uv run --no-project --with matplotlib python src/plot_frontier.py               # results/frontier.png
    uv run --no-project --with matplotlib python src/plot_frontier.py --cards DIR   # plus DIR/<short>/frontier.png per model
    uv run --no-project --with matplotlib python src/plot_frontier.py --og          # og.png, for GitHub's social preview

Needs the Inter font installed (https://rsms.me/inter/); refuses to fall back to DejaVu.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BG = "#0c0d14"
GRID = "#1c1e2b"
TEXT = "#e7e8f2"
MUTED = "#8b8da6"
BLUE = "#6c72ff"   # indigo-leaning blue: Dichroic
RED = "#ff4f86"    # magenta-leaning red: HTDemucs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def use_inter():
    for d in (os.path.expanduser("~/.local/share/fonts"), "/usr/share/fonts", "/usr/local/share/fonts"):
        for f in font_manager.findSystemFonts(fontpaths=[d]) if os.path.isdir(d) else []:
            if os.path.basename(f).startswith("Inter-"):
                font_manager.fontManager.addfont(f)
    font_manager.findfont("Inter", fallback_to_default=False)  # raises if missing
    plt.rcParams.update({
        "font.family": "Inter",
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
    })


def label_offset(short):
    # Points sit on a staircase; their open space is up and to the right.
    return {"Voc_FT_litert": (10, 8), "Voc_FT_5x": (-10, 12)}.get(short, (9, 7))


def draw(data, out, highlight=None):
    htd = data["htdemucs"]
    pts = sorted(data["models"], key=lambda m: m["x_htd"])
    x0, x1, y0, y1 = 0.6, 5.7, 11.0, 13.95

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=200)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.86, bottom=0.12)

    # Everything below and left of a Dichroic model is beaten by it. The staircase runs off the frame.
    sx, sy = [x0 - 1], [pts[0]["pub"]]
    for i, m in enumerate(pts):
        sx += [m["x_htd"], m["x_htd"]]
        sy += [m["pub"], pts[i + 1]["pub"] if i + 1 < len(pts) else y0 - 1]
    ax.fill_between(sx, sy, y0 - 1, step=None, color=BLUE, alpha=0.15, lw=0, zorder=1)
    ax.plot(sx, sy, color=BLUE, lw=1.6, alpha=0.9 if highlight is None else 0.55, zorder=2, solid_joinstyle="miter")

    # HTDemucs, deep inside that region.
    ax.scatter([htd["x_htd"]], [htd["pub"]], s=70, color=RED, zorder=5, edgecolors=BG, linewidths=1.5)
    ax.annotate("HTDemucs", (htd["x_htd"], htd["pub"]), xytext=(9, -4), textcoords="offset points",
                fontsize=10, fontweight="semibold", color=RED, va="top")
    ax.annotate(f"1× · {htd['pub']:.2f} dB", (htd["x_htd"], htd["pub"]), xytext=(9, -19), textcoords="offset points",
                fontsize=8.5, color=RED, alpha=0.8, va="top")

    for m in pts:
        hi = highlight is None or m["short"] == highlight
        dx, dy = label_offset(m["short"])
        ha = "right" if dx < 0 else "left"
        if highlight is not None and hi:
            ax.scatter([m["x_htd"]], [m["pub"]], s=330, facecolors="none", edgecolors=BLUE, linewidths=1.4, zorder=5)
        ax.scatter([m["x_htd"]], [m["pub"]], s=(80 if hi else 34), color=BLUE if hi else MUTED, zorder=6,
                   edgecolors=BG, linewidths=1.5)
        ax.annotate(m["short"], (m["x_htd"], m["pub"]), xytext=(dx, dy + 13 if hi else dy - 2), textcoords="offset points",
                    fontsize=10 if hi else 8.5, fontweight="semibold" if hi else "medium",
                    color=TEXT if hi else MUTED, ha=ha, va="bottom")
        if hi:
            ax.annotate(f"{m['x_htd']:.2f}× · {m['pub']:.2f} dB", (m["x_htd"], m["pub"]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8.5, color=MUTED, ha=ha, va="bottom")

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["1×", "2×", "3×", "4×", "5×"])
    ax.set_xlabel("Speed vs HTDemucs  ·  LiteRT.js WebGPU fp16, Radeon Vega 8 iGPU, no overlap", fontsize=9, labelpad=8)
    ax.set_ylabel("Vocal SDR (dB)  ·  MUSDB18-HQ + ccMixter, 100 clips", fontsize=9, labelpad=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=9, pad=6)

    if highlight is None:
        title = "Every Dichroic model is faster and cleaner than HTDemucs"
    else:
        m = next(m for m in pts if m["short"] == highlight)
        title = f"{highlight}: {m['x_htd']:.1f}× HTDemucs speed, {m['pub'] - htd['pub']:+.1f} dB"
    fig.text(0.085, 0.925, title, fontsize=14, fontweight="semibold", color=TEXT)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def tag(ax, x, y, name, stats, dx, dy, name_color, stat_color, stat_alpha=1.0):
    """A point's name and, after a gap, its numbers, on one line. dx > 0 hangs the pair off the
    point's right, dx < 0 off its left."""
    kw = {"xycoords": "data", "textcoords": "offset points", "va": "bottom"}
    t = ax.annotate(name, (x, y), xytext=(0, 0), ha="left", fontsize=10, fontweight="semibold",
                    color=name_color, **kw)
    s = ax.annotate(stats, (x, y), xytext=(0, 0), ha="left", fontsize=8.5, color=stat_color,
                    alpha=stat_alpha, **kw)
    pt = 72 / ax.figure.dpi
    r = ax.figure.canvas.get_renderer()
    wn, ws = (b.width * pt for b in (t.get_window_extent(r), s.get_window_extent(r)))
    if dx > 0:
        t.set_position((dx, dy))
        s.set_position((dx + wn + 4, dy))
    else:
        s.set_ha("right")
        t.set_ha("right")
        t.set_position((dx - ws - 4, dy))
        s.set_position((dx, dy))


def draw_og(data, out):
    """The frontier at 1280×640, GitHub's social-preview size.

    A 2:1 canvas is shorter than the chart's 8.4×5, so each label puts its name and numbers
    on one line, the last model's tucks under its step, HTDemucs is labelled beside its point
    rather than under it, and the axis captions lose their benchmark notes.
    """
    htd = data["htdemucs"]
    pts = sorted(data["models"], key=lambda m: m["x_htd"])
    x0, x1, y0, y1 = 0.7, 5.6, 11.2, 13.85

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    fig.subplots_adjust(left=0.118, right=0.97, bottom=0.165, top=0.84)

    sx, sy = [x0 - 1], [pts[0]["pub"]]
    for i, m in enumerate(pts):
        sx += [m["x_htd"], m["x_htd"]]
        sy += [m["pub"], pts[i + 1]["pub"] if i + 1 < len(pts) else y0 - 1]
    ax.fill_between(sx, sy, y0 - 1, step=None, color=BLUE, alpha=0.15, lw=0, zorder=1)
    ax.plot(sx, sy, color=BLUE, lw=1.6, alpha=0.9, zorder=2, solid_joinstyle="miter")

    ax.scatter([htd["x_htd"]], [htd["pub"]], s=70, color=RED, zorder=5, edgecolors=BG, linewidths=1.5)
    tag(ax, htd["x_htd"], htd["pub"], "HTDemucs", f"1× · {htd['pub']:.2f} dB", 9, 3, RED, RED, 0.8)

    for m in pts:
        x, y = m["x_htd"], m["pub"]
        ax.scatter([x], [y], s=80, color=BLUE, zorder=6, edgecolors=BG, linewidths=1.5)
        stats = f"{x:.2f}× · {y:.2f} dB"
        if m is pts[-1]:
            # The frame crowds the right of the last point, so its label tucks under its step.
            tag(ax, x, y, m["short"], stats, -8, -17, TEXT, MUTED)
        else:
            tag(ax, x, y, m["short"], stats, 8, 3, TEXT, MUTED)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["1×", "2×", "3×", "4×", "5×"])
    ax.set_xlabel("Speed vs HTDemucs", fontsize=9, labelpad=6)
    ax.set_ylabel("Vocal SDR (dB)", fontsize=9, labelpad=6)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=9, pad=5)

    fig.text(0.055, 0.9, "Every Dichroic model is faster and cleaner than HTDemucs",
             fontsize=14, fontweight="semibold", color=TEXT)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "results/models.json"))
    ap.add_argument("--out", help="where to write the PNG (default: results/frontier.png, or og.png with --og)")
    ap.add_argument("--cards", help="also write <cards>/<short>/frontier.png with that model highlighted")
    ap.add_argument("--og", action="store_true",
                    help="draw the frontier at 1280×640, GitHub's social-preview size")
    a = ap.parse_args()
    use_inter()
    data = json.load(open(a.data))
    if a.og:
        draw_og(data, a.out or os.path.join(ROOT, "og.png"))
        return
    draw(data, a.out or os.path.join(ROOT, "results/frontier.png"))
    if a.cards:
        for m in data["models"]:
            draw(data, os.path.join(a.cards, m["short"], "frontier.png"), highlight=m["short"])


if __name__ == "__main__":
    main()
