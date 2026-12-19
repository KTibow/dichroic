"""Link-preview images, made to read at Discord's 400 px: results/og.png (GitHub's social preview, 1280x640) and,
with --cards, <cards>/<model>/og.png for each Hugging Face card (its `thumbnail:`).

    uv run --no-project --with matplotlib python src/plot_og.py [--cards hf_staging]

Big words and the frontier's shape, nothing small: the detailed charts are plot_devices.py's.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chart_style import BG, MUTED, TEXT, use_inter

INDIGO = "#7880ff"  # chart_style.BLUE, a touch lighter to read on the dark background
LINE = "#4a4c5e"  # gray, for the frontier when it's only context
from plot_devices import frontier, lookup, speed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def draw(data, lineup, out, head, sub, highlight=None):
    web = lineup["devices"]["igpu"]
    q = data["quality"]
    hx, hy = lookup(data, web["htdemucs"][0]["src"], "HTDemucs"), q["HTDemucs"]["musdb30"]
    pts = [(n, speed(data, web, n) / hx, q[n]["musdb30"]) for n in lineup["Voc_FT"] + lineup["HTDemucs"]]

    W, H, M = 1280, 640, 56  # px; M is the margin on every side
    fig = plt.figure(figsize=(W / 160, H / 160), dpi=160)
    # baselines, px from the top: the name's capitals start at M, the line under it follows
    fig.text(M / W, 1 - (M + 65) / H, head, fontsize=40, fontweight="bold", color=TEXT, va="baseline")
    fig.text(M / W, 1 - (M + 65 + 58) / H, sub, fontsize=19, color=MUTED, va="baseline")

    top = M + 65 + 58 + 40  # px: the chart fills everything below the words, edge to edge
    ax = fig.add_axes((0, 0, 1, 1 - top / H))
    ax.set_xscale("log")
    best = frontier([(x, y) for _, x, y in pts])
    x0, x1 = 0.75, max(x for _, x, _ in pts) * 1.13
    y0, y1 = min(y for *_, y in pts) - 0.2, max(y for *_, y in pts) + 0.1
    sx, sy = [x0], [best[0][1]]
    for i, (x, y) in enumerate(best):
        sx += [x, x]
        sy += [y, best[i + 1][1] if i + 1 < len(best) else y0 - 1]
    # Only what the picture is about is indigo: the frontier here, one model on a card. The rest is gray.
    ax.fill_between(sx, sy, y0 - 1, color="white", alpha=0.04, lw=0)
    ax.plot(sx, sy, color=INDIGO if highlight is None else LINE, lw=3, solid_joinstyle="miter")
    for n, x, y in pts:
        if highlight is None:
            ax.scatter([x], [y], s=120, color=INDIGO, edgecolors=BG, linewidths=2.5, zorder=5)
        elif n == highlight:
            ax.scatter([x], [y], s=480, color=INDIGO, edgecolors=BG, linewidths=3, zorder=5)
    ax.scatter([1], [hy], s=120, color=MUTED, edgecolors=BG, linewidths=2.5, zorder=5)
    ax.annotate("HTDemucs", (1, hy), xytext=(12, 0), textcoords="offset points", va="center", fontsize=17,
                fontweight="medium", color=MUTED)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    ax.text(1 - M / W, 0.88, "faster →", transform=ax.transAxes, ha="right", va="center", fontsize=17, color=MUTED)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", help="also write <cards>/<model>/og.png")
    a = ap.parse_args()
    use_inter()
    data = json.load(open(os.path.join(ROOT, "results", "frontier.json")))
    lineup = json.load(open(os.path.join(ROOT, "results", "lineup.json")))
    web = lineup["devices"]["igpu"]
    hx, hy = lookup(data, web["htdemucs"][0]["src"], "HTDemucs"), data["quality"]["HTDemucs"]["musdb30"]
    names = lineup["Voc_FT"] + lineup["HTDemucs"]
    top = max(speed(data, web, n) for n in names) / hx
    draw(data, lineup, os.path.join(ROOT, "results", "og.png"), "Dichroic",
         f"Vocals out of songs, up to {top:.0f}× faster than HTDemucs")
    if a.cards:
        for n in names:
            x, d = speed(data, web, n) / hx, data["quality"][n]["musdb30"] - hy
            sub = f"Vocals out of songs at {x:.1f}× HTDemucs's speed, {'+' if d >= 0 else '−'}{abs(d):.1f} dB"
            draw(data, lineup, os.path.join(a.cards, n, "og.png"), n, sub, highlight=n)


if __name__ == "__main__":
    main()
