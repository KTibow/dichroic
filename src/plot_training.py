"""Quality of each published model over its ~3 h of self-distillation (8x MI355X, one model per GPU).

    uv run --no-project --with matplotlib python src/plot_training.py   # results/training.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chart_style import BG, BLUE, GRID, MUTED, ROOT, TEXT, use_inter

TEACHER_PUB10 = 13.774
# Light to deep indigo, one per published model, slowest first.
SHADES = ["#c3c6ff", "#9fa4ff", "#7e84ff", "#6268f0", "#4b4fd0"]


def main():
    use_inter()
    data = json.load(open(os.path.join(ROOT, "results/models.json")))
    runs = [m for m in data["models"] if m["run"] and m.get("family", "Voc_FT") == "Voc_FT"]

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
    fig.subplots_adjust(left=0.085, right=0.83, top=0.86, bottom=0.14)

    ends = []
    for m, c in zip(runs, SHADES):
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "results/logs", m["run"], "log.jsonl"))]
        ev = [r for r in rows if "musdb30_10" in r]
        xs = [r["h"] for r in ev]
        ys = [(r["musdb30_10"] + r["cc30_10"]) / 2 for r in ev]
        ax.plot(xs, ys, color=c, lw=2, solid_capstyle="round")
        ax.scatter([xs[0]], [ys[0]], s=22, color=c, zorder=3, edgecolors=BG, linewidths=1)
        ends.append([ys[-1], xs[-1], m["short"], c])

    # Voc_FT itself on the same 20 clips (per-clip scores from the Vocal Frontier board, voc-ft-o1).
    ax.axhline(TEACHER_PUB10, color=MUTED, lw=1.2, ls=(0, (4, 4)))
    ends.append([TEACHER_PUB10, 3.0, "Voc_FT", MUTED])

    # Keep end labels from colliding.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.3)
    for y, x, name, c in ends:
        ax.annotate(name, (3.08, y), fontsize=9, color=c, fontweight="medium", va="center", annotation_clip=False)

    ax.set_xlim(0, 3.05)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["start", "1 h", "2 h", "3 h"])
    ax.set_ylabel("Vocal SDR (dB)  ·  20-clip subset", fontsize=9, labelpad=8)
    ax.set_xlabel("Training time  ·  one MI355X per model", fontsize=9, labelpad=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=9, pad=6)

    fig.text(0.085, 0.925, "Distillation wins back most of what pruning costs",
             fontsize=14, fontweight="semibold", color=TEXT)
    out = os.path.join(ROOT, "results/training.png")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
