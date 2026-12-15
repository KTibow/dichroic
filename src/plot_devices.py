"""The frontier per device: results/frontier.png (WebGPU, the README's chart), frontier_cpu.png, frontier_t4.png.

    uv run --extra plot src/collect_results.py && uv run --extra plot src/plot_devices.py

Reads results/frontier.json (src/collect_results.py) and results/lineup.json (which models are published, and where
each device's numbers come from). Needs the Inter font (https://rsms.me/inter/); refuses to fall back to DejaVu.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chart_style import BG, BLUE, GRID, MUTED, RED, TEXT, use_inter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def lookup(data, src, name):
    """["igpu", "song"] -> data["igpu"]["song"][name]; ["t4", "compiled"] -> data["t4"][name]["compiled"]."""
    if src[0] == "t4":
        return data["t4"].get(name, {}).get(src[1])
    return data[src[0]][src[1]].get(name)


def speed(data, spec, name):
    return next((v for v in (lookup(data, s, name) for s in spec["speed_from"]) if v), None)


def frontier(pts):
    """The non-dominated points (nothing both faster and cleaner), slowest first."""
    best = []
    for x, y in sorted(pts, key=lambda p: -p[0]):
        if not best or y > best[-1][1]:
            best.append((x, y))
    return best[::-1]


def panel(ax, data, lineup, spec, ylim, highlight=None):
    q = data["quality"]
    pts = [(n, speed(data, spec, n), q[n]["musdb30"], fam) for fam in ("Voc_FT", "HTDemucs") for n in lineup[fam]]
    pts = [p for p in pts if p[1]]
    hy = q["HTDemucs"]["musdb30"]
    hds = [(lookup(data, h["src"], "HTDemucs"), h["label"]) for h in spec["htdemucs"]]
    xs = [p[1] for p in pts] + [h[0] for h in hds]
    x0, x1 = min(xs) / spec.get("left_room", 2.2), max(xs) * 2.4
    y0, y1 = ylim

    best = frontier([(p[1], p[2]) for p in pts])
    sx, sy = [x0], [best[0][1]]
    for i, (x, y) in enumerate(best):
        sx += [x, x]
        sy += [y, best[i + 1][1] if i + 1 < len(best) else y0 - 1]
    ax.fill_between(sx, sy, y0 - 1, color=BLUE, alpha=0.13, lw=0, zorder=1)
    ax.plot(sx, sy, color=BLUE, lw=1.4, alpha=0.75, zorder=2, solid_joinstyle="miter")

    # HTDemucs, as each configuration runs it. The first is the reference the top axis counts from. Slowest config's
    # label hangs off its left, the others' off their right; the name sits above the line joining them.
    hxs = [h[0] for h in hds]
    if len(hds) > 1:
        ax.plot([min(hxs), max(hxs)], [hy, hy], color=RED, lw=0.8, alpha=0.4, ls=(0, (2, 2)), zorder=3)
    mid = (min(hxs) * max(hxs)) ** 0.5
    ax.annotate("HTDemucs", (mid, hy), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                fontsize=8.8, fontweight="semibold", color=RED)
    slowest = min(range(len(hds)), key=lambda i: hds[i][0])
    for i, (hx, label) in enumerate(hds):
        ax.scatter([hx], [hy], s=62, color=RED, zorder=6, edgecolors=BG, linewidths=1.4)
        left = i == slowest and len(hds) > 1
        ax.annotate(f"{label}\n{hx:.3g}×", (hx, hy), xytext=(-4 if left else 4, -9), textcoords="offset points",
                    ha="right" if left else "left", va="top", fontsize=7.4, color=RED, alpha=0.85, linespacing=1.3)
    if spec.get("top_axis"):
        ref = hds[0][0]
        top = ax.twiny()
        top.set_xscale("log")
        top.set_xlim(x0, x1)
        tt = [t for t in (0.5, 1, 2, 3, 5, 10, 20) if x0 <= t * ref <= x1]
        top.set_xticks([t * ref for t in tt])
        top.set_xticklabels([f"{t:g}×" for t in tt])
        top.minorticks_off()
        top.tick_params(length=0, labelsize=8.4, pad=4, colors=MUTED)
        for sp in top.spines.values():
            sp.set_visible(False)
        top.set_xlabel(spec["top_axis"], fontsize=7.9, labelpad=6, color=MUTED)

    on = set(best)
    for n, x, y, fam in pts:
        front = (x, y) in on and highlight in (None, n)
        if highlight == n:
            ax.scatter([x], [y], s=300, facecolors="none", edgecolors=BLUE, linewidths=1.4, zorder=6)
        ax.scatter([x], [y], s=60 if highlight == n else 44 if front else 24, marker="o" if fam == "Voc_FT" else "D",
                   zorder=7, color=BLUE if front else MUTED, edgecolors=BG, linewidths=1.1)
        below = n in spec.get("label_below", ())
        ax.annotate(n, (x, y), xytext=(-6, -4) if below else (6, 4), textcoords="offset points", fontsize=7.6,
                    ha="right" if below else "left", va="top" if below else "bottom", color=TEXT if front else MUTED, fontweight="medium")

    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if x0 <= t <= x1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(spec["axis"], fontsize=7.9, labelpad=7)
    ax.set_title(spec["title"], fontsize=11.5, fontweight="semibold", color=TEXT, loc="left", pad=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=8.4, pad=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--og", help="also write the WebGPU chart at 1280x640 (GitHub's social-preview size) here")
    ap.add_argument("--cards", help="also write <cards>/<model>/frontier.png: the WebGPU chart with that model picked out")
    a = ap.parse_args()
    use_inter()
    data = json.load(open(os.path.join(ROOT, "results", "frontier.json")))
    lineup = json.load(open(os.path.join(ROOT, "results", "lineup.json")))
    for dev, spec in lineup["devices"].items():
        fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=200)
        fig.subplots_adjust(left=0.085, right=0.975, top=0.77 if spec.get("top_axis") else 0.83, bottom=0.12)
        panel(ax, data, lineup, spec, spec.get("ylim", lineup["ylim"]))
        ax.set_title("", loc="left")
        ax.set_ylabel("Vocal SDR (dB)  ·  MUSDB18-HQ test, 50 × 30 s clips", fontsize=8.6, labelpad=8)
        fig.text(0.085, 0.925, spec["title"], fontsize=14, fontweight="semibold", color=TEXT)
        fig.text(0.085, 0.882, "●  Voc_FT family     ◆  HTDemucs family     shaded: beaten on both speed and quality",
                 fontsize=8.4, color=MUTED)
        out = os.path.join(a.out_dir, spec["file"])
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)
        if a.og and dev == "igpu":
            fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
            fig.subplots_adjust(left=0.075, right=0.985, top=0.75, bottom=0.13)
            panel(ax, data, lineup, dict(spec, axis="× realtime  ·  LiteRT.js on WebGPU, laptop iGPU"), spec.get("ylim", lineup["ylim"]))
            ax.set_title("", loc="left")
            ax.set_ylabel("Vocal SDR (dB)", fontsize=8.6, labelpad=6)
            fig.text(0.075, 0.915, spec["title"], fontsize=14, fontweight="semibold", color=TEXT)
            fig.savefig(a.og)
            plt.close(fig)
            print("wrote", a.og)
        if a.cards and dev == "igpu":
            hx = lookup(data, spec["htdemucs"][0]["src"], "HTDemucs")
            for n in lineup["Voc_FT"] + lineup["HTDemucs"]:
                x, y = speed(data, spec, n), data["quality"][n]["musdb30"]
                fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=200)
                fig.subplots_adjust(left=0.085, right=0.975, top=0.77, bottom=0.12)
                panel(ax, data, lineup, spec, spec.get("ylim", lineup["ylim"]), highlight=n)
                ax.set_title("", loc="left")
                ax.set_ylabel("Vocal SDR (dB)  ·  MUSDB18-HQ test, 50 × 30 s clips", fontsize=8.6, labelpad=8)
                d = y - data["quality"]["HTDemucs"]["musdb30"]
                fig.text(0.085, 0.925, f"{n}: {x / hx:.1f}× HTDemucs's speed on WebGPU, {d:+.1f} dB".replace("-", "−"), fontsize=14,
                         fontweight="semibold", color=TEXT)
                fig.text(0.085, 0.882, "●  Voc_FT family     ◆  HTDemucs family     shaded: beaten on both speed and "
                         "quality", fontsize=8.4, color=MUTED)
                out = os.path.join(a.cards, n, "frontier.png")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                fig.savefig(out)
                plt.close(fig)
                print("wrote", out)


if __name__ == "__main__":
    main()
