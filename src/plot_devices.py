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


def num(x):
    return f"{int(x + 0.5):,}×" if x >= 20 else f"{x:.2g}×"


def panel(ax, data, lineup, spec, highlight=None):
    q = data["quality"]
    pts = [(n, speed(data, spec, n), q[n]["musdb30"], fam) for fam in ("Voc_FT", "HTDemucs") for n in lineup[fam]]
    pts = [p for p in pts if p[1]]
    hy = q["HTDemucs"]["musdb30"]
    hds = [(lookup(data, h["src"], "HTDemucs"), h["label"]) for h in spec["htdemucs"]]
    xs = [p[1] for p in pts] + [h[0] for h in hds]
    x0, x1 = min(xs) / 1.3, max(xs) * 2.1
    y0, y1 = min(p[2] for p in pts) - 0.16, max(p[2] for p in pts) + 0.32

    best = frontier([(p[1], p[2]) for p in pts])
    sx, sy = [x0], [best[0][1]]
    for i, (x, y) in enumerate(best):
        sx += [x, x]
        sy += [y, best[i + 1][1] if i + 1 < len(best) else y0 - 1]
    ax.fill_between(sx, sy, y0 - 1, color=BLUE, alpha=0.13, lw=0, zorder=1)
    ax.plot(sx, sy, color=BLUE, lw=1.4, alpha=0.75, zorder=2, solid_joinstyle="miter")

    # HTDemucs, as each configuration runs it, joined by a dotted line
    hxs = [h[0] for h in hds]
    ax.plot([min(hxs), max(hxs)], [hy, hy], color=RED, lw=0.8, alpha=0.4, ls=(0, (2, 2)), zorder=3)
    ax.annotate("HTDemucs", (min(hxs), hy), xytext=(-4, 8), textcoords="offset points", ha="left", va="bottom",
                fontsize=10, fontweight="semibold", color=RED)
    for hx, label in hds:
        ax.scatter([hx], [hy], s=62, color=RED, zorder=6, edgecolors=BG, linewidths=1.4)
        ax.annotate(f"{label}\n{num(hx)}", (hx, hy), xytext=(-4, -9), textcoords="offset points", ha="left", va="top",
                    fontsize=8, color=RED, alpha=0.9, linespacing=1.35)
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
        top.set_xlabel(spec["top_axis"], fontsize=8.8, labelpad=6, color=MUTED)

    on = set(best)
    for n, x, y, fam in pts:
        front = (x, y) in on and highlight in (None, n)
        if highlight == n:
            ax.scatter([x], [y], s=300, facecolors="none", edgecolors=BLUE, linewidths=1.4, zorder=6)
        ax.scatter([x], [y], s=60 if highlight == n else 44 if front else 24, marker="o" if fam == "Voc_FT" else "D",
                   zorder=7, color=BLUE if front else MUTED, edgecolors=BG, linewidths=1.1)
        below = n in spec.get("label_below", ())
        # Each family's fastest model (or the highlighted one) also gets its speed
        top_speed = n == highlight or (highlight is None and n == lineup[fam][-1])
        ax.annotate(f"{n}  {num(x)}" if top_speed else n, (x, y), xytext=(-6, -4) if below else (6, 4), textcoords="offset points", fontsize=8,
                    ha="right" if below else "left", va="top" if below else "bottom", color=TEXT if front else MUTED, fontweight="medium")

    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if x0 <= t <= x1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(spec["axis"], fontsize=8.8, labelpad=7)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=8.4, pad=5)


def draw(data, lineup, spec, out, title=None, highlight=None, size=(8.6, 4.9), dpi=200):
    fig, ax = plt.subplots(figsize=size, dpi=dpi)
    w, h = size
    fig.subplots_adjust(left=0.56 / w, right=1 - 0.12 / w, top=1 - (0.98 if spec.get("top_axis") else 0.6) / h, bottom=0.52 / h)
    panel(ax, data, lineup, spec, highlight)
    ax.set_ylabel("Vocal SDR, dB  ·  MUSDB18-HQ", fontsize=8.8, labelpad=5)
    y = 1 - 0.34 / h
    fig.text(0.56 / w, y, title or spec["title"], fontsize=14, fontweight="semibold", color=TEXT)
    fig.text(1 - 0.12 / w, y, "●  Voc_FT family     ◆  HTDemucs family", fontsize=8.8, color=MUTED, ha="right")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--og", help="also write the WebGPU chart at 1280x640 (GitHub's social-preview size) here")
    ap.add_argument("--cards", help="also write <cards>/<model>/frontier.png: the WebGPU chart with that model picked out")
    a = ap.parse_args()
    use_inter()
    data = json.load(open(os.path.join(ROOT, "results", "frontier.json")))
    lineup = json.load(open(os.path.join(ROOT, "results", "lineup.json")))
    for spec in lineup["devices"].values():
        draw(data, lineup, spec, os.path.join(a.out_dir, spec["file"]))
    web = lineup["devices"]["igpu"]
    if a.og:
        draw(data, lineup, web, a.og, size=(8, 4), dpi=160)
    if a.cards:
        hx, hy = lookup(data, web["htdemucs"][0]["src"], "HTDemucs"), data["quality"]["HTDemucs"]["musdb30"]
        for n in lineup["Voc_FT"] + lineup["HTDemucs"]:
            d = f"{data['quality'][n]['musdb30'] - hy:+.1f} dB".replace("-", "−")
            draw(data, lineup, web, os.path.join(a.cards, n, "frontier.png"), highlight=n,
                 title=f"{n}: {speed(data, web, n) / hx:.1f}× HTDemucs speed, {d}")


if __name__ == "__main__":
    main()
