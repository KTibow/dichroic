"""Plot the Dichroic Voc_FT Pareto frontier (WebGPU speed vs HTDemucs vs 150-clip quality)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    in_json = sys.argv[1] if len(sys.argv) > 1 else "results/pareto_summary.json"
    out_png = sys.argv[2] if len(sys.argv) > 2 else "results/pareto_frontier.png"
    data = json.load(open(in_json))

    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=160)

    # Reference baselines
    htd = data["refs"]["htdemucs"]
    vft = data["refs"]["vocft"]
    ax.scatter([htd["x_htd"]], [htd["pub"]], color="#555555", marker="s", s=95, zorder=5, label=f"HTDemucs ({htd['x_htd']:.2f}×, {htd['pub']:.2f} dB)")
    ax.axhline(htd["pub"], color="#555555", linestyle=":", lw=1.1, alpha=0.7)
    ax.annotate(f"HTDemucs\n{htd['x_htd']:.2f}× · {htd['pub']:.2f} dB", (htd["x_htd"], htd["pub"]), xytext=(10, -24), textcoords="offset points", fontsize=8.5, color="#444444")

    # Old pruned models (hollow circles for context)
    if data.get("prior"):
        px = [p["x_htd"] for p in data["prior"]]
        py = [p["pub"] for p in data["prior"]]
        ax.scatter(px, py, facecolors="none", edgecolors="#888888", s=70, lw=1.5, zorder=4, label="Prior Voc_FT prunes (p100/p70)")
        for p in data["prior"]:
            ax.annotate(f"{p['name']}\n{p['x_htd']:.2f}× · {p['pub']:.2f}", (p["x_htd"], p["pub"]), xytext=(6, -18), textcoords="offset points", fontsize=7.5, color="#777777")

    # New Dichroic frontier
    pts = sorted(data["frontier"], key=lambda r: r["x_htd"])
    fx = [p["x_htd"] for p in pts]
    fy = [p["pub"] for p in pts]
    ax.plot(fx, fy, color="#1f77b4", lw=2.3, zorder=5, label="Dichroic Voc_FT Pareto frontier (LiteRT.js WebGPU fp16)")
    ax.scatter(fx, fy, color="#1f77b4", s=90, zorder=6)

    for p in pts:
        dy = 9 if p.get("label_above", True) else -22
        dx = p.get("dx", 4)
        ax.annotate(
            f"{p['label']}\n{p['x_htd']:.2f}× · {p['pub']:.2f} dB",
            (p["x_htd"], p["pub"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#0b3d91",
        )

    # Extra 4x_8k point (ASR-focused)
    if data.get("extra"):
        for p in data["extra"]:
            ax.scatter([p["x_htd"]], [p["pub"]], color="#d62728", marker="D", s=65, zorder=6, label=f"{p['label']} (8.8 kHz ASR)")
            ax.annotate(f"{p['label']}\n{p['x_htd']:.2f}× · {p['pub']:.2f} dB", (p["x_htd"], p["pub"]), xytext=(8, -16), textcoords="offset points", fontsize=8, color="#b22222")

    ax.set_title("Dichroic Voc_FT Pareto Frontier vs HTDemucs (LiteRT.js WebGPU fp16, overlap=1.0)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Speed vs HTDemucs (× faster, minibot Vega WebGPU, median of 3 shuffled passes)")
    ax.set_ylabel("Public Vocal uSDR (dB, musdb30 + cc30, 100 clips)")
    ax.set_xlim(0.7, max(fx) + 0.8)
    ax.set_ylim(11.1, 13.85)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
