"""Plot training loss, val_vs_teacher, and pub10 (musdb30_10 + cc30_10)/2 curves across all 8 runs."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    logs_dir = sys.argv[1] if len(sys.argv) > 1 else "results/logs"
    out_png = sys.argv[2] if len(sys.argv) > 2 else "results/training_curves.png"

    order = [
        ("2x_p100_K2048", "#1f77b4", "-"),
        ("3x_G2_K2048", "#2ca02c", "-"),
        ("3x_G2_K2048_h48", "#98df8a", "--"),
        ("4x_K2048_d32_noL0TDF", "#ff7f0e", "-"),
        ("4x_G2_K1536", "#d62728", "-"),
        ("4x_G2_K1536_h48", "#ff9896", "--"),
        ("5x_K1536_e16_noL0TDF", "#9467bd", "-"),
        ("5x_K1536_d32_noL0L1TDF", "#c5b0d5", "--"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=150)
    ax_pub, ax_val, ax_loss = axes

    for name, color, ls in order:
        lp = os.path.join(logs_dir, name, "log.jsonl")
        if not os.path.exists(lp):
            continue
        rows = [json.loads(l) for l in open(lp)]
        evals = [r for r in rows if "val_vs_teacher" in r and r["step"] > 0]
        steps = [r for r in rows if "loss" in r]

        if evals:
            xs = [r["step"] / 1000.0 for r in evals]
            pubs = [(r["musdb30_10"] + r["cc30_10"]) / 2.0 for r in evals]
            vals = [r["val_vs_teacher"] for r in evals]
            ax_pub.plot(xs, pubs, label=f"{name} ({pubs[-1]:.2f})", color=color, linestyle=ls, marker="o", markersize=3.5, lw=2.0)
            ax_val.plot(xs, vals, label=f"{name} ({vals[-1]:.2f})", color=color, linestyle=ls, marker="o", markersize=3.5, lw=2.0)

        if steps:
            xs_l = [r["step"] / 1000.0 for r in steps]
            ys_l = [r["loss"] for r in steps]
            # 5-point moving average for clean visual
            sm = [sum(ys_l[max(0, i - 4) : i + 1]) / len(ys_l[max(0, i - 4) : i + 1]) for i in range(len(ys_l))]
            ax_loss.plot(xs_l, sm, label=name, color=color, linestyle=ls, lw=1.8)

    # Reference lines on pub10 (with minibot Vega WebGPU × HTDemucs speeds)
    refs = [
        (13.774, "Voc_FT teacher (1.1×, 13.77)", "#111111"),
        (13.493, "old p100_k2048 (1.97×, 13.49)", "#1f77b4"),
        (13.134, "old p70_k2048 (2.61×, 13.13)", "#2ca02c"),
        (12.296, "old p70_k1536 (3.48×, 12.30)", "#d62728"),
        (11.65, "HTDemucs (1.00×, ~11.65 est / 11.41 pub50)", "#555555"),
    ]
    for y, lbl, c in refs:
        ax_pub.axhline(y, color=c, linestyle=":", lw=1.1, alpha=0.75)
        ax_pub.text(0.5, y + 0.05, lbl, fontsize=7.5, color=c, alpha=0.9)

    ax_pub.set_title("Public uSDR (pub10: musdb10 + cc10)")
    ax_pub.set_xlabel("Steps (k)")
    ax_pub.set_ylabel("uSDR (dB)")
    ax_pub.set_ylim(10.0, 14.1)
    ax_pub.grid(True, alpha=0.25)
    ax_pub.legend(fontsize=7.5, loc="lower right")

    ax_val.set_title("Validation SNR vs Voc_FT Teacher")
    ax_val.set_xlabel("Steps (k)")
    ax_val.set_ylabel("SNR vs teacher (dB)")
    ax_val.grid(True, alpha=0.25)
    ax_val.legend(fontsize=7.5, loc="lower right")

    ax_loss.set_title("Waveform L1 Loss (5-pt MA)")
    ax_loss.set_xlabel("Steps (k)")
    ax_loss.set_ylabel("L1 × 100")
    ax_loss.grid(True, alpha=0.25)

    fig.suptitle("Dichroic — 8× MI355X Self-Distillation Progress", fontsize=13, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
