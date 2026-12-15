"""Shared chart style: dark background, indigo (Dichroic) and magenta (HTDemucs), Inter."""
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
