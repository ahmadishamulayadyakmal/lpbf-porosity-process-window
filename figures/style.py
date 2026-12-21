"""Springer Nature journal figure style (shared helper, identical in sibling repos)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

MM = 1 / 25.4
W1, W2 = 84 * MM, 174 * MM  # single / double column width [in]

# Okabe-Ito colour-blind-safe palette
OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
OI_LIST = [OI[k] for k in ("blue", "vermillion", "green", "orange", "sky", "purple", "black")]

# ANSYS Fluent-style rainbow (blue -> cyan -> green -> yellow -> red)
_FLUENT = ["#0000FF", "#0080FF", "#00FFFF", "#00FF80", "#00FF00", "#80FF00",
           "#FFFF00", "#FF8000", "#FF0000"]


def fluent_cmap(levels: int = 24) -> ListedColormap:
    base = matplotlib.colors.LinearSegmentedColormap.from_list("fluent", _FLUENT, N=256)
    return ListedColormap(base(np.linspace(0, 1, levels)), name=f"fluent{levels}")


def apply() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "axes.prop_cycle": matplotlib.cycler(color=OI_LIST),
        "savefig.dpi": 600, "figure.dpi": 150, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def panel_letter(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
            ha="right", va="bottom")


def save(fig, name: str, outdir: Path) -> None:
    (outdir / "png").mkdir(parents=True, exist_ok=True)
    (outdir / "pdf").mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "png" / f"{name}.png", dpi=600)
    fig.savefig(outdir / "pdf" / f"{name}.pdf")
    plt.close(fig)
