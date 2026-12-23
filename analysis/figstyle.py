"""
Shared figure style for the figure scripts (graph_figures.py, rl_figures.py);
they render into paper_files/figures/, which is gitignored and regenerated.

The validated reference palette, light mode on surface #fcfcfb: categorical
slots in fixed order (never cycled), status colours reserved for
good / warning / serious / critical, text in ink tokens rather than series
colours. Slots 3 and 4 fall below 3:1 against the surface, so every chart
using them carries visible value labels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3, S4, S5, S6, S7, S8 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
SERIES = [S1, S2, S3, S4, S5, S6, S7, S8]
GOOD, WARN, SERIOUS, CRIT = "#0ca30c", "#fab219", "#ec835a", "#d03b3b"

RC = {
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
}
plt.rcParams.update(RC)
W, H = 13.33, 7.5                                       # 16:9 slide


def rate_axis(ax, label="correct"):
    """0-1 rate axis: recessive horizontal grid, no vertical lines."""
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_ylabel(label)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bar_labels(ax, bars, fmt="{:.2f}", dy=0.015, size=8.5, colour=INK2):
    """Visible value labels: required relief for the low-contrast slots."""
    for b in bars:
        h = b.get_height()
        if h == h:                                      # not NaN
            ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom",
                    fontsize=size, color=colour)


def seed_dots(ax, x, values, colour=INK, size=13):
    """Per-seed points over a mean bar: the spread is the honest error bar."""
    for v in values:
        ax.scatter([x], [v], s=size, color=colour, zorder=5, lw=0.6, edgecolor=SURFACE)


def save(fig, out, name: str, dpi: int = 200):
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  {out / f'{name}.png'}")


__all__ = ["SURFACE", "INK", "INK2", "MUTED", "GRID", "AXIS", "SERIES", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8",
           "GOOD", "WARN", "SERIOUS", "CRIT", "W", "H", "RC", "rate_axis", "bar_labels", "seed_dots", "save", "plt"]
