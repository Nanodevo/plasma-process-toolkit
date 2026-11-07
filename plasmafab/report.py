"""Plot style and drawing helpers for the rendered case-study reports.

One palette and one set of conventions for every figure on the report pages:
thin lines, labelled axes with units, events and limits named on the chart
instead of in a legend where possible.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
VIOLET = "#6250d6"
RED = "#e34948"
INK = "#0b0b0b"
MUTED = "#52514e"
BAND = "#e9eef6"
WINDOW = "#cdeedd"


def use() -> None:
    """Apply the report style to every figure that follows."""
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 150,
        "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "lines.linewidth": 1.4,
    })


def limits(ax, chart: dict, x_text: float, center: bool = True) -> None:
    """Draw the control limits (and centre line) of an I-MR chart, labelled."""
    for y, lab in [(chart["ucl"], "upper control limit"),
                   (chart["lcl"], "lower control limit")]:
        ax.axhline(y, color=RED, lw=1)
        ax.text(x_text, y, lab, va="bottom", ha="left", fontsize=8.5, color=MUTED)
    if center:
        ax.axhline(chart["center"], color=MUTED, lw=1, ls="--")
        ax.text(x_text, chart["center"], "centre line", va="bottom", ha="left",
                fontsize=8.5, color=MUTED)


def event(ax, x: float, label: str, color: str = ORANGE,
          y: float = 0.97, side: str = "left") -> None:
    """Vertical marker for an event (maintenance, fix, injected fault)."""
    ax.axvline(x, color=color, lw=1.5)
    ax.text(x + (-0.6 if side == "left" else 0.6), y, label,
            transform=ax.get_xaxis_transform(), ha="right" if side == "left" else "left",
            va="top", color=color, fontsize=9)
