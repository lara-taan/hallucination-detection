"""Shared chart style, so every figure in the project looks the same."""

import matplotlib.pyplot as plt

# Colour-blind-safe pair, always used in this order.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def set_style():
    """Apply the project style to all matplotlib figures."""
    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": BASELINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def horizontal_bars(ax, names, values, title, label_format="{:.1f}%"):
    """Draw one horizontal bar per name, first name on top, value at the tip."""
    bars = ax.barh(names, values, height=0.5, color=BLUE)
    ax.bar_label(bars, [label_format.format(v) for v in values], padding=4, color=INK)
    ax.invert_yaxis()
    ax.set_title(title)
    # Every bar carries its value, so the value axis would only repeat it.
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, max(values) * 1.18)


def histogram(ax, values, bins, title, unit):
    """Draw a distribution with its median marked."""
    ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.8)
    median = values.median()
    ax.axvline(median, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.annotate(
        f"median {median:.0f}",
        (median, 1),
        xycoords=("data", "axes fraction"),
        xytext=(5, -4),
        textcoords="offset points",
        va="top",
        color=INK,
    )
    ax.set_title(title)
    ax.set_xlabel(unit)
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.yaxis.set_major_formatter("{x:,.0f}")


def save_figure(figure, path):
    """Save a figure, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
