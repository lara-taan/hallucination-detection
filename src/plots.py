"""Shared chart style, so every figure in the project looks the same."""

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from src.evaluation import to_answer_level

# Colour-blind-safe colours, always used in this order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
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


def plot_precision_recall(sentences, methods):
    """Draw precision against recall, with the no-skill level for reference.

    `methods` maps a name to (sentence scores, report from `evaluate`). The dot
    on each curve is the chosen threshold.
    """
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    colors = (BLUE, ORANGE, AQUA, YELLOW)
    for (name, (scores, report)), color in zip(methods.items(), colors, strict=False):
        answers = to_answer_level(sentences, scores)
        data = {
            "sentence": (sentences["label"], scores),
            "answer": (answers["label"], answers["score"]),
        }
        for ax, (level, (labels, values)) in zip(axes, data.items()):
            precision, recall, _ = precision_recall_curve(labels, values)
            chosen = report[level]
            # Skip the artificial last point (recall 0, precision 1).
            ax.plot(recall[:-1], precision[:-1], color=color, linewidth=2,
                    label=f"{name} (best F1 {chosen['f1']:.2f})")
            ax.plot(chosen["recall"], chosen["precision"], "o", color=color, markersize=9,
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
    for ax, title, labels in zip(
        axes, ("Sentences", "Answers"), (sentences["label"], answers["label"])
    ):
        rate = labels.mean()
        ax.axhline(rate, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.annotate(f"no skill: {rate:.2f}", (1, rate), xytext=(0, -5),
                    textcoords="offset points", ha="right", va="top", color=INK)
        ax.set(title=f"{title} (validation)", xlabel="recall", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper right")
        ax.grid()
    axes[0].set_ylabel("precision")
    return figure


def save_figure(figure, path):
    """Save a figure, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
