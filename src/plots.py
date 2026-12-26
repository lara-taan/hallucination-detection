"""Shared chart style, so every figure in the project looks the same."""

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from src.evaluation import to_answer_level

# Colour-blind-safe colours, always used in this order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
# Each method keeps its colour in every figure.
METHOD_COLORS = {"M1": BLUE, "M2": ORANGE, "M3": AQUA, "M4": YELLOW, "M5": MAGENTA}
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


def plot_precision_recall(sentences, methods, split="validation"):
    """Draw precision against recall, with the no-skill level for reference.

    `methods` maps a name to (sentence scores, report from `evaluate`). The dot
    on each curve is the chosen threshold. It has the best F1 on validation, but
    not necessarily on test.
    """
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    f1_name = "best F1" if split == "validation" else "F1"
    for name, (scores, report) in methods.items():
        color = METHOD_COLORS[name]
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
                    label=f"{name} ({f1_name} {chosen['f1']:.2f})")
            ax.plot(chosen["recall"], chosen["precision"], "o", color=color, markersize=9,
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
    for ax, title, labels in zip(
        axes, ("Sentences", "Answers"), (sentences["label"], answers["label"])
    ):
        rate = labels.mean()
        ax.axhline(rate, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.annotate(f"no skill: {rate:.2f}", (1, rate), xytext=(0, -5),
                    textcoords="offset points", ha="right", va="top", color=INK)
        ax.set(title=f"{title} ({split})", xlabel="recall", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper right")
        ax.grid()
    axes[0].set_ylabel("precision")
    return figure


def plot_training_curves(histories):
    """Draw loss and validation PR-AUC by epoch, one colour per learning rate.

    Training loss falling while validation loss rises is the sign of overfitting.
    Epoch 0 is the model before fine-tuning.
    """
    figure, (loss_ax, score_ax) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for (rate, history), color in zip(histories.items(), (BLUE, ORANGE), strict=True):
        epochs = [row["epoch"] for row in history]
        trained = history[1:]  # there is no training loss before training
        loss_ax.plot(epochs[1:], [row["train_loss"] for row in trained], "o--",
                     color=color, label=f"train, learning rate {rate}")
        loss_ax.plot(epochs, [row["validation_loss"] for row in history], "o-",
                     color=color, label=f"validation, learning rate {rate}")
        scores = [row["pr_auc"] for row in history]
        score_ax.plot(epochs, scores, "o-", color=color, label=f"learning rate {rate}")
    loss_ax.set(title="Loss", xlabel="epoch")
    score_ax.set(title="Sentence PR-AUC (validation)", xlabel="epoch")
    for ax in (loss_ax, score_ax):
        ax.grid()
        ax.legend()
    return figure


def plot_reliability(tables):
    """Draw predicted against observed rates. On the diagonal, 0.7 means 70%.

    `tables` maps a title to its reliability table. Larger dots hold more sentences.
    """
    figure, axes = plt.subplots(1, len(tables), figsize=(9, 4.2), layout="constrained",
                                sharey=True)
    for ax, (title, table) in zip(axes, tables.items()):
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.plot(table["predicted"], table["observed"], color=BLUE, linewidth=2)
        ax.scatter(table["predicted"], table["observed"], s=30 + table["sentences"] ** 0.5 * 4,
                   color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.set(title=title, xlabel="predicted probability of unsupported",
               xlim=(-0.05, 1.05), ylim=(-0.05, 1.05))
        ax.grid()
    axes[0].set_ylabel("share really unsupported")
    axes[0].annotate("perfect", (0.3, 0.3), xytext=(-6, 6), textcoords="offset points",
                     ha="right", color=INK)
    return figure


def plot_review(curves):
    """Draw the error rate left as more sentences go to a person, per method."""
    figure, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for name, curve in curves.items():
        # The last few points average over almost no sentences.
        part = curve[curve["reviewed_share"] <= 0.9]
        ax.plot(100 * part["reviewed_share"], 100 * part["error_rate"],
                color=METHOD_COLORS[name], linewidth=2, label=name)
    ax.set(title="Errors left after human review (test)", xlim=(0, 90),
           xlabel="least certain sentences sent to a person (%)",
           ylabel="wrong verdicts among the rest (%)")
    ax.set_ylim(bottom=0)
    ax.grid()
    ax.legend()
    return figure


def plot_generalisation(aurocs, names):
    """Draw each method's AUROC on two datasets, joined by a line showing the change.

    `aurocs` maps a level to {method: (first, second)}; `names` are the datasets.
    """
    figure, axes = plt.subplots(1, len(aurocs), figsize=(9, 3.6), layout="constrained",
                                sharey=True)
    for ax, (level, methods) in zip(axes, aurocs.items()):
        for row, (first, second) in enumerate(methods.values()):
            ax.plot([first, second], [row, row], color=BASELINE, linewidth=2, zorder=1)
            for value, color in ((first, BLUE), (second, ORANGE)):
                ax.scatter(value, row, s=80, color=color, edgecolor="white", linewidth=1.5,
                           zorder=2, label=names[color == ORANGE] if row == 0 else None)
                # The label goes on the outer side of the pair, clear of the line.
                outer = 1 if value == max(first, second) else -1
                ax.annotate(f"{value:.2f}", (value, row), xytext=(9 * outer, 0),
                            textcoords="offset points", va="center", color=INK,
                            ha="left" if outer == 1 else "right")
        ax.set(title=f"{level.capitalize()} AUROC", xlim=(0.45, 1))
        ax.set_yticks(range(len(methods)), list(methods))
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left")
    return figure


def save_figure(figure, path):
    """Save a figure, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
