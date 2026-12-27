"""Draw the model comparison shown in the README, from the saved test results.

It only reads results/test_results.json, so it needs no data and no model.
Run from the project root:  python -m scripts.plot_comparison
"""

import json

import matplotlib.pyplot as plt

from src.config import load_config
from src.plots import BASELINE, INK, METHOD_COLORS, MUTED, save_figure, set_style

NAMES = {
    "M0": "M0  Always “supported”",
    "M1": "M1  Word overlap (baseline)",
    "M2": "M2  Sentence embeddings",
    "M3": "M3  Pretrained NLI",
    "M4": "M4  M1 to M3 combined",
    "M5": "M5  Fine-tuned NLI",
}
METRICS = {"f1": "F1", "pr_auc": "PR-AUC", "auroc": "AUROC"}


def plot_comparison(methods):
    """Draw sentence-level F1, PR-AUC and AUROC per method, with 95% intervals.

    `methods` is the "methods" part of test_results.json. The final model keeps its
    colour from the other figures; the methods it is compared with are grey.
    """
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained", sharey=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for row, name in enumerate(NAMES):
            scores = methods[name]["sentence"]
            value = scores[metric]
            # M0 never changes its answer, so it has no interval.
            low, high = scores["ci95"][metric] if "ci95" in scores else (value, value)
            final = name == "M5"
            ax.barh(row, value, height=0.62, color=METHOD_COLORS["M5"] if final else BASELINE)
            if high > low:
                ax.plot([low, high], [row, row], color=INK, linewidth=1.4)
            ax.annotate(f"{value:.3f}", (high, row), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK, fontweight="bold" if final else "normal")
        ax.set(title=title, xlim=(0, 1.13))
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(NAMES)), list(NAMES.values()), color=INK)
    axes[0].invert_yaxis()
    figure.supxlabel(
        "Sentence level, QA test set. Black lines: 95% intervals. "
        "Without skill, PR-AUC is 0.065 and AUROC is 0.5.".replace(
            "0.065", f"{methods['M0']['sentence']['pr_auc']:.3f}"),
        fontsize=9, color=MUTED,
    )
    return figure


def main():
    results = load_config()["paths"]["results"]
    test = json.loads((results / "test_results.json").read_text(encoding="utf-8"))
    set_style()
    save_figure(plot_comparison(test["methods"]), results / "figures" / "model_comparison.png")


if __name__ == "__main__":
    main()
