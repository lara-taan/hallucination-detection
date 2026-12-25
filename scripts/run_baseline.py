"""Train M0 (majority class) and M1 (word overlap) and score them on validation.

The test split is dropped as soon as the file is read. It is used only once, in
the final evaluation.

Run from the project root:  python -m scripts.run_baseline
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score

from src.config import load_config
from src.data import get_passages, load_jsonl
from src.evaluation import (
    best_f1_threshold, bootstrap_intervals, compute_metrics, to_answer_level,
)
from src.features import LEXICAL_FEATURES, LexicalFeatures
from src.models import fit_best_classifier
from src.plots import BLUE, INK, MUTED, save_figure, set_style


def evaluate(sentences, scores, config, threshold=None):
    """Score one method at sentence and answer level.

    Without a given threshold, each level gets the one with the best F1, plus
    95% intervals. (M0 has a fixed threshold and constant scores, so intervals
    would say nothing about it.)
    """
    answers = to_answer_level(sentences, scores)
    levels = {
        "sentence": (sentences["label"], scores, sentences["source_id"]),
        "answer": (answers["label"], answers["score"], answers["source_id"]),
    }
    report = {}
    for level, (labels, values, groups) in levels.items():
        chosen = best_f1_threshold(labels, values) if threshold is None else threshold
        report[level] = compute_metrics(labels, values, chosen)
        if threshold is None:
            report[level]["ci95"] = bootstrap_intervals(
                labels, values, groups, chosen,
                config["evaluation"]["bootstrap_samples"], config["seed"],
            )
    return report


def recall_by_type(sentences, scores, threshold):
    """Share of unsupported sentences found, for each type of hallucination."""
    table = sentences.assign(found=np.asarray(scores) >= threshold)
    by_type = table[table["label"] == 1].explode("label_types").groupby("label_types")
    return {
        name: {"sentences": len(group), "recall": float(group["found"].mean())}
        for name, group in by_type
    }


def plot_precision_recall(sentences, scores, report):
    """Draw precision against recall for M1, with the no-skill level for reference."""
    answers = to_answer_level(sentences, scores)
    panels = {
        "sentence": ("Sentences", sentences["label"], scores),
        "answer": ("Answers", answers["label"], answers["score"]),
    }
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    for ax, (level, (title, labels, values)) in zip(axes, panels.items()):
        precision, recall, _ = precision_recall_curve(labels, values)
        # Skip the artificial last point (recall 0, precision 1).
        ax.plot(recall[:-1], precision[:-1], color=BLUE, linewidth=2)
        rate = labels.mean()
        ax.axhline(rate, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.annotate(f"no skill: {rate:.2f}", (1, rate), xytext=(0, -5),
                    textcoords="offset points", ha="right", va="top", color=INK)
        chosen = report[level]
        ax.plot(chosen["recall"], chosen["precision"], "o", color=BLUE, markersize=9,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"F1 {chosen['f1']:.2f}",
                    (chosen["recall"], chosen["precision"]), xytext=(8, 8),
                    textcoords="offset points", color=INK)
        ax.set(title=f"{title} (M1, validation)", xlabel="recall", xlim=(0, 1), ylim=(0, 1))
        ax.grid()
    axes[0].set_ylabel("precision")
    return figure


def main():
    config = load_config()
    paths = config["paths"]
    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    train = table[table["split"] == "train"]
    validation = table[table["split"] == "validation"]
    source_ids = set(train["source_id"]) | set(validation["source_id"])
    passages = {
        source["source_id"]: get_passages(source)
        for source in load_jsonl(paths["raw_data"] / "source_info.jsonl")
        if source["source_id"] in source_ids
    }

    # M0: always predict the majority class ("supported").
    majority = DummyClassifier(strategy="most_frequent").fit(train[["start"]], train["label"])
    m0_scores = majority.predict_proba(validation[["start"]])[:, 1]

    # M1: lexical features and logistic regression, both fitted on train only.
    extractor = LexicalFeatures().fit(train, passages)
    train_x = extractor.transform(train, passages)
    validation_x = extractor.transform(validation, passages)
    model, best_c, pr_auc_by_c = fit_best_classifier(
        train_x, train["label"], validation_x, validation["label"],
        config["m1"]["c_values"],
    )
    m1_scores = model.predict_proba(validation_x)[:, 1]

    # Sanity check: how well does the number of sentences alone rank answers?
    answers = to_answer_level(validation, m1_scores)
    sentence_counts = validation.groupby("response_id", sort=False).size()

    m1_report = evaluate(validation, m1_scores, config)
    report = {
        "split": "validation",
        "note": "C and the thresholds were chosen on this same split, so the "
                "scores are slightly optimistic. The test split was not used.",
        "M0": evaluate(validation, m0_scores, config, threshold=0.5),
        "M1": {
            **m1_report,
            "sentence_recall_by_type": recall_by_type(
                validation, m1_scores, m1_report["sentence"]["threshold"]
            ),
            "chosen_c": best_c,
            "pr_auc_by_c": pr_auc_by_c,
            "weights_on_scaled_features": dict(
                zip(LEXICAL_FEATURES, model[-1].coef_[0].tolist())
            ),
            "auroc_of_each_feature_alone": {
                # A high overlap means "supported", so its sign is flipped.
                name: float(roc_auc_score(
                    validation["label"],
                    validation_x[name] * (1 if name == "missing_words" else -1),
                ))
                for name in LEXICAL_FEATURES
            },
        },
        "answer_auroc_from_sentence_count_only": float(
            roc_auc_score(answers["label"], sentence_counts.loc[answers.index])
        ),
    }
    (paths["results"] / "baseline_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    paths["cache"].mkdir(parents=True, exist_ok=True)
    np.save(paths["cache"] / "m1_validation_scores.npy", m1_scores)

    set_style()
    figure = plot_precision_recall(validation, m1_scores, report["M1"])
    save_figure(figure, paths["results"] / "figures" / "baseline_precision_recall.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
