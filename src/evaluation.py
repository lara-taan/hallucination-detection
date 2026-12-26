"""Metrics, threshold selection and confidence intervals, shared by all methods.

The positive class (1) is always "unsupported" / "hallucinated". Every method
gives each sentence a score: the higher, the more likely it is unsupported.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


def best_f1_threshold(labels, scores):
    """Return the score threshold with the highest F1. Use on validation only."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The last point has no threshold: it is the "predict nothing" end.
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1)])


def compute_metrics(labels, scores, threshold):
    """Compute all metrics for one method; positive means score >= threshold.

    - precision: of the flagged items, how many are really unsupported?
    - recall: of the unsupported items, how many were flagged?
    - F1: the balance of the two. Macro-F1 averages the F1 of both classes.
    - AUROC and PR-AUC judge the ranking, whatever the threshold. PR-AUC is
      stricter when positives are rare: random scores give the positive rate.
    """
    predictions = np.asarray(scores) >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "auroc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_intervals(labels, scores, groups, threshold, n_samples, seed):
    """Return 95% confidence intervals, resampling whole questions.

    Sentences from one question are related, so drawing them one by one would
    make the intervals too narrow. We redraw questions (source_id) instead.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    rows_of = list(pd.Series(range(len(labels))).groupby(np.asarray(groups)).indices.values())
    rng = np.random.default_rng(seed)
    names = ("precision", "recall", "f1", "macro_f1", "auroc", "pr_auc")
    samples = []
    for _ in range(n_samples):
        drawn = rng.integers(len(rows_of), size=len(rows_of))
        rows = np.concatenate([rows_of[i] for i in drawn])
        metrics = compute_metrics(labels[rows], scores[rows], threshold)
        samples.append([metrics[name] for name in names])
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return {name: [float(l), float(h)] for name, l, h in zip(names, low, high)}


def to_answer_level(sentences, scores):
    """Turn sentence scores into answer scores by taking the maximum.

    One unsupported sentence is enough to make an answer hallucinated, so an
    answer is as suspicious as its most suspicious sentence.
    """
    table = sentences[["response_id", "source_id", "label"]].assign(score=np.asarray(scores))
    return table.groupby("response_id", sort=False).agg(
        source_id=("source_id", "first"), label=("label", "max"), score=("score", "max")
    )


def evaluate(sentences, scores, config, thresholds=None):
    """Score one method at sentence and answer level.

    `thresholds` gives the fixed threshold of each level, as on test. Without it,
    each level gets the one with the best F1: use this on validation only.
    Constant scores (M0) get no 95% intervals, which would say nothing.
    """
    answers = to_answer_level(sentences, scores)
    levels = {
        "sentence": (sentences["label"], scores, sentences["source_id"]),
        "answer": (answers["label"], answers["score"], answers["source_id"]),
    }
    report = {}
    for level, (labels, values, groups) in levels.items():
        chosen = thresholds[level] if thresholds else best_f1_threshold(labels, values)
        report[level] = compute_metrics(labels, values, chosen)
        if np.ptp(values) > 0:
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


def compare_rankings(sentences, scores_a, scores_b, n_samples, seed):
    """Measure how much better method B ranks than method A, with 95% intervals.

    Both methods are scored on the same redrawn questions, so luck in the draw
    affects both equally. If an interval excludes 0, the gap is unlikely to be
    chance.
    """
    metrics = {"auroc": roc_auc_score, "pr_auc": average_precision_score}
    a, b = to_answer_level(sentences, scores_a), to_answer_level(sentences, scores_b)
    levels = {
        "sentence": (sentences["label"], scores_a, scores_b, sentences["source_id"]),
        "answer": (a["label"], a["score"], b["score"], a["source_id"]),
    }
    report = {}
    for level, columns in levels.items():
        labels, first, second, groups = map(np.asarray, columns)
        rows_of = list(pd.Series(range(len(labels))).groupby(groups).indices.values())
        rng = np.random.default_rng(seed)
        samples = {name: [] for name in metrics}
        for _ in range(n_samples):
            drawn = rng.integers(len(rows_of), size=len(rows_of))
            rows = np.concatenate([rows_of[i] for i in drawn])
            for name, metric in metrics.items():
                samples[name].append(
                    metric(labels[rows], second[rows]) - metric(labels[rows], first[rows])
                )
        report[level] = {
            name: {
                "difference": float(metric(labels, second) - metric(labels, first)),
                "ci95": np.percentile(samples[name], [2.5, 97.5]).tolist(),
            }
            for name, metric in metrics.items()
        }
    return report


def ranking_drop(first, second, n_samples, seed):
    """Measure how much AUROC changes from one dataset to another, with 95% intervals.

    `first` and `second` are (labels, scores, groups) of the same method. The two
    datasets share no question, so each one is redrawn on its own. AUROC is used
    because, unlike PR-AUC and F1, it does not depend on how common errors are.
    """
    rng = np.random.default_rng(seed)
    values, samples = [], []
    for labels, scores, groups in (first, second):
        labels, scores = np.asarray(labels), np.asarray(scores)
        rows_of = list(pd.Series(range(len(labels))).groupby(np.asarray(groups)).indices.values())
        values.append(roc_auc_score(labels, scores))
        drawn_values = []
        for _ in range(n_samples):
            drawn = rng.integers(len(rows_of), size=len(rows_of))
            rows = np.concatenate([rows_of[i] for i in drawn])
            drawn_values.append(roc_auc_score(labels[rows], scores[rows]))
        samples.append(np.array(drawn_values))
    return {
        "difference": float(values[1] - values[0]),
        "ci95": np.percentile(samples[1] - samples[0], [2.5, 97.5]).tolist(),
    }
