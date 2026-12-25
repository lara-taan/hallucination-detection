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
