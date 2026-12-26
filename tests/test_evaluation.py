"""Check the metrics against values worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    best_f1_threshold, bootstrap_intervals, compute_metrics, evaluate, ranking_drop,
    to_answer_level,
)


def test_metrics_match_hand_calculation():
    # Threshold 0.5 flags items 0, 1 and 2: two are right, and item 3 is missed.
    metrics = compute_metrics([1, 1, 0, 1, 0, 0], [0.9, 0.8, 0.7, 0.2, 0.1, 0.0], 0.5)
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    # 8 of the 9 (positive, negative) pairs are in the right order.
    assert metrics["auroc"] == pytest.approx(8 / 9)


def test_constant_scores_have_no_skill():
    metrics = compute_metrics([1, 0, 0, 0], [0.0] * 4, 0.5)
    assert metrics["f1"] == 0
    assert metrics["auroc"] == 0.5
    assert metrics["pr_auc"] == 0.25  # the positive rate


def test_best_threshold_separates_the_classes():
    assert best_f1_threshold([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.9]) == 0.6


def test_answer_takes_its_highest_sentence_score():
    sentences = pd.DataFrame(
        {"response_id": ["a", "a", "b"], "source_id": ["s", "s", "t"], "label": [0, 1, 0]}
    )
    answers = to_answer_level(sentences, [0.2, 0.7, 0.4])
    assert answers["score"].tolist() == [0.7, 0.4]
    assert answers["label"].tolist() == [1, 0]


def test_bootstrap_is_reproducible_and_surrounds_the_score():
    rng = np.random.default_rng(0)
    labels = np.tile([0, 0, 1], 60)
    scores = labels * 0.3 + rng.random(180)
    groups = np.repeat(np.arange(30), 6)
    first = bootstrap_intervals(labels, scores, groups, 0.6, 50, seed=1)
    assert first == bootstrap_intervals(labels, scores, groups, 0.6, 50, seed=1)
    low, high = first["auroc"]
    assert low < compute_metrics(labels, scores, 0.6)["auroc"] < high


def test_evaluate_uses_the_given_thresholds():
    sentences = pd.DataFrame(
        {
            "response_id": list("aabbccdd"),
            "source_id": list("aabbccdd"),
            "label": [0, 1, 0, 0, 1, 0, 0, 0],
        }
    )
    scores = np.array([0.1, 0.9, 0.2, 0.6, 0.4, 0.3, 0.1, 0.2])
    config = {"evaluation": {"bootstrap_samples": 5}, "seed": 0}
    report = evaluate(sentences, scores, config, {"sentence": 0.8, "answer": 0.5})
    assert report["sentence"]["confusion_matrix"] == {"tn": 6, "fp": 0, "fn": 1, "tp": 1}
    assert report["answer"]["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_ranking_drop_compares_two_datasets():
    labels = [0, 1, 0, 1] * 10
    perfect, reversed_scores = labels, [1 - label for label in labels]
    # Every redraw needs both classes, so each group holds both here.
    groups = [str(i // 4) for i in range(40)]
    drop = ranking_drop((labels, perfect, groups), (labels, reversed_scores, groups), 50, 0)
    assert drop["difference"] == -1 and drop["ci95"] == [-1, -1]
    same = ranking_drop((labels, perfect, groups), (labels, perfect, groups), 50, 0)
    assert same["difference"] == 0
