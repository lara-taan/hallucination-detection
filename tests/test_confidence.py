import numpy as np
import pytest

from src.confidence import (
    PlattCalibrator,
    best_evidence,
    brier_score,
    expected_calibration_error,
    review_curve,
    verdict_confidence,
)


def test_ece_and_brier_on_known_values():
    # Ten sentences at 0.9, of which only five are unsupported: the gap is 0.4.
    labels, probabilities = [1] * 5 + [0] * 5, [0.9] * 10
    assert expected_calibration_error(labels, probabilities) == pytest.approx(0.4)
    assert brier_score(labels, probabilities) == pytest.approx((5 * 0.01 + 5 * 0.81) / 10)
    assert brier_score([1, 0], [1.0, 0.0]) == 0


def test_calibration_fixes_overconfidence_and_keeps_the_order():
    rng = np.random.default_rng(0)
    true = rng.uniform(0.02, 0.98, 20000)
    labels = (rng.random(len(true)) < true).astype(int)
    logit = np.log(true / (1 - true))
    overconfident = 1 / (1 + np.exp(-(3 * logit + 1)))
    fixed = PlattCalibrator().fit(overconfident, labels).transform(overconfident)
    assert expected_calibration_error(labels, fixed) < 0.02
    assert expected_calibration_error(labels, overconfident) > 0.08
    assert (np.argsort(fixed[:500]) == np.argsort(overconfident[:500])).all()


def test_evidence_is_the_supporting_chunk_or_else_the_closest():
    positions = [[4, 2, 7], [4, 2, 7], [4, -1, -1]]
    support = [[0.1, 0.9, 0.2], [0.1, 0.4, 0.2], [0.1, np.nan, np.nan]]
    assert best_evidence(positions, support).tolist() == [1, 0, 0]


def test_review_curve_removes_uncertain_errors_first():
    labels, verdicts = [1, 0, 0, 1], [0, 0, 0, 1]
    confidence = verdict_confidence([0.4, 0.1, 0.05, 0.9], verdicts)
    curve = review_curve(labels, verdicts, confidence)
    # The one error is the least confident verdict, so one review removes it.
    assert curve["error_rate"].tolist() == [0.25, 0, 0, 0]
    assert curve["errors_seen"].tolist() == [0, 1, 1, 1]
