"""Turn scores into probabilities, and measure how far they can be trusted."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Correct a score with two numbers, p = sigmoid(slope * logit(score) + intercept).

    M1, M4 and M5 were trained with a higher weight on the rare class, so their
    scores are too high to be read as probabilities. The slope softens (or
    sharpens) the scores and the intercept shifts them. A positive slope keeps
    their order, so rankings and verdicts stay the same.
    """

    def __init__(self, slope=None, intercept=None):
        self.slope, self.intercept = slope, intercept

    @staticmethod
    def _logit(scores):
        scores = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(scores / (1 - scores))

    def fit(self, scores, labels):
        """Fit the two numbers. Use on validation only."""
        # C is huge, so there is no regularisation; and no class weights, because
        # the probabilities must match the real share of unsupported sentences.
        model = LogisticRegression(C=1e6).fit(self._logit(scores).reshape(-1, 1), labels)
        self.slope, self.intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
        if self.slope <= 0:
            raise ValueError("The scores do not rise with the labels")
        return self

    def transform(self, scores):
        """Return calibrated probabilities."""
        return 1 / (1 + np.exp(-(self.slope * self._logit(scores) + self.intercept)))


def reliability_table(labels, probabilities, n_bins=10):
    """Group sentences by probability and compare it with what really happened."""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    bins = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    table = pd.DataFrame({"bin": bins, "predicted": probabilities, "observed": labels})
    return table.groupby("bin").agg(
        sentences=("observed", "size"),
        predicted=("predicted", "mean"),
        observed=("observed", "mean"),
    )


def expected_calibration_error(labels, probabilities, n_bins=10):
    """ECE: the average gap between predicted and observed rates, by bin size."""
    table = reliability_table(labels, probabilities, n_bins)
    gaps = (table["predicted"] - table["observed"]).abs()
    return float((gaps * table["sentences"]).sum() / table["sentences"].sum())


def brier_score(labels, probabilities):
    """Mean squared gap between probability and label: 0 is perfect."""
    return float(np.mean((np.asarray(probabilities) - np.asarray(labels)) ** 2))


def bootstrap(metric, groups, n_samples, seed):
    """Return the 95% interval of `metric(rows)`, redrawing whole questions."""
    rows_of = list(pd.Series(range(len(groups))).groupby(np.asarray(groups)).indices.values())
    rng = np.random.default_rng(seed)
    values = [
        metric(np.concatenate([rows_of[i] for i in rng.integers(len(rows_of), size=len(rows_of))]))
        for _ in range(n_samples)
    ]
    return np.percentile(values, [2.5, 97.5]).tolist()


def best_evidence(positions, support):
    """Return the column of the chunk to show for each sentence.

    `positions` lists each sentence's chunks, the closest in meaning first (-1 for
    none), and `support` their entailment probability from M3. The strongest one is
    shown if it is more likely than not to support the sentence. If none is, their
    differences are noise, so the closest chunk is shown instead.
    """
    support = np.where(np.asarray(positions) >= 0, support, -1)
    return np.where(support.max(axis=1) > 0.5, support.argmax(axis=1), 0)


def verdict_confidence(probabilities, verdicts):
    """Probability that each verdict is right, according to the model itself."""
    probabilities = np.asarray(probabilities)
    return np.where(np.asarray(verdicts) == 1, probabilities, 1 - probabilities)


def review_curve(labels, verdicts, confidence):
    """Send the least confident sentences to a person first.

    Row k says what happens when k sentences are reviewed: the error rate among
    the sentences left to the model, and the errors that the reviewer has seen.
    """
    order = np.argsort(np.asarray(confidence), kind="stable")
    wrong = (np.asarray(labels) != np.asarray(verdicts))[order]
    total = len(wrong)
    seen = np.concatenate([[0], np.cumsum(wrong)[:-1]])
    reviewed = np.arange(total)
    return pd.DataFrame(
        {
            "reviewed_share": reviewed / total,
            "error_rate": (wrong.sum() - seen) / (total - reviewed),
            "errors_seen": seen,
        }
    )
