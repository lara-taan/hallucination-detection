"""Check the NLI verification logic with a fake model, so it runs instantly."""

import numpy as np
import pandas as pd
import pytest

from src.verification import cached_nli, combine_evidence, nli_features, nli_scores, verify

SETTINGS = {"revision": "v1"}


class FakeNLI:
    """Entailment is 1 when the premise contains the hypothesis, otherwise 0."""

    def __init__(self):
        self.pairs_scored = 0

    def predict(self, premises, hypotheses):
        self.pairs_scored += len(premises)
        entailed = [float(h in p) for p, h in zip(premises, hypotheses)]
        # Columns come in another order on purpose: the code must use the names.
        return pd.DataFrame(
            {"contradiction": 0.0, "entailment": entailed, "neutral": [1 - e for e in entailed]}
        )


def test_verify_matches_each_sentence_with_its_own_chunks(tmp_path):
    model = FakeNLI()
    sentences = pd.DataFrame({"text": ["cats purr", "dogs bark", "cats purr"]})
    chunks = pd.DataFrame({"text": ["cats purr often", "dogs run"]})
    positions = np.array([[0, 1], [1, -1], [0, 1]])
    result = verify(sentences, chunks, positions, SETTINGS, tmp_path, lambda: model)

    assert result[:, 0, 0].tolist() == [1, 0, 1]
    assert np.isnan(result[1, 1]).all()  # this sentence has only one chunk
    assert model.pairs_scored == 3  # the repeated sentence is scored once


def test_stopped_run_resumes(tmp_path):
    texts = [str(i) for i in range(5)]
    first = FakeNLI()
    complete = cached_nli(texts, texts, SETTINGS, tmp_path, lambda: first, block_size=2)
    next(tmp_path.glob("nli_*/0001.npy")).unlink()

    second = FakeNLI()
    resumed = cached_nli(texts, texts, SETTINGS, tmp_path, lambda: second, block_size=2)
    assert second.pairs_scored == 2  # only the missing block
    assert resumed.tolist() == complete.tolist()


def test_nli_scores_use_the_best_evidence_within_top_k():
    # One sentence, two chunks: [entailment, neutral, contradiction].
    probabilities = np.array([[[0.2, 0.7, 0.1], [0.9, 0.0, 0.1]]])
    assert nli_scores(probabilities, 1)["not_supported"] == pytest.approx([0.8])
    assert nli_scores(probabilities, 2)["not_supported"] == pytest.approx([0.1])
    assert nli_scores(probabilities, 2)["contradicted"] == pytest.approx([0.1])


def test_nli_features_ignore_missing_chunks_and_stay_finite():
    missing = [np.nan] * 3
    probabilities = np.array([[[0.5, 0.5, 0.0], missing], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]])
    features = nli_features(probabilities, 2)
    assert features["entailment"][0] == pytest.approx(0)
    assert np.isfinite(features.to_numpy()).all()
    assert features["entailment"][1] == features["contradiction"][1] > 10


def test_combined_evidence_follows_the_source_order():
    positions = np.array([[2, 0], [1, -1]])
    assert combine_evidence(["a", "b", "c"], positions) == ["a c", "b"]
