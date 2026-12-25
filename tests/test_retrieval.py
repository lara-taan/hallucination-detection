"""Check evidence retrieval, with small hand-made vectors instead of a model."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import compare_rankings
from src.retrieval import cached_embeddings, retrieve


def test_retrieve_ranks_only_chunks_of_the_same_source():
    sentences = pd.DataFrame({"source_id": ["b", "a"]}, index=[10, 20])
    chunks = pd.DataFrame({"source_id": ["a", "a", "b"]}, index=[5, 6, 7])
    chunk_vectors = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    sentence_vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)

    positions, similarities = retrieve(sentences, sentence_vectors, chunks, chunk_vectors, 2)
    # "b" has one chunk, so its second place stays empty.
    assert positions.tolist() == [[2, -1], [1, 0]]
    assert similarities[0, 0] == 0 and np.isnan(similarities[0, 1])
    assert similarities[1].tolist() == pytest.approx([0.8, 0])


def test_embeddings_are_computed_once_per_text_and_model(tmp_path):
    calls = []

    class FakeEmbedder:
        def encode(self, texts):
            calls.append(list(texts))
            return np.ones((len(texts), 2))

    for texts, revision in ((["x"], "v1"), (["x"], "v1"), (["y"], "v1"), (["x"], "v2")):
        cached_embeddings(texts, {"revision": revision}, tmp_path, FakeEmbedder)
    assert calls == [["x"], ["y"], ["x"]]


def test_compare_rankings_sees_a_clear_improvement():
    sentences = pd.DataFrame(
        {
            "response_id": np.repeat(np.arange(40), 3),
            "source_id": np.repeat(np.arange(20), 6),
            "label": np.tile([0, 0, 1, 0, 0, 0], 20),
        }
    )
    noise = np.random.default_rng(0).random(120)
    result = compare_rankings(sentences, noise, sentences["label"] + noise, 50, seed=0)
    assert result["sentence"]["auroc"]["ci95"][0] > 0
    same = compare_rankings(sentences, noise, noise, 50, seed=0)
    assert same["answer"]["pr_auc"] == {"difference": 0.0, "ci95": [0.0, 0.0]}
