"""Check that the pretrained models behave as expected.

Skipped when the models are not on this computer, so tests never download them.
"""

import pytest
from huggingface_hub import try_to_load_from_cache

from src.config import load_config

MODELS = load_config()["models"]


def needs_model(role):
    settings = MODELS[role]
    path = try_to_load_from_cache(
        settings["name"], "model.safetensors", revision=settings["revision"]
    )
    return pytest.mark.skipif(not isinstance(path, str), reason=f"{role} model not downloaded")


@needs_model("nli")
def test_nli_labels_mean_what_they_say():
    from src.neural import NLIModel

    premise = "Bake the bread at 350 degrees for 40 minutes."
    hypotheses = [
        "The bread is baked for 40 minutes.",
        "The bread is never baked.",
        "The bread was invented in France.",
    ]
    result = NLIModel(MODELS["nli"]).predict([premise] * 3, hypotheses)
    assert result.idxmax(axis=1).tolist() == ["entailment", "contradiction", "neutral"]
    assert result.sum(axis=1).tolist() == pytest.approx([1, 1, 1], abs=1e-5)


@needs_model("embedding")
def test_similar_meaning_gives_similar_vectors():
    from src.neural import Embedder

    cat, kitten, tax = Embedder(MODELS["embedding"]).encode(
        ["A cat is sleeping.", "A kitten takes a nap.", "Tax returns are due in April."]
    )
    assert cat @ cat == pytest.approx(1, abs=1e-5)
    assert cat @ kitten > cat @ tax
