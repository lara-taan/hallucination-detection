"""Check the word-overlap features of the baseline."""

import numpy as np
import pandas as pd
import pytest

from src.features import (
    LexicalFeatures,
    clean_sentence,
    overlap_features,
    phrase_features,
    tokenize,
)

SOURCE = "Bake the bread at 350 degrees for 40 minutes."


def overlap(sentence):
    words = tokenize(SOURCE)
    return overlap_features(sentence, set(words), set(zip(words, words[1:])))


def test_copied_sentence_is_fully_covered():
    features = overlap(SOURCE)
    assert features["word_overlap"] == features["bigram_overlap"] == 1
    assert features["missing_words"] == 0


def test_wrong_number_is_noticed():
    features = overlap("Bake the bread at 400 degrees for 40 minutes.")
    assert features["number_overlap"] == 0.5
    assert features["missing_words"] == pytest.approx(np.log1p(1))


def test_sentence_without_claims_counts_as_covered():
    assert overlap("And so it is.")["word_overlap"] == 1


def test_clean_sentence_removes_list_numbers_and_citations():
    assert tokenize(clean_sentence("2. Bake it. (Passage 3)")) == ["bake", "it"]
    assert clean_sentence("350 degrees is hot.") == "350 degrees is hot."


def test_transform_keeps_the_sentence_order():
    sentences = pd.DataFrame(
        {
            "source_id": ["a", "b", "a"],
            "text": ["Cats purr.", "Dogs bark.", "Planes fly."],
        },
        index=[7, 3, 5],
    )
    passages = {"a": ["Cats purr loudly."], "b": ["Dogs bark.", "Dogs run."]}
    features = LexicalFeatures().fit(sentences, passages).transform(sentences, passages)
    assert features.index.tolist() == [7, 3, 5]
    assert features["word_overlap"].tolist() == [1, 1, 0]
    assert features.loc[3, "tfidf_best_passage"] == pytest.approx(1)


def test_phrases_about_the_answer_are_flagged():
    flags = phrase_features(
        [
            "Unable to answer based on given passages.",
            "Sure!",
            "Here are the steps:",
            "The passages do not say.",
            "Bake the bread for 40 minutes.",
        ]
    )
    assert flags["announces_answer"].tolist() == [1, 1, 1, 0, 0]
    assert flags["mentions_passages"].tolist() == [1, 0, 0, 1, 0]
