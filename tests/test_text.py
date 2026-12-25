"""Check sentence splitting and chunking."""

import pytest

from src.text import chunk_text, split_sentences


def sentences(text):
    return [text[start:end] for start, end in split_sentences(text)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("It is hot. Drink water!", ["It is hot.", "Drink water!"]),
        # Numbered steps keep their number, and each line is separate.
        ("Steps:\n1. Mix it.\n2. Bake it.", ["Steps:", "1. Mix it.", "2. Bake it."]),
        ("According to Dr. Atkins, it works.", ["According to Dr. Atkins, it works."]),
        ("Franklin D. Roosevelt signed it.", ["Franklin D. Roosevelt signed it."]),
        ("Heat to 350 degrees F. Bake it.", ["Heat to 350 degrees F.", "Bake it."]),
        ("See No. 5 there.", ["See No. 5 there."]),
        ("No. According to it, yes.", ["No.", "According to it, yes."]),
        ("It costs 3.5 dollars.", ["It costs 3.5 dollars."]),
        # A citation stays with the sentence it supports.
        ("It is red. (Passage 2) It is big.", ["It is red. (Passage 2)", "It is big."]),
        ("1. It is red. (Passage 2)\n2. Big.", ["1. It is red. (Passage 2)", "2. Big."]),
        ("One.\n---\nTwo.", ["One.", "Two."]),
        ("", []),
    ],
)
def test_split_sentences(text, expected):
    assert sentences(text) == expected


def test_chunks_respect_limit_and_overlap():
    text = "One two three. Four five six. Seven eight nine. Ten."
    chunks = [text[start:end] for start, end in chunk_text(text, max_words=6)]
    assert chunks == [
        "One two three. Four five six.",
        "Four five six. Seven eight nine.",
        "Seven eight nine. Ten.",
    ]


def test_long_sentence_is_cut_without_losing_words():
    text = " ".join(f"word{i}" for i in range(25))
    chunks = [text[start:end] for start, end in chunk_text(text, max_words=10)]
    assert all(len(chunk.split()) <= 10 for chunk in chunks)
    assert set(" ".join(chunks).split()) == set(text.split())
