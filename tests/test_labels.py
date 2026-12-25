"""Check that annotated spans become the right sentence labels."""

from src.data import get_passages, label_sentences

TEXT = "Cats sleep a lot. Cats can fly. Cats purr."


def make_response(*spans):
    """Build a response whose labels cover the given pieces of TEXT."""
    labels = [
        {
            "start": TEXT.index(span),
            "end": TEXT.index(span) + len(span),
            "text": span,
            "label_type": "Evident Baseless Info",
            "implicit_true": False,
        }
        for span in spans
    ]
    return {
        "id": "1", "source_id": "s", "split": "train", "model": "m",
        "response": TEXT, "labels": labels,
    }


def get_labels(*spans):
    return [row["label"] for row in label_sentences(make_response(*spans))]


def test_only_the_overlapping_sentence_is_unsupported():
    assert get_labels() == [0, 0, 0]
    assert get_labels("can fly") == [0, 1, 0]


def test_span_over_two_sentences_labels_both():
    assert get_labels("fly. Cats purr") == [0, 1, 1]


def test_touching_only_punctuation_does_not_count():
    assert get_labels(". Cats can fly") == [0, 1, 0]


def test_offsets_point_at_the_sentence():
    for row in label_sentences(make_response()):
        assert TEXT[row["start"] : row["end"]] == row["text"]


def test_get_passages():
    qa = {"source_info": {"question": "q", "passages": "passage 1:A b.\n\npassage 2:C d.\n\n"}}
    assert get_passages(qa) == ["A b.", "C d."]
    assert get_passages({"source_info": "A summary source.\n"}) == ["A summary source."]
