import json

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.confidence import PlattCalibrator
from src.detector import MODEL_FILES, Detector, find_weights
from src.page import render


class FakeModels:
    """Stand-in for the neural models: only "tea" is unsupported."""

    def __init__(self, tmp_path):
        self.config = {"paths": {"cache": tmp_path}}

    def retrieve(self, sentences, chunks, top_k):
        positions = np.full((len(sentences), top_k), -1)
        positions[:, : len(chunks)] = np.arange(len(chunks))[:top_k]
        return positions, None

    def fine_tuned_scores(self, sentences, chunks, top_k):
        return sentences["text"].str.contains("tea").to_numpy() * 0.8 + 0.1

    def verify(self, sentences, chunks, top_k):
        probabilities = np.full((len(sentences), top_k, 3), np.nan)
        probabilities[:, : len(chunks)] = 0.1
        probabilities[:, 1, 0] = 0.9  # the second passage supports everything
        return probabilities


@pytest.fixture
def detector(tmp_path):
    detector = Detector.__new__(Detector)  # skips loading the weights
    detector.settings = {"chunk_max_words": 120, "top_k": 3,
                         "thresholds": {"sentence": 0.7, "answer": 0.5}}
    detector.calibrator = PlattCalibrator(1, 0)
    detector.models = FakeModels(tmp_path)
    return detector


def test_published_weights_are_downloaded_only_when_missing(tmp_path, monkeypatch):
    calls = []

    def fake_download(name, revision, local_dir, allow_patterns):
        calls.append((name, revision))
        local_dir.mkdir(parents=True)
        for file in allow_patterns:
            (local_dir / file).write_bytes(b"published")

    monkeypatch.setattr("src.detector.snapshot_download", fake_download)
    config = {"paths": {"models": tmp_path},
              "models": {"fine_tuned": {"name": "someone/model", "revision": "abc"}}}
    weights = find_weights(config)
    assert weights.read_bytes() == b"published"
    weights.write_bytes(b"retrained")
    assert find_weights(config).read_bytes() == b"retrained"  # kept, not replaced
    assert calls == [("someone/model", "abc")]
    (weights.parent / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="model files are missing"):
        find_weights(config)


def test_a_retrained_model_is_accepted_with_a_warning(tmp_path):
    config = {"paths": {"models": tmp_path, "cache": tmp_path},
              "models": {"nli": {"max_tokens": 512}}}
    folder = tmp_path / "m5" / "model"
    folder.mkdir(parents=True)
    for file in MODEL_FILES:
        (folder / file).write_bytes(b"retrained")
    confidence = {"methods": {"M5": {"slope": 1, "intercept": 0}}}
    with pytest.warns(UserWarning, match="results may differ"):
        Detector(config, {"M5": {"weights_sha256": "original"}}, confidence)


def test_analyse_gives_verdict_probability_and_evidence(detector):
    answer = "Cats sleep. Dogs drink tea."
    table, suspicious = detector.analyse("passage 1:Cats sleep.\n\npassage 2:Dogs run.", answer)
    assert suspicious
    assert table["unsupported"].tolist() == [False, True]
    assert table["probability"].tolist() == pytest.approx([0.1, 0.9])
    assert table["evidence"].tolist() == ["Dogs run.", "Dogs run."]
    assert [answer[s:e] for s, e in zip(table["start"], table["end"])] == table["text"].tolist()


@pytest.mark.parametrize("document, answer", [("", "Cats sleep."), ("Cats sleep.", " \n")])
def test_empty_text_is_refused(detector, document, answer):
    with pytest.raises(ValueError, match="need some text"):
        detector.analyse(document, answer)


def make_table(answer, unsupported):
    return pd.DataFrame({"start": [0], "end": [len(answer)], "text": [answer],
                         "unsupported": [unsupported], "probability": [0.4], "evidence": ["<b>x"]})


def test_render_marks_sentences_and_escapes_html():
    answer = "<script>alert(1)</script>"
    html = render(answer, make_table(answer, True), True)
    assert "<script>" not in html and "<b>x" not in html
    assert "<mark>&lt;script&gt;" in html and "1 of 1" in html and "40%" in html


def test_render_reports_a_doubtful_answer_without_marked_sentence():
    assert "doubtful" in render("Cats.", make_table("Cats.", False), True)
    assert "No unsupported" in render("Cats.", make_table("Cats.", False), False)


def test_examples_are_complete():
    examples = json.loads((PROJECT_ROOT / "examples" / "demo.json").read_text(encoding="utf-8"))
    assert all(e["label"] and e["document"] and e["answer"] for e in examples)
