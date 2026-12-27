"""What both demo pages show: the texts, the style and the layout of a result."""

import json
from html import escape

from src.config import PROJECT_ROOT, load_config
from src.detector import Detector

INTRO = """# Hallucination detector
Paste a source document and an answer written by an AI. The detector marks the sentences
that the document **does not support**. A marked sentence can still be true: it means that
the document does not say it."""

LIMITS = """Treat the result as a pointer, not as proof. On the test set, about half of the
marked sentences were really unsupported, and about 4 in 10 unsupported sentences were
missed, above all those that contradict the document. The model was trained on English
answers to questions and is less reliable on other tasks."""

CSS = """
.answer {white-space: pre-wrap; line-height: 1.8}
.answer mark {background: #fde2dd; color: #5c1a10; border-bottom: 2px solid #c8402a;
              border-radius: 3px; padding: 1px 3px}
.answer mark sup {color: inherit; font-weight: 600}
.sentences {width: 100%; border-collapse: collapse; margin-top: 12px}
.sentences, .sentences tr {border: 0 !important}
.sentences th, .sentences td {text-align: left; vertical-align: top; padding: 8px;
    border: 0 !important; border-bottom: 1px solid var(--border-color-primary, #80808059) !important}
.sentences td:nth-child(3) {white-space: nowrap}
"""


def render(answer, table, suspicious):
    """Return the highlighted answer and the evidence table as HTML.

    All text is escaped, so pasted HTML is shown as text and never run.
    """
    flagged = int(table["unsupported"].sum())
    if flagged:
        summary = f"{flagged} of {len(table)} sentences not supported by the document"
    elif suspicious:
        summary = "No sentence is marked, but the answer is doubtful: check the highest risk"
    else:
        summary = "No unsupported sentence found"

    text, rows, position = "", "", 0
    for number, row in enumerate(table.itertuples(), start=1):
        sentence = escape(row.text)
        text += escape(answer[position : row.start])
        text += f"<mark>{sentence}<sup> {number}</sup></mark>" if row.unsupported else sentence
        position = row.end
        verdict = "⚠ Not supported" if row.unsupported else "Supported"
        rows += (
            f"<tr><td>{number}</td><td>{sentence}</td><td>{verdict}</td>"
            f"<td>{row.probability:.0%}</td><td>{escape(row.evidence)}</td></tr>"
        )
    text += escape(answer[position:])
    return (
        f"<h3>{summary}</h3><div class='answer'>{text}</div>"
        "<table class='sentences'><tr><th>#</th><th>Sentence</th><th>Verdict</th>"
        f"<th>Risk</th><th>Passage to check</th></tr>{rows}</table>"
    )


def load_examples():
    """Return the example texts offered on the page."""
    return json.loads((PROJECT_ROOT / "examples" / "demo.json").read_text(encoding="utf-8"))


def load_detector():
    """Return the final detector, with its models already in memory."""
    config = load_config()
    results = config["paths"]["results"]
    frozen, confidence = (
        json.loads((results / name).read_text(encoding="utf-8"))
        for name in ("frozen_choices.json", "confidence.json")
    )
    detector = Detector(config, frozen, confidence)
    detector.analyse("Cats sleep.", "Cats sleep.")  # loads them now, not at the first click
    return detector
