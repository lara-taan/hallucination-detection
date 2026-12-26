"""Demo: paste a document and an answer, and see which sentences are not supported.

Runs on this computer only. From the project root:  python app.py
"""

import json
import os
from html import escape

# Set before the imports: no usage statistics are sent.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr  # noqa: E402

from src.config import PROJECT_ROOT, load_config  # noqa: E402
from src.detector import Detector  # noqa: E402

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
    border: 0 !important; border-bottom: 1px solid var(--border-color-primary) !important}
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


def build_app(detector):
    """Lay out the page around a detector."""

    def check(document, answer):
        try:
            return render(answer, *detector.analyse(document, answer))
        except ValueError as error:
            raise gr.Error(str(error)) from error

    examples = json.loads((PROJECT_ROOT / "examples" / "demo.json").read_text(encoding="utf-8"))
    with gr.Blocks(title="Hallucination detector", analytics_enabled=False) as app:
        gr.Markdown(INTRO)
        with gr.Row():
            document = gr.Textbox(label="Source document", lines=12, max_lines=12)
            answer = gr.Textbox(label="Answer to check", lines=12, max_lines=12)
        gr.Examples(
            [[e["document"], e["answer"]] for e in examples], [document, answer],
            example_labels=[e["label"] for e in examples], cache_examples=False,
            label="Real examples from the RAGTruth test set",
        )
        button = gr.Button("Check the answer", variant="primary")
        result = gr.HTML(min_height=90)
        gr.Markdown(LIMITS)
        button.click(check, [document, answer], result)
    return app


def main():
    config = load_config()
    results = config["paths"]["results"]
    frozen, confidence = (
        json.loads((results / name).read_text(encoding="utf-8"))
        for name in ("frozen_choices.json", "confidence.json")
    )
    print("Loading the models...")
    detector = Detector(config, frozen, confidence)
    detector.analyse("Cats sleep.", "Cats sleep.")  # loads them now, not at the first click
    app = build_app(detector)
    # 127.0.0.1 keeps the page on this computer; share=False makes no public link.
    # System fonts avoid a request to Google Fonts, and no history of the pasted
    # texts is kept in the browser.
    app.launch(
        server_name="127.0.0.1", share=False, run_history=False, footer_links=[], css=CSS,
        theme=gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
    )


if __name__ == "__main__":
    main()
