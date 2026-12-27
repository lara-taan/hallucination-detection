"""Demo: paste a document and an answer, and see which sentences are not supported.

Runs on this computer only. From the project root:  python app.py
"""

import os

# Set before the imports: no usage statistics are sent.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr  # noqa: E402

from src.page import CSS, INTRO, LIMITS, load_detector, load_examples, render  # noqa: E402


def build_app(detector):
    """Lay out the page around a detector."""

    def check(document, answer):
        try:
            return render(answer, *detector.analyse(document, answer))
        except ValueError as error:
            raise gr.Error(str(error)) from error

    examples = load_examples()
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
    print("Loading the models...")
    app = build_app(load_detector())
    # 127.0.0.1 keeps the page on this computer; share=False makes no public link.
    # System fonts avoid a request to Google Fonts, and no history of the pasted
    # texts is kept in the browser.
    app.launch(
        server_name="127.0.0.1", share=False, run_history=False, footer_links=[], css=CSS,
        theme=gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
    )


if __name__ == "__main__":
    main()
