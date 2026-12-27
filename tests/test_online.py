"""The online demo must use the tested versions and show the same result as app.py."""

import re

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.page import load_examples, render


def pins(path):
    return dict(re.findall(r"^([\w-]+)==([\w.]+)", path.read_text(encoding="utf-8"), re.M))


class FakeDetector:
    def analyse(self, document, answer):
        if not document or not answer:
            raise ValueError("Both the document and the answer need some text.")
        row = {"start": 0, "end": len(answer), "text": answer, "unsupported": True,
               "probability": 0.8, "evidence": "Some passage"}
        return pd.DataFrame([row]), True


def test_online_demo_uses_the_tested_versions():
    online = pins(PROJECT_ROOT / "online" / "requirements.txt")
    assert online and online.items() <= pins(PROJECT_ROOT / "requirements.txt").items()


def test_page_checks_an_example_and_reports_empty_text(monkeypatch):
    monkeypatch.setattr("src.page.load_detector", FakeDetector)
    page = AppTest.from_file(str(PROJECT_ROOT / "online" / "streamlit_app.py"), default_timeout=30)

    def click(label):
        next(button for button in page.button if button.label == label).click().run()

    page.run()
    click("Check the answer")
    assert "need some text" in page.error[0].value
    example = load_examples()[0]
    click(example["label"])
    assert page.text_area(key="answer").value == example["answer"]
    click("Check the answer")
    assert not page.exception and not page.error
    expected = render(example["answer"], *FakeDetector().analyse("text", example["answer"]))
    assert expected in page.get("html")[0].proto.body
