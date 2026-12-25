"""Load the raw RAGTruth files."""

import json


def load_jsonl(path):
    """Read a JSON Lines file: one JSON object per line."""
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def span_matches_text(response_text, label):
    """Check that a label's start/end offsets really point at its text."""
    return response_text[label["start"] : label["end"]] == label["text"]
