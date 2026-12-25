"""Load RAGTruth, clean it and turn it into labelled sentences and chunks."""

import json
import re

from src.text import chunk_text, split_sentences

# Each QA source holds its passages in one string: "passage 1:...\n\npassage 2:..."
PASSAGE_HEADER = re.compile(r"(?:^|\n)passage \d+:")


def load_jsonl(path):
    """Read a JSON Lines file: one JSON object per line."""
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def save_jsonl(rows, path):
    """Write one JSON object per line."""
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def span_matches_text(response_text, label):
    """Check that a label's start/end offsets really point at its text."""
    return response_text[label["start"] : label["end"]] == label["text"]


def get_passages(source):
    """Return the passages of a source: several for QA, one for Summary."""
    info = source["source_info"]
    if isinstance(info, str):
        return [info.strip()]
    pieces = PASSAGE_HEADER.split(info["passages"])
    return [piece.strip() for piece in pieces if piece.strip()]


def label_sentences(response):
    """Split a response into sentences and label each one.

    A sentence is unsupported (1) if it shares at least one letter or digit with
    an annotated span, otherwise supported (0). Requiring a letter or digit stops
    a span that starts on the previous full stop from marking that sentence too.
    """
    text = response["response"]
    rows = []
    for index, (start, end) in enumerate(split_sentences(text)):
        spans = [
            span
            for span in response["labels"]
            if any(
                char.isalnum()
                for char in text[max(start, span["start"]) : min(end, span["end"])]
            )
        ]
        rows.append(
            {
                "sentence_id": f"{response['id']}_{index}",
                "response_id": response["id"],
                "source_id": response["source_id"],
                "split": response["split"],
                "model": response["model"],
                "start": start,
                "end": end,
                "text": text[start:end],
                "label": int(bool(spans)),
                # Kept for error analysis only: never use these as model inputs.
                "label_types": sorted({span["label_type"] for span in spans}),
                "only_implicit_true": bool(spans)
                and all(span["implicit_true"] for span in spans),
            }
        )
    return rows


def chunk_source(source, max_words):
    """Cut each passage of a source into chunks, never mixing two passages."""
    return [
        {
            "source_id": source["source_id"],
            "passage": passage_index,
            "start": start,
            "end": end,
            "text": passage[start:end],
        }
        for passage_index, passage in enumerate(get_passages(source))
        for start, end in chunk_text(passage, max_words)
    ]
