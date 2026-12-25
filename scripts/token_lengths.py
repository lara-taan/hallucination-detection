"""Measure text lengths in model tokens, to justify the chunk sizes.

A model silently cuts off text beyond its input limit, so chunks must fit. This
uses the exact tokenizers of the embedding (M2) and NLI (M3) models, on the QA
train and validation splits only. The test split plays no part in the choice.

Run from the project root:  python -m scripts.token_lengths
"""

import json

import numpy as np
from tokenizers import Tokenizer

from src.config import load_config
from src.data import get_passages, load_jsonl


def count_tokens(tokenizer, texts):
    """Return the token count of each text (or pair), without any truncation."""
    encodings = tokenizer.encode_batch(texts, truncation=None, padding=None)
    return np.array([len(encoding.ids) for encoding in encodings])


def summarise(lengths, limit):
    """Describe a length distribution and count the texts over the limit."""
    return {
        "count": len(lengths),
        "median": float(np.median(lengths)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "over_limit": int((lengths > limit).sum()),
    }


def main():
    config = load_config()
    processed = config["paths"]["processed_data"]
    sentences = [
        row
        for row in load_jsonl(processed / "qa_sentences.jsonl")
        if row["split"] != "test"
    ]
    source_ids = {row["source_id"] for row in sentences}
    passages = [
        passage
        for source in load_jsonl(config["paths"]["raw_data"] / "source_info.jsonl")
        if source["source_id"] in source_ids
        for passage in get_passages(source)
    ]
    texts = {"sentences": [row["text"] for row in sentences], "passages": passages}
    for size in config["preprocessing"]["chunk_max_words"]:
        texts[f"chunks_{size}_words"] = [
            chunk["text"]
            for chunk in load_jsonl(processed / f"qa_chunks_{size}.jsonl")
            if chunk["source_id"] in source_ids
        ]

    report = {}
    for role, model in config["models"].items():
        limit = model["max_tokens"]
        tokenizer = Tokenizer.from_pretrained(
            model["name"], revision=model["revision"]
        ).compile()
        lengths = {name: count_tokens(tokenizer, rows) for name, rows in texts.items()}
        report[role] = {"model": model["name"], "max_tokens": limit}
        report[role].update(
            {name: summarise(values, limit) for name, values in lengths.items()}
        )
        if role == "nli":
            # The NLI model reads a chunk and a sentence together, so the longest
            # chunk plus the longest sentence is the worst possible input.
            for name in texts:
                if name.startswith("chunks"):
                    report[role][f"worst_pair_{name}"] = int(
                        lengths[name].max() + lengths["sentences"].max()
                    )

    text = json.dumps(report, indent=2)
    (config["paths"]["results"] / "token_lengths.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
