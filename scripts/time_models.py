"""Time both pretrained models on a small batch, to plan the full experiments.

Uses training questions only. Each sentence is paired with its most similar
chunks, exactly as M3 will do, so that text lengths are realistic.

Run from the project root:  python -m scripts.time_models
"""

import json
import os
import platform
import time

import numpy as np
import torch

from src.config import load_config
from src.data import load_jsonl
from src.features import clean_sentence
from src.neural import Embedder, NLIModel

N_SOURCES = 40
N_PAIRS = 320  # NLI pairs timed for each chunk size
BATCH_SIZE = 16


def main():
    config = load_config()
    processed = config["paths"]["processed_data"]
    rng = np.random.default_rng(config["seed"])
    all_sentences = load_jsonl(processed / "qa_sentences.jsonl")
    train = [row for row in all_sentences if row["split"] == "train"]
    source_ids = sorted({row["source_id"] for row in train})
    sampled = set(rng.choice(source_ids, N_SOURCES, replace=False))
    sentences = [row for row in train if row["source_id"] in sampled]
    texts = [clean_sentence(row["text"]) for row in sentences]

    embedder, nli = Embedder(config["models"]["embedding"]), NLIModel(config["models"]["nli"])
    # The first call is slower than the rest, so it is not timed.
    embedder.encode(texts[:BATCH_SIZE])
    nli.predict(texts[:BATCH_SIZE], texts[:BATCH_SIZE])

    start = time.perf_counter()
    sentence_vectors = embedder.encode(texts)
    embedding_rate = len(texts) / (time.perf_counter() - start)

    report = {
        "computer": {
            "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
        "embedding_sentences_per_second": round(embedding_rate, 1),
        "nli": {},
    }
    for size in config["preprocessing"]["chunk_max_words"]:
        chunks = [
            row for row in load_jsonl(processed / f"qa_chunks_{size}.jsonl")
            if row["source_id"] in sampled
        ]
        chunk_vectors = embedder.encode([row["text"] for row in chunks])
        chunk_sources = np.array([row["source_id"] for row in chunks])

        # Pair each sentence with the 3 most similar chunks of its own source.
        pairs = []
        for vector, sentence, text in zip(sentence_vectors, sentences, texts):
            own = np.flatnonzero(chunk_sources == sentence["source_id"])
            best = own[np.argsort(-(chunk_vectors[own] @ vector))[:3]]
            pairs.extend((chunks[i]["text"], text) for i in best)
        chosen = [pairs[i] for i in rng.choice(len(pairs), N_PAIRS, replace=False)]

        start = time.perf_counter()
        nli.predict(*map(list, zip(*chosen)), batch_size=BATCH_SIZE)
        rate = N_PAIRS / (time.perf_counter() - start)

        # Estimate the full cost: every sentence of a split with its top-k chunks.
        report["nli"][f"chunks_{size}_words"] = {
            "pairs_per_second": round(rate, 1),
            "estimated_hours": {
                split: {
                    f"top_{k}": round(
                        k * sum(row["split"] == split for row in all_sentences) / rate / 3600, 2
                    )
                    for k in (1, 3, 5)
                }
                for split in ("train", "validation", "test")
            },
        }

    text = json.dumps(report, indent=2)
    (config["paths"]["results"] / "timing.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
