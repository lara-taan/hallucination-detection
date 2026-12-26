"""Check each sentence against its retrieved evidence with the NLI model (M3)."""

import hashlib

import numpy as np
import pandas as pd

from src.features import clean_sentence

LABELS = ["entailment", "neutral", "contradiction"]


def cached_nli(premises, hypotheses, settings, cache_dir, make_model, block_size=1000):
    """Return NLI probabilities for each pair, saving progress block by block.

    NLI is slow on a CPU. Each finished block is written to disk, so a stopped
    run continues where it left off. As in `cached_embeddings`, the folder name
    is a fingerprint of the model version and the exact texts.
    """
    fingerprint = hashlib.sha256(f"{settings['revision']} {block_size}".encode())
    for premise, hypothesis in zip(premises, hypotheses, strict=True):
        fingerprint.update(f"{premise}\0{hypothesis}\0".encode())
    folder = cache_dir / f"nli_{fingerprint.hexdigest()[:16]}"
    folder.mkdir(parents=True, exist_ok=True)

    blocks = []
    n_blocks = -(-len(premises) // block_size)  # division rounded up
    for number in range(n_blocks):
        path = folder / f"{number:04d}.npy"
        if not path.exists():
            rows = slice(number * block_size, (number + 1) * block_size)
            result = make_model().predict(premises[rows], hypotheses[rows])
            # Write under another name first: a crash cannot leave half a file.
            partial = path.with_suffix(".partial")
            with open(partial, "wb") as file:
                np.save(file, result[LABELS].to_numpy())
            partial.replace(path)
            print(f"NLI block {number + 1}/{n_blocks} done", flush=True)
        blocks.append(np.load(path))
    return np.concatenate(blocks)


def score_pairs(premises, sentences, settings, cache_dir, make_model):
    """Return the probabilities (in the order of LABELS) of (premise, sentence) pairs."""
    pairs = [(p, clean_sentence(s)) for p, s in zip(premises, sentences, strict=True)]
    # Several answers to one question may share a sentence: score it only once.
    # Similar lengths go together, so that a block wastes little time on padding.
    unique = sorted(set(pairs), key=lambda pair: (len(pair[0]) + len(pair[1]), pair))
    results = cached_nli(
        [premise for premise, _ in unique], [hypothesis for _, hypothesis in unique],
        settings, cache_dir, make_model,
    )
    index = {pair: i for i, pair in enumerate(unique)}
    return results[[index[pair] for pair in pairs]]


def verify(sentences, chunks, positions, settings, cache_dir, make_model):
    """Score every sentence (hypothesis) against its retrieved chunks (premises).

    `positions` comes from `retrieve`. Returns an array of shape (sentences,
    top_k, 3) with the probabilities in the order of LABELS, and NaN where a
    source had fewer chunks than top_k.
    """
    texts = sentences["text"].tolist()
    chunk_texts = chunks["text"].tolist()
    rows, places = np.nonzero(positions >= 0)
    probabilities = np.full((*positions.shape, len(LABELS)), np.nan, dtype=np.float32)
    premises = [chunk_texts[i] for i in positions[rows, places]]
    probabilities[rows, places] = score_pairs(
        premises, [texts[r] for r in rows], settings, cache_dir, make_model
    )
    return probabilities


def combine_evidence(chunk_texts, positions):
    """Join the retrieved chunks of each sentence into one text, for M5.

    Chunks go back to their order in the source, so the text reads naturally.
    """
    return [" ".join(chunk_texts[i] for i in sorted(row[row >= 0])) for row in positions]


def nli_features(probabilities, top_k):
    """Return the best entailment and contradiction as features for M4.

    Most probabilities are very close to 0 or 1. The logit, log(p / (1 - p)),
    spreads them out, so a linear model can still tell 0.99 from 0.999.
    """
    best = np.nanmax(probabilities[:, :top_k], axis=1).astype(float).clip(1e-6, 1 - 1e-6)
    logits = np.log(best / (1 - best))
    return pd.DataFrame(
        {name: logits[:, LABELS.index(name)] for name in ("entailment", "contradiction")}
    )


def nli_scores(probabilities, top_k):
    """Turn NLI probabilities into two possible "unsupported" scores.

    - not_supported: 1 minus the best entailment. One chunk that proves the
      sentence is enough to support it.
    - contradicted: the highest contradiction found in any chunk.
    """
    best = np.nanmax(probabilities[:, :top_k], axis=1)
    return {
        "not_supported": 1 - best[:, LABELS.index("entailment")],
        "contradicted": best[:, LABELS.index("contradiction")],
    }
