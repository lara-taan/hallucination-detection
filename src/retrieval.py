"""Find the source chunks closest in meaning to each sentence (used by M2, M3)."""

import hashlib

import numpy as np

from src.features import clean_sentence


def cached_embeddings(texts, settings, cache_dir, make_embedder):
    """Return the embeddings of `texts`, computing them only the first time.

    The file name is a fingerprint of the model version and the exact texts, so
    a change in either can never silently reuse old results. `make_embedder` is
    called only when needed, which avoids loading the model for nothing.
    """
    fingerprint = hashlib.sha256(settings["revision"].encode())
    for text in texts:
        fingerprint.update(text.encode() + b"\0")
    path = cache_dir / f"embeddings_{fingerprint.hexdigest()[:16]}.npy"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, make_embedder().encode(texts))
    return np.load(path)


def retrieve(sentences, sentence_vectors, chunks, chunk_vectors, top_k):
    """Find the `top_k` chunks of its own source most similar to each sentence.

    Returns two arrays with one row per sentence, best chunk first: positions in
    `chunks`, and cosine similarities. A source with fewer chunks than `top_k`
    leaves position -1 and similarity NaN.
    """
    positions = np.full((len(sentences), top_k), -1)
    similarities = np.full((len(sentences), top_k), np.nan, dtype=np.float32)
    chunk_rows = chunks.reset_index(drop=True).groupby("source_id").indices
    for source_id, rows in sentences.reset_index(drop=True).groupby("source_id").indices.items():
        own = chunk_rows[source_id]
        # All vectors have length 1, so a dot product is the cosine similarity.
        cosine = sentence_vectors[rows] @ chunk_vectors[own].T
        order = np.argsort(-cosine, axis=1, kind="stable")[:, :top_k]
        positions[rows, : order.shape[1]] = own[order]
        similarities[rows, : order.shape[1]] = np.take_along_axis(cosine, order, axis=1)
    return positions, similarities


def embed_and_retrieve(sentences, chunks, settings, cache_dir, make_embedder, top_k):
    """Embed sentences and chunks (or load them), then run `retrieve`."""
    sentence_vectors = cached_embeddings(
        [clean_sentence(text) for text in sentences["text"]], settings, cache_dir, make_embedder
    )
    chunk_vectors = cached_embeddings(chunks["text"], settings, cache_dir, make_embedder)
    return retrieve(sentences, sentence_vectors, chunks, chunk_vectors, top_k)
