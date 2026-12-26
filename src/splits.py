"""Build train/validation/test splits that share no source text."""

import random

import numpy as np
from scipy.sparse import coo_matrix, triu
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer


def near_duplicate_pairs(passages, threshold, shingle_words=5):
    """Find near-duplicate passages that belong to different sources.

    `passages` is a list of (source_id, text). Two passages are compared by the
    word sequences they share: Jaccard similarity = shared 5-word sequences
    divided by all distinct 5-word sequences (0 = nothing shared, 1 = identical).
    Returns a list of (source_id, source_id, similarity).
    """
    vectorizer = CountVectorizer(
        ngram_range=(shingle_words, shingle_words), binary=True, dtype=np.int32
    )
    shingles = vectorizer.fit_transform(text for _, text in passages)
    sizes = np.asarray(shingles.sum(axis=1)).ravel()
    # Entry (i, j) of this product counts the shingles passages i and j share.
    shared = triu(shingles @ shingles.T, k=1).tocoo()
    pairs = []
    for i, j, count in zip(shared.row, shared.col, shared.data):
        similarity = count / (sizes[i] + sizes[j] - count)
        if similarity >= threshold and passages[i][0] != passages[j][0]:
            pairs.append((passages[i][0], passages[j][0], float(similarity)))
    return pairs


def group_sources(source_ids, pairs):
    """Group sources linked, directly or through others, by near-duplicates."""
    position = {source_id: i for i, source_id in enumerate(source_ids)}
    rows = [position[a] for a, _, _ in pairs]
    cols = [position[b] for _, b, _ in pairs]
    size = len(source_ids)
    links = coo_matrix((np.ones(len(pairs)), (rows, cols)), shape=(size, size))
    _, group_numbers = connected_components(links, directed=False)
    groups = {}
    for source_id, number in zip(source_ids, group_numbers):
        groups.setdefault(number, []).append(source_id)
    return list(groups.values())


def assign_splits(groups, official_split, n_validation, seed):
    """Return ({source_id: split}, removed_source_ids).

    - The official test sources stay exactly as they are.
    - A training source whose text also appears in test is removed.
    - Validation is drawn from the remaining training sources, whole groups at a
      time, so near-duplicates can never sit on both sides.
    """
    splits, removed, train_groups = {}, [], []
    for group in groups:
        test_ids = [s for s in group if official_split[s] == "test"]
        train_ids = [s for s in group if official_split[s] == "train"]
        splits.update({source_id: "test" for source_id in test_ids})
        if test_ids:
            removed.extend(train_ids)
        else:
            train_groups.append(train_ids)

    random.Random(seed).shuffle(train_groups)
    validation_count = 0
    for group in train_groups:
        to_validation = validation_count + len(group) <= n_validation
        validation_count += len(group) if to_validation else 0
        splits.update({s: "validation" if to_validation else "train" for s in group})
    return splits, removed


def sample_sources(source_ids, n_sources, seed):
    """Draw whole questions at random, whatever order the ids come in."""
    return set(random.Random(seed).sample(sorted(set(source_ids)), n_sources))
