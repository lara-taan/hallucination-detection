"""Check that no source text is shared between train, validation and test."""

from collections import defaultdict

import pytest

from src.config import load_config
from src.data import get_passages, load_jsonl
from src.splits import assign_splits, group_sources, near_duplicate_pairs, sample_sources


def test_near_duplicates_are_found():
    text = "preheat the oven to 350 degrees and bake the bread for one hour"
    passages = [("a", text), ("b", text + " today"), ("c", "a completely different text about cats")]
    pairs = near_duplicate_pairs(passages, threshold=0.3)
    assert [(a, b) for a, b, _ in pairs] == [("a", "b")]


def test_groups_follow_chains_of_duplicates():
    groups = group_sources(["a", "b", "c", "d"], [("a", "b", 1.0), ("b", "c", 1.0)])
    assert sorted(map(sorted, groups)) == [["a", "b", "c"], ["d"]]


def test_assign_splits_keeps_test_and_groups_intact():
    official = {"t1": "test", "x": "train", **{f"s{i}": "train" for i in range(10)}}
    groups = [["t1", "x"], ["s0", "s1"]] + [[f"s{i}"] for i in range(2, 10)]
    splits, removed = assign_splits(groups, official, n_validation=3, seed=0)
    assert removed == ["x"] and "x" not in splits
    assert splits["t1"] == "test"
    assert splits["s0"] == splits["s1"]
    assert list(splits.values()).count("validation") == 3


# The tests below check the real processed files, when they exist.
PATHS = load_config()["paths"]
RESPONSES = PATHS["processed_data"] / "qa_responses.jsonl"
needs_data = pytest.mark.skipif(
    not RESPONSES.exists(), reason="run scripts.preprocess first"
)


@needs_data
def test_real_splits_share_no_source_or_near_duplicate():
    split_of = defaultdict(set)
    for row in load_jsonl(RESPONSES):
        split_of[row["source_id"]].add(row["split"])
    assert all(len(splits) == 1 for splits in split_of.values())

    passages = [
        (source["source_id"], passage)
        for source in load_jsonl(PATHS["raw_data"] / "source_info.jsonl")
        if source["source_id"] in split_of
        for passage in get_passages(source)
    ]
    threshold = load_config()["preprocessing"]["near_duplicate_threshold"]
    for a, b, _ in near_duplicate_pairs(passages, threshold):
        assert split_of[a] == split_of[b]


@needs_data
def test_real_test_split_is_the_official_one():
    raw = load_jsonl(PATHS["raw_data"] / "response.jsonl")
    official = {r["id"]: (r["split"], r["quality"]) for r in raw}
    qa_ids = {
        s["source_id"]
        for s in load_jsonl(PATHS["raw_data"] / "source_info.jsonl")
        if s["task_type"] == "QA"
    }
    expected = {
        r["id"]
        for r in raw
        if r["source_id"] in qa_ids and official[r["id"]] == ("test", "good")
    }
    found = {r["id"] for r in load_jsonl(RESPONSES) if r["split"] == "test"}
    assert found == expected


@needs_data
def test_real_sentence_labels_agree_with_response_labels():
    unsupported = {
        row["response_id"]
        for row in load_jsonl(PATHS["processed_data"] / "qa_sentences.jsonl")
        if row["label"] == 1
    }
    assert unsupported == {r["id"] for r in load_jsonl(RESPONSES) if r["labels"]}


def test_sample_sources_does_not_depend_on_the_order():
    ids = [str(i) for i in range(50)]
    sample = sample_sources(ids, 10, seed=1)
    assert len(sample) == 10
    assert sample == sample_sources(ids[::-1] * 2, 10, seed=1)
