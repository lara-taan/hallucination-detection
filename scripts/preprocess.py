"""Clean RAGTruth, split it, label sentences and chunk the source documents.

Writes the processed files to data/processed and a summary of every step to
results/preprocessing.json.

Run from the project root:  python -m scripts.preprocess
"""

import json
from collections import Counter

from src.config import load_config
from src.data import (
    chunk_source,
    get_passages,
    label_sentences,
    load_jsonl,
    save_jsonl,
)
from src.splits import assign_splits, group_sources, near_duplicate_pairs


def describe(responses, sentences):
    """Count sources, responses and sentences, and their hallucination rates."""
    positive_responses = sum(bool(row["labels"]) for row in responses)
    positive_sentences = sum(row["label"] for row in sentences)
    return {
        "sources": len({row["source_id"] for row in responses}),
        "responses": len(responses),
        "hallucinated_responses": positive_responses,
        "hallucinated_response_rate": round(positive_responses / len(responses), 4),
        "sentences": len(sentences),
        "unsupported_sentences": positive_sentences,
        "unsupported_sentence_rate": round(positive_sentences / len(sentences), 4),
        # Positives that exist only because implicit_true spans are kept.
        "responses_only_implicit_true": sum(
            bool(row["labels"]) and all(s["implicit_true"] for s in row["labels"])
            for row in responses
        ),
        "sentences_only_implicit_true": sum(
            row["only_implicit_true"] for row in sentences
        ),
    }


def process(name, sources, responses, chunk_sizes, out_dir):
    """Label sentences, chunk sources and save everything for one dataset."""
    sentences = [row for response in responses for row in label_sentences(response)]
    save_jsonl(responses, out_dir / f"{name}_responses.jsonl")
    save_jsonl(sentences, out_dir / f"{name}_sentences.jsonl")
    chunk_counts = {}
    for size in chunk_sizes:
        chunks = [chunk for source in sources for chunk in chunk_source(source, size)]
        save_jsonl(chunks, out_dir / f"{name}_chunks_{size}.jsonl")
        chunk_counts[str(size)] = len(chunks)

    splits = sorted({row["split"] for row in responses})
    return {
        "splits": {
            split: describe(
                [row for row in responses if row["split"] == split],
                [row for row in sentences if row["split"] == split],
            )
            for split in splits
        },
        "chunks_by_max_words": chunk_counts,
    }


def main():
    config = load_config()
    settings = config["preprocessing"]
    raw_dir, out_dir = config["paths"]["raw_data"], config["paths"]["processed_data"]
    out_dir.mkdir(parents=True, exist_ok=True)

    all_sources = {s["source_id"]: s for s in load_jsonl(raw_dir / "source_info.jsonl")}
    all_responses = load_jsonl(raw_dir / "response.jsonl")
    official = {row["source_id"]: row["split"] for row in all_responses}

    # Main dataset: QA. Generalisation test: the Summary test split only.
    qa_ids = [i for i, s in all_sources.items() if s["task_type"] == "QA"]
    summary_ids = [
        i
        for i, s in all_sources.items()
        if s["task_type"] == "Summary" and official[i] == "test"
    ]

    # 1. Find near-duplicate passages, before drawing the validation set.
    passages = [(i, p) for i in qa_ids for p in get_passages(all_sources[i])]
    pairs = near_duplicate_pairs(passages, settings["near_duplicate_threshold"])
    groups = group_sources(qa_ids, pairs)
    splits, removed = assign_splits(
        groups, official, settings["validation_sources"], config["seed"]
    )

    # 2. Drop refusals and truncated answers, in every split.
    qa_kept_ids = set(splits)
    qa_responses = [r for r in all_responses if r["source_id"] in qa_kept_ids]
    summary_responses = [r for r in all_responses if r["source_id"] in set(summary_ids)]
    report = {
        "quality_removed": {
            name: {
                split: dict(
                    Counter(
                        r["quality"]
                        for r in rows
                        if r["split"] == split and r["quality"] != "good"
                    )
                )
                for split in sorted({r["split"] for r in rows})
            }
            for name, rows in (
                ("qa_official_splits", [r for r in all_responses if r["source_id"] in set(qa_ids)]),
                ("summary", summary_responses),
            )
        }
    }
    qa_responses = [
        {**r, "split": splits[r["source_id"]]}
        for r in qa_responses
        if r["quality"] == "good"
    ]
    summary_responses = [r for r in summary_responses if r["quality"] == "good"]

    # 3. Record what the duplicate check found, and prove that it worked.
    cross_split = [(a, b) for a, b, _ in pairs if official[a] != official[b]]
    left_over = [
        (a, b)
        for a, b, _ in pairs
        if a in splits and b in splits and splits[a] != splits[b]
    ]
    if left_over:
        raise ValueError(f"Near-duplicates across splits: {left_over}")
    report["near_duplicates"] = {
        "threshold": settings["near_duplicate_threshold"],
        "passage_pairs": len(pairs),
        "passage_pairs_across_official_train_and_test": len(cross_split),
        "train_sources_removed": sorted(removed),
        "pairs_across_final_splits": len(left_over),
    }

    # 4. Label the sentences, chunk the sources and save.
    sizes = settings["chunk_max_words"]
    qa_sources = [all_sources[i] for i in qa_ids if i in qa_kept_ids]
    summary_sources = [all_sources[i] for i in summary_ids]
    report["passages_per_qa_source"] = dict(
        Counter(len(get_passages(source)) for source in qa_sources)
    )
    report["qa"] = process("qa", qa_sources, qa_responses, sizes, out_dir)
    report["summary"] = process(
        "summary_test", summary_sources, summary_responses, sizes, out_dir
    )

    config["paths"]["results"].mkdir(exist_ok=True)
    text = json.dumps(report, indent=2)
    (config["paths"]["results"] / "preprocessing.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
