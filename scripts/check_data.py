"""Compare the downloaded RAGTruth files with their published description.

The expected values come from the project brief and from the dataset's README.
Everything else is counted from the files and saved to results/data_check.json.

Run from the project root:  python -m scripts.check_data
"""

import json
from collections import Counter, defaultdict

from src.config import load_config
from src.data import load_jsonl, span_matches_text

RESPONSE_FIELDS = {
    "id", "source_id", "model", "temperature", "labels", "split", "quality", "response",
}
SOURCE_FIELDS = {"source_id", "task_type", "source", "source_info", "prompt"}
LABEL_FIELDS = {"start", "end", "text", "label_type", "due_to_null", "implicit_true"}

# Published per-task counts: sources, responses, hallucinated responses, spans.
EXPECTED_BY_TASK = {
    "QA": (989, 5934, 1724, 2927),
    "Summary": (943, 5658, 1686, 2072),
    "Data2txt": (1033, 6198, 4254, 9290),
}


def field_presence(rows):
    """Count how many rows contain each field."""
    return dict(Counter(field for row in rows for field in row))


def summarise_task(sources, responses):
    """Count sources, responses, splits, quality flags and labels for one task."""
    labels = [label for row in responses for label in row["labels"]]
    return {
        "sources": len(sources),
        "responses": len(responses),
        "hallucinated_responses": sum(bool(row["labels"]) for row in responses),
        "spans": len(labels),
        "responses_by_split": dict(Counter(row["split"] for row in responses)),
        "sources_by_split": {
            split: len({r["source_id"] for r in responses if r["split"] == split})
            for split in sorted({r["split"] for r in responses})
        },
        "quality": dict(Counter(str(row["quality"]) for row in responses)),
        "models": dict(Counter(row["model"] for row in responses)),
        "label_types": dict(Counter(label["label_type"] for label in labels)),
        "implicit_true": dict(Counter(str(l.get("implicit_true")) for l in labels)),
        "due_to_null": dict(Counter(str(l.get("due_to_null")) for l in labels)),
        "source_info_types": dict(
            Counter(type(row["source_info"]).__name__ for row in sources)
        ),
        "source_origins": dict(Counter(row["source"] for row in sources)),
    }


def main():
    paths = load_config()["paths"]
    responses = load_jsonl(paths["raw_data"] / "response.jsonl")
    sources = load_jsonl(paths["raw_data"] / "source_info.jsonl")
    labels = [label for row in responses for label in row["labels"]]

    task_of = {row["source_id"]: row["task_type"] for row in sources}
    splits_of, responses_per_source = defaultdict(set), Counter()
    for row in responses:
        splits_of[row["source_id"]].add(row["split"])
        responses_per_source[row["source_id"]] += 1

    report = {
        "fields": {
            "response": field_presence(responses),
            "source_info": field_presence(sources),
            "label": field_presence(labels),
        },
        "integrity": {
            "duplicate_response_ids": len(responses) - len({r["id"] for r in responses}),
            "duplicate_source_ids": len(sources) - len(task_of),
            "responses_without_source": sum(r["source_id"] not in task_of for r in responses),
            "sources_without_response": len(set(task_of) - set(responses_per_source)),
            "responses_per_source": dict(Counter(responses_per_source.values())),
            "source_ids_in_both_splits": sum(len(s) > 1 for s in splits_of.values()),
            "empty_responses": sum(not r["response"].strip() for r in responses),
            "empty_spans": sum(label["end"] <= label["start"] for label in labels),
            "spans_not_matching_their_text": sum(
                not span_matches_text(row["response"], label)
                for row in responses
                for label in row["labels"]
            ),
        },
        "tasks": {
            task: summarise_task(
                [row for row in sources if row["task_type"] == task],
                [row for row in responses if task_of.get(row["source_id"]) == task],
            )
            for task in sorted(set(task_of.values()))
        },
    }

    # Compare with the published description.
    checks = {
        "total sources": (2965, len(sources)),
        "total responses": (17790, len(responses)),
        "response fields": (sorted(RESPONSE_FIELDS), sorted(report["fields"]["response"])),
        "source fields": (sorted(SOURCE_FIELDS), sorted(report["fields"]["source_info"])),
        "label fields": (sorted(LABEL_FIELDS), sorted(report["fields"]["label"])),
        "task names": (sorted(EXPECTED_BY_TASK), sorted(report["tasks"])),
    }
    for task, expected in EXPECTED_BY_TASK.items():
        found = report["tasks"].get(task, {})
        for name, value in zip(
            ("sources", "responses", "hallucinated_responses", "spans"), expected
        ):
            checks[f"{task} {name}"] = (value, found.get(name))
    report["checks"] = {
        name: {"expected": expected, "found": found, "match": expected == found}
        for name, (expected, found) in checks.items()
    }

    paths["results"].mkdir(exist_ok=True)
    with open(paths["results"] / "data_check.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    for name, check in report["checks"].items():
        status = "OK  " if check["match"] else "DIFF"
        print(f"{status} {name}: expected {check['expected']}, found {check['found']}")
    print(json.dumps({k: report[k] for k in ("fields", "integrity", "tasks")}, indent=1))


if __name__ == "__main__":
    main()
