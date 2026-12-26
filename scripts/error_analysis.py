"""Error analysis of M5 on the test split, from the scores saved by run_test.

Nothing is tuned here. The categories were assigned by reading each sentence next
to its source (see annotations/README.md); this script checks and counts them.

Run from the project root, after run_test:  python -m scripts.error_analysis
"""

import json

import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config
from src.data import load_jsonl
from src.errors import group_metrics, load_annotations
from src.pipeline import NeuralModels, load_chunks
from src.plots import horizontal_bars, save_figure, set_style
from src.verification import combine_evidence


def load_predictions(config, frozen):
    """Return the test sentences with M5's score, prediction and evidence."""
    paths = config["paths"]
    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    test = table[table["split"] == "test"].reset_index(drop=True)
    scores = pd.read_csv(paths["cache"] / "test_scores.csv", dtype={"sentence_id": str})
    if not scores["sentence_id"].equals(test["sentence_id"]):
        raise ValueError("The saved scores do not match the test sentences")
    test["score"] = scores["M5"]
    test["prediction"] = (test["score"] >= frozen["thresholds"]["sentence"]).astype(int)

    # Rebuild the text that M5 read: its closest chunks, in source order.
    chunks = load_chunks(
        paths["processed_data"], "qa", frozen["chunk_max_words"], test["source_id"]
    )
    positions, _ = NeuralModels(config).retrieve(test, chunks, frozen["top_k"])
    test["evidence"] = combine_evidence(chunks["text"].tolist(), positions)
    sources = {
        s["source_id"]: s["source_info"]["question"]
        for s in load_jsonl(paths["raw_data"] / "source_info.jsonl")
        if s["task_type"] == "QA"
    }
    test["question"] = test["source_id"].map(sources)
    return test


def write_examples(test, comments, path):
    """Write the chosen examples as Markdown, correct ones first."""
    names = {0: "supported", 1: "unsupported"}
    rows = comments.merge(test, on="sentence_id", how="left", validate="one_to_one")
    right = rows["label"] == rows["prediction"]
    lines = [
        "# Example predictions of M5 on the test split",
        "",
        "Picked for clarity from sentences read during the error analysis, so they do not "
        "show how common each case is. The counts are in `error_analysis.json`.",
    ]
    for title, part in (("Correct", rows[right]), ("Incorrect", rows[~right])):
        lines += ["", f"## {title} predictions ({len(part)})"]
        for row in part.itertuples():
            lines += [
                "",
                f"### {row.question}",
                "",
                f"> {' '.join(row.text.split())}",
                "",
                f"- **Label:** {names[row.label]}. **Prediction:** {names[row.prediction]} "
                f"(score {row.score:.3f}).",
                f"- **Comment:** {row.comment}",
                f"- **Written by:** {row.model} (sentence `{row.sentence_id}`)",
                "",
                "<details><summary>Source evidence given to M5</summary>",
                "",
                " ".join(row.evidence.split()).replace("<", "&lt;"),
                "",
                "</details>",
            ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(right.sum()), int((~right).sum())


def plot_groups(by_type, by_model):
    """Draw recall by type and LLM, and false alarms by LLM."""
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    enough = {name: row for name, row in by_model.items() if row["unsupported"] >= 30}
    for ax, groups, title in (
        (axes[0], by_type, "Unsupported sentences found, by type"),
        (axes[1], enough, "Unsupported sentences found, by LLM"),
    ):
        names = [f"{name}\n({row['unsupported']} sentences)" for name, row in groups.items()]
        horizontal_bars(ax, names, [100 * r["recall"] for r in groups.values()], title, "{:.0f}%")
    horizontal_bars(axes[2], list(by_model), [100 * r["false_alarm_rate"] for r in by_model.values()],
                    "Supported sentences wrongly flagged, by LLM")
    return figure


def plot_categories(counts):
    """Draw how often each category occurs in the two samples of errors."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for ax, error, title in zip(axes, ("missed", "false_alarm"), ("Missed", "False alarms")):
        names = [name.replace("_", " ") for name in counts[error]]
        total = sum(counts[error].values())
        horizontal_bars(ax, names, list(counts[error].values()),
                        f"{title} ({total} sampled)", "{:.0f}")
    return figure


def main():
    config = load_config()
    results = config["paths"]["results"]
    frozen = json.loads((results / "frozen_choices.json").read_text(encoding="utf-8"))["M5"]
    test = load_predictions(config, frozen)

    missed = test[(test["label"] == 1) & (test["prediction"] == 0)]
    false_alarms = test[(test["label"] == 0) & (test["prediction"] == 1)]
    size, seed = config["evaluation"]["error_sample_size"], config["seed"]
    sample = pd.concat([d.sample(size, random_state=seed) for d in (missed, false_alarms)])
    folder = config["paths"]["annotations"]
    categories = load_annotations(folder / "error_categories.csv", sample["sentence_id"])
    conflicts = missed[missed["label_types"].map(lambda types: "Evident Conflict" in types)]
    conflict_kinds = load_annotations(
        folder / "missed_contradictions.csv", conflicts["sentence_id"]
    )
    counts = {
        error: categories.loc[categories["error"] == error, "category"].value_counts().to_dict()
        for error in ("missed", "false_alarm")
    }

    unsupported = test[test["label"] == 1]
    by_type = group_metrics(unsupported.explode("label_types"), "label_types")
    only_true = unsupported["only_implicit_true"].map(
        {True: "true_but_not_in_source", False: "other"}
    )
    by_type_report = {
        name: {key: row[key] for key in ("unsupported", "found", "recall")}
        for name, row in by_type.items()
    }
    by_truth = {
        name: {key: row[key] for key in ("unsupported", "found", "recall")}
        for name, row in group_metrics(unsupported.assign(truth=only_true), "truth").items()
    }
    by_model = group_metrics(test, "model")
    answer_threshold = frozen["thresholds"]["answer"]
    answers = test.groupby("response_id").agg(
        model=("model", "first"), label=("label", "max"), score=("score", "max")
    )
    answers["prediction"] = (answers["score"] >= answer_threshold).astype(int)

    comments = pd.read_csv(folder / "examples.csv", dtype=str)
    correct, incorrect = write_examples(test, comments, results / "error_examples.md")
    report = {
        "method": "M5",
        "split": "test",
        "missed": len(missed),
        "missed_questions": int(missed["source_id"].nunique()),
        "false_alarms": len(false_alarms),
        "sampled_per_error": size,
        "sampled_categories": counts,
        "missed_contradictions": conflict_kinds["category"].value_counts().to_dict(),
        "sentences_by_type": by_type_report,
        "sentences_by_implicit_true": by_truth,
        "sentences_by_model": by_model,
        "answers_by_model": group_metrics(answers, "model"),
        "examples": {"correct": correct, "incorrect": incorrect},
    }
    (results / "error_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    set_style()
    save_figure(plot_groups(by_type_report, by_model), results / "figures" / "m5_errors_by_group.png")
    save_figure(plot_categories(counts), results / "figures" / "m5_error_categories.png")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
