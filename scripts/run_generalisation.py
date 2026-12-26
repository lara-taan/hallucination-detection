"""Generalisation: apply the detectors trained on QA to summaries, as they are.

No model, threshold or calibration is changed. The Summary test split comes from
the same dataset and the same LLMs, but the task and the sources are different.

Slow on a CPU the first time (one to two hours). A stopped run resumes.

Run from the project root, after run_test and confidence_analysis:
python -m scripts.run_generalisation
"""

import json

import pandas as pd

from src.config import load_config
from src.confidence import PlattCalibrator, brier_score, expected_calibration_error
from src.data import load_jsonl
from src.errors import group_metrics
from src.evaluation import evaluate, ranking_drop, recall_by_type, to_answer_level
from src.pipeline import FrozenDetectors, file_sha256, load_chunks
from src.plots import plot_generalisation, save_figure, set_style

METHODS = ("M1", "M2", "M3", "M4", "M5")  # M0 has no ranking to compare


def level_data(sentences, scores):
    """Return (labels, scores, sources) at sentence and answer level."""
    answers = to_answer_level(sentences, scores)
    return {
        "sentence": (sentences["label"], scores, sentences["source_id"]),
        "answer": (answers["label"], answers["score"], answers["source_id"]),
    }


def results_by_source_length(sentences, scores, frozen, config, dataset):
    """Compare M5 on sources it can read whole and on longer ones."""
    chunks = load_chunks(config["paths"]["processed_data"], dataset,
                         frozen["chunk_max_words"], sentences["source_id"])
    sizes = sentences["source_id"].map(chunks.groupby("source_id").size())
    fits = (sizes <= frozen["top_k"]).map({True: "read_whole", False: "read_in_part"})
    predictions = (scores >= frozen["thresholds"]["sentence"]).astype(int)
    return group_metrics(sentences.assign(prediction=predictions, length=fits), "length")


def main():
    config = load_config()
    paths = config["paths"]
    frozen = json.loads((paths["results"] / "frozen_choices.json").read_text(encoding="utf-8"))
    weights = paths["models"] / "m5" / "model" / "model.safetensors"
    if file_sha256(weights) != frozen["M5"]["weights_sha256"]:
        raise ValueError("The M5 weights are not the frozen ones")

    qa = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    seen = set(qa.loc[qa["split"] != "test", "source_id"])
    qa = qa[qa["split"] == "test"].reset_index(drop=True)
    qa_scores = pd.read_csv(paths["cache"] / "test_scores.csv", dtype={"sentence_id": str})
    if not qa_scores["sentence_id"].equals(qa["sentence_id"]):
        raise ValueError("The saved scores do not match the QA test sentences")

    summary = pd.DataFrame(load_jsonl(paths["processed_data"] / "summary_test_sentences.jsonl"))
    if seen & set(summary["source_id"]):
        raise ValueError("A Summary source was used for training or validation")
    scores = FrozenDetectors(config, frozen).score(summary, "summary_test")
    summary[["sentence_id"]].join(scores).to_csv(
        paths["cache"] / "summary_scores.csv", index=False
    )

    answers = to_answer_level(summary, scores["M1"])
    calibration = json.loads((paths["results"] / "confidence.json").read_text(encoding="utf-8"))
    m5 = calibration["methods"]["M5"]
    probabilities = PlattCalibrator(m5["slope"], m5["intercept"]).transform(scores["M5"])
    report = {
        "dataset": "Summary test",
        "note": "Nothing was retrained: settings and thresholds of frozen_choices.json.",
        "sentences": len(summary),
        "unsupported_sentence_rate": float(summary["label"].mean()),
        "answers": len(answers),
        "hallucinated_answer_rate": float(answers["label"].mean()),
        "methods": {
            name: {
                **evaluate(summary, scores[name], config, frozen[name]["thresholds"]),
                "sentence_recall_by_type": recall_by_type(
                    summary, scores[name], frozen[name]["thresholds"]["sentence"]
                ),
            }
            for name in scores
        },
        "auroc_change_from_qa": {},
        "m5_calibrated": {
            "ece": expected_calibration_error(summary["label"], probabilities),
            "brier": brier_score(summary["label"], probabilities),
            "mean_probability": float(probabilities.mean()),
        },
        "m5_by_source_length": {
            "qa": results_by_source_length(qa, qa_scores["M5"], frozen["M5"], config, "qa"),
            "summary": results_by_source_length(
                summary, scores["M5"], frozen["M5"], config, "summary_test"
            ),
        },
    }
    aurocs = {"sentence": {}, "answer": {}}
    for name in METHODS:
        before, after = level_data(qa, qa_scores[name]), level_data(summary, scores[name])
        report["auroc_change_from_qa"][name] = {
            level: ranking_drop(before[level], after[level], frozen["bootstrap_samples"],
                                frozen["seed"])
            for level in aurocs
        }
        for level in aurocs:
            new = report["methods"][name][level]["auroc"]
            old = new - report["auroc_change_from_qa"][name][level]["difference"]
            aurocs[level][name] = (old, new)
    (paths["results"] / "generalisation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    set_style()
    save_figure(plot_generalisation(aurocs, ("QA test", "Summary test")),
                paths["results"] / "figures" / "generalisation.png")
    table = pd.DataFrame(
        {
            (level, metric): {name: m[level][metric] for name, m in report["methods"].items()}
            for level in ("sentence", "answer")
            for metric in ("precision", "recall", "f1", "accuracy", "auroc", "pr_auc")
        }
    )
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
