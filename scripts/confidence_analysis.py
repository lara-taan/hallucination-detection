"""Evidence and confidence: a verdict, a probability and a source chunk per sentence.

The correction that turns scores into probabilities is fitted on validation. The
test split is used only to measure it, from the scores saved by run_test. Verdicts
still use the frozen thresholds, so the test results do not change.

Run from the project root, after run_test:  python -m scripts.confidence_analysis
"""

import json

import numpy as np
import pandas as pd

from src.config import load_config
from src.confidence import (
    PlattCalibrator,
    best_evidence,
    bootstrap,
    brier_score,
    expected_calibration_error,
    reliability_table,
    review_curve,
    verdict_confidence,
)
from src.data import load_jsonl
from src.pipeline import NeuralModels, load_chunks
from src.plots import plot_reliability, plot_review, save_figure, set_style

METHODS = ("M1", "M4", "M5")  # the methods whose score is meant as a probability
REVIEWED = (0, 0.05, 0.1, 0.2, 0.3, 0.5)
EXAMPLE_ANSWER = "15106"  # one test answer, shown in full in the results


def calibration_report(test, probabilities, config):
    """Return ECE and Brier score on test, with 95% intervals."""
    labels = test["label"].to_numpy()
    report = {}
    for name, metric in (("ece", expected_calibration_error), ("brier", brier_score)):
        report[name] = metric(labels, probabilities)
        report[f"{name}_ci95"] = bootstrap(
            lambda rows: metric(labels[rows], probabilities[rows]),
            test["source_id"], config["evaluation"]["bootstrap_samples"], config["seed"],
        )
    report["mean_probability"] = float(np.mean(probabilities))
    return report


def review_report(labels, verdicts, confidence, curve):
    """Return what is left, and what the reviewer sees, at a few review budgets."""
    order = np.argsort(confidence, kind="stable")
    labels, verdicts = labels[order], verdicts[order]
    report = []
    for share in REVIEWED:
        k = round(share * len(labels))
        report.append(
            {
                "reviewed_share": share,
                "reviewed": k,
                "error_rate_of_rest": float(curve["error_rate"].iloc[k]),
                "missed_seen": int(((labels == 1) & (verdicts == 0))[:k].sum()),
                "false_alarms_seen": int(((labels == 0) & (verdicts == 1))[:k].sum()),
            }
        )
    return report


def add_evidence(test, config, frozen):
    """Add the source chunk to show for each sentence, chosen among those M5 read."""
    chunks = load_chunks(
        config["paths"]["processed_data"], "qa", frozen["M5"]["chunk_max_words"],
        test["source_id"],
    )
    # M3 already scored these chunks for the test run, so its scores are cached.
    if frozen["M3"]["chunk_max_words"] != frozen["M5"]["chunk_max_words"]:
        raise ValueError("M3 and M5 must read the same chunks")
    models, top_k = NeuralModels(config), frozen["M5"]["top_k"]
    positions, _ = models.retrieve(test, chunks, top_k)
    support = models.verify(test, chunks, frozen["M3"]["top_k"])[:, :top_k, 0]
    best = best_evidence(positions, support)
    rows = np.arange(len(test))
    return test.assign(
        evidence=chunks["text"].to_numpy()[positions[rows, best]], support=support[rows, best]
    )


def write_example(rows, path):
    """Show the detector's output for one answer as a Markdown table."""
    lines = [
        "# Output for one test answer",
        "",
        "For each sentence: M5's verdict, its calibrated probability of being unsupported, "
        "and the source chunk to check first: the one that M3 says supports it, or else the "
        "closest in meaning. It does not prove the sentence, and means little for lines "
        "like \"Sure!\".",
        "",
        "| Sentence | Verdict | Probability | True label | Source chunk to check |",
        "|---|---|---|---|---|",
    ]
    for row in rows.itertuples():
        text, evidence = (
            " ".join(t.split()).replace("|", "\\|").replace("<", "&lt;")
            for t in (row.text, row.evidence)
        )
        label = "unsupported" if row.label else "supported"
        lines.append(f"| {text} | {row.verdict} | {row.probability:.2f} | {label} | {evidence} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    config = load_config()
    paths = config["paths"]
    frozen = json.loads((paths["results"] / "frozen_choices.json").read_text(encoding="utf-8"))
    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    validation = table[table["split"] == "validation"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)
    scores = pd.read_csv(paths["cache"] / "test_scores.csv", dtype={"sentence_id": str})
    if not scores["sentence_id"].equals(test["sentence_id"]):
        raise ValueError("The saved scores do not match the test sentences")

    labels = test["label"].to_numpy()
    base_rate = np.full(len(test), validation["label"].mean())
    report = {
        "split": "test",
        "note": "Calibration fitted on validation. Verdicts use the frozen thresholds.",
        "sentences": len(test),
        "unsupported_rate": float(labels.mean()),
        "constant_guess_brier": brier_score(labels, base_rate),
        "methods": {},
    }
    curves, tables, probabilities = {}, {}, {}
    for name in METHODS:
        fitted_on = np.load(paths["cache"] / f"{name.lower()}_validation_scores.npy")
        calibrator = PlattCalibrator().fit(fitted_on, validation["label"])
        raw = scores[name].to_numpy()
        calibrated = calibrator.transform(raw)
        verdicts = (raw >= frozen[name]["thresholds"]["sentence"]).astype(int)
        confidence = verdict_confidence(calibrated, verdicts)
        curve = review_curve(labels, verdicts, confidence)
        threshold = calibrator.transform([frozen[name]["thresholds"]["sentence"]])[0]
        report["methods"][name] = {
            "slope": calibrator.slope,
            "intercept": calibrator.intercept,
            "calibrated_threshold": float(threshold),
            "before": calibration_report(test, raw, config),
            "after": calibration_report(test, calibrated, config),
            "human_review": review_report(labels, verdicts, confidence, curve),
        }
        curves[name], probabilities[name] = curve, calibrated
        if name == "M5":
            tables = {
                "M5 before calibration (test)": reliability_table(labels, raw),
                "M5 after calibration (test)": reliability_table(labels, calibrated),
            }
            report["methods"][name]["reliability"] = {
                key: t.reset_index().to_dict("records")
                for key, t in zip(("before", "after"), tables.values())
            }
            test["verdict"] = np.where(verdicts == 1, "unsupported", "supported")
            test["probability"] = calibrated
    (paths["results"] / "confidence.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    test = add_evidence(test, config, frozen)
    columns = ["sentence_id", "text", "verdict", "probability", "evidence", "support", "label"]
    # Not committed: this table repeats most of the dataset's text.
    test[columns].to_csv(paths["cache"] / "test_evidence.csv", index=False)
    write_example(test[test["response_id"] == EXAMPLE_ANSWER],
                  paths["results"] / "evidence_example.md")

    set_style()
    save_figure(plot_reliability(tables), paths["results"] / "figures" / "m5_reliability.png")
    save_figure(plot_review(curves), paths["results"] / "figures" / "human_review.png")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
