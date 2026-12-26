"""Final evaluation: score every method on the test split with the frozen choices.

This is the only script that evaluates on the QA test split. It first checks that
the rebuilt pipeline gives the same validation scores as before.

Slow on a CPU the first time (one to two hours). A stopped run resumes.

Run from the project root, after freeze_choices:  python -m scripts.run_test
"""

import json

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_jsonl
from src.evaluation import compare_rankings, evaluate, recall_by_type, to_answer_level
from src.pipeline import FrozenDetectors, file_sha256
from src.plots import plot_precision_recall, save_figure, set_style


def main():
    config = load_config()
    paths = config["paths"]
    frozen = json.loads((paths["results"] / "frozen_choices.json").read_text(encoding="utf-8"))
    weights = paths["models"] / "m5" / "model" / "model.safetensors"
    if file_sha256(weights) != frozen["M5"]["weights_sha256"]:
        raise ValueError("The M5 weights are not the frozen ones")

    detectors = FrozenDetectors(config, frozen)
    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    validation = table[table["split"] == "validation"].reset_index(drop=True)
    rebuilt = detectors.score_feature_models(validation, "qa")
    for name in ("M1", "M2", "M3", "M4"):
        saved = np.load(paths["cache"] / f"{name.lower()}_validation_scores.npy")
        if not np.allclose(rebuilt[name], saved, atol=1e-6):
            raise ValueError(f"{name} no longer gives its validation scores")
    print("The pipeline reproduces the validation scores of M1 to M4", flush=True)

    test = table[table["split"] == "test"].reset_index(drop=True)
    scores = detectors.score(test, "qa")
    # Kept for the error analysis, so the models never have to run on test again.
    test[["sentence_id"]].join(scores).to_csv(paths["cache"] / "test_scores.csv", index=False)

    answers = to_answer_level(test, scores["M1"])
    report = {
        "split": "test",
        "note": "Scored once, with the settings and thresholds of frozen_choices.json.",
        "sentences": len(test),
        "unsupported_sentence_rate": float(test["label"].mean()),
        "answers": len(answers),
        "hallucinated_answer_rate": float(answers["label"].mean()),
        "methods": {},
    }
    for name in scores:
        thresholds = frozen[name]["thresholds"]
        report["methods"][name] = {
            **evaluate(test, scores[name], config, thresholds),
            "sentence_recall_by_type": recall_by_type(
                test, scores[name], thresholds["sentence"]
            ),
        }
    report["comparisons"] = {
        f"{second}_minus_{first}": compare_rankings(
            test, scores[first], scores[second], frozen["bootstrap_samples"], frozen["seed"]
        )
        for first, second in frozen["planned_comparisons"]
    }
    (paths["results"] / "test_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    set_style()
    methods = {name: (scores[name], report["methods"][name]) for name in ("M1", "M3", "M4", "M5")}
    save_figure(plot_precision_recall(test, methods, split="test"),
                paths["results"] / "figures" / "test_precision_recall.png")
    summary = pd.DataFrame(
        {
            (level, metric): {name: m[level][metric] for name, m in report["methods"].items()}
            for level in ("sentence", "answer")
            for metric in ("precision", "recall", "f1", "accuracy", "auroc", "pr_auc")
        }
    )
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
