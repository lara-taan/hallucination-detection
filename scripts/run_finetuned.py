"""Compare M5 (the fine-tuned NLI model) with the other methods on validation.

The training itself runs on a GPU, in notebooks/finetune_colab.ipynb. Unzip its
output (m5_output.zip) into models/m5 first. This script needs no GPU.

Two "before" models are compared with M5:
- M3, as used so far: it reads the retrieved chunks one at a time.
- the same original model reading the chunks together, exactly like M5. The gap
  between this one and M5 is due to the training alone.

Run from the project root, after run_fusion:  python -m scripts.run_finetuned
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_jsonl
from src.evaluation import compare_rankings, evaluate, recall_by_type
from src.features import phrase_features
from src.plots import plot_precision_recall, plot_training_curves, save_figure, set_style


def drop_repeated_checks(history):
    """Drop validation checks made within a few steps of the previous one.

    The notebook version that trained M5 sometimes validated twice at the end of
    an epoch. The repeat adds nothing, and its training loss covers one or two
    batches only. (The notebook has been fixed since.)
    """
    kept = history[:1]
    for row in history[1:]:
        if row["epoch"] - kept[-1]["epoch"] > 0.01:
            kept.append(row)
    return kept


def main():
    config = load_config()
    paths = config["paths"]
    training = json.loads((paths["models"] / "m5" / "m5_training.json").read_text())
    if training["quick_test"]:
        raise ValueError("models/m5 holds a quick test, not a full training run")

    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    validation = table[table["split"] == "validation"].reset_index(drop=True)
    colab = pd.read_csv(paths["models"] / "m5" / "m5_validation_scores.csv")
    if colab["sentence_id"].tolist() != validation["sentence_id"].tolist():
        raise ValueError("The Colab scores do not match the validation sentences")

    methods = {}
    for name, file in (("M1", "baseline"), ("M3", "nli"), ("M4", "fusion")):
        saved = (paths["results"] / f"{file}_validation.json").read_text(encoding="utf-8")
        values = np.load(paths["cache"] / f"{name.lower()}_validation_scores.npy")
        methods[name] = (values, json.loads(saved)[name])
    m5_scores, before_scores = colab["after"].to_numpy(), colab["before"].to_numpy()
    m5_report = evaluate(validation, m5_scores, config)
    methods["M5"] = (m5_scores, m5_report)

    bootstrap = (config["evaluation"]["bootstrap_samples"], config["seed"])
    supported = validation["label"].to_numpy() == 0
    about_answer = phrase_features(validation["text"]).max(axis=1).to_numpy() == 1
    on_answer_phrases = {
        "unsupported_in_total": int((~supported & about_answer).sum()),
    }
    for name, (values, method_report) in methods.items():
        flagged = (values >= method_report["sentence"]["threshold"]) & about_answer
        on_answer_phrases[name] = {
            "found": int((flagged & ~supported).sum()),
            "false_alarms": int((flagged & supported).sum()),
        }

    report = {
        "split": "validation",
        "note": "The learning rate, epoch and thresholds were chosen on this same split, "
                "so the scores are slightly optimistic. The test split was not used.",
        "training": {
            name: training[name]
            for name in ("device", "settings", "positive_weight", "train_sentences",
                         "best_learning_rate", "best", "histories")
        },
        "M5": {
            **m5_report,
            "sentence_recall_by_type": recall_by_type(
                validation, m5_scores, m5_report["sentence"]["threshold"]
            ),
        },
        "original_model_same_input": evaluate(validation, before_scores, config),
        "M5_minus_original_same_input": compare_rankings(
            validation, before_scores, m5_scores, *bootstrap
        ),
        "M5_minus_M3": compare_rankings(validation, methods["M3"][0], m5_scores, *bootstrap),
        "M5_minus_M4": compare_rankings(validation, methods["M4"][0], m5_scores, *bootstrap),
        "sentences_with_answer_phrases": on_answer_phrases,
    }
    (paths["results"] / "finetuned_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.save(paths["cache"] / "m5_validation_scores.npy", m5_scores)

    set_style()
    figures = paths["results"] / "figures"
    save_figure(plot_precision_recall(validation, methods),
                figures / "m5_precision_recall.png")
    curves = {rate: drop_repeated_checks(rows) for rate, rows in training["histories"].items()}
    save_figure(plot_training_curves(curves), figures / "m5_training_curves.png")
    plt.close("all")
    print(json.dumps({name: value for name, value in report.items() if name != "training"},
                     indent=2))


if __name__ == "__main__":
    main()
