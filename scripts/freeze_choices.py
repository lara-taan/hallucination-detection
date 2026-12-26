"""Write every choice made on validation to one file, before the test is run.

The final test reads its settings and thresholds from this file only. Committing
it before the test proves that nothing was adjusted after seeing the results.

Run from the project root, after run_finetuned:  python -m scripts.freeze_choices
"""

import json

from src.config import load_config
from src.pipeline import file_sha256


def main():
    config = load_config()
    paths = config["paths"]

    def read_result(name):
        path = paths["results"] / f"{name}_validation.json"
        return json.loads(path.read_text(encoding="utf-8"))

    m1, m2 = read_result("baseline")["M1"], read_result("embeddings")["M2"]
    m3, fusion, finetuned = read_result("nli")["M3"], read_result("fusion"), read_result("finetuned")
    m4 = fusion["variants"]["M4 (all groups)"]

    def thresholds(report):
        return {level: report[level]["threshold"] for level in ("sentence", "answer")}

    frozen = {
        "note": "Chosen on validation and committed before the test split was scored.",
        "main_method": "M5",
        "seed": config["seed"],
        "bootstrap_samples": config["evaluation"]["bootstrap_samples"],
        "pretrained_models": config["models"],
        "M0": {"thresholds": {"sentence": 0.5, "answer": 0.5}},
        "M1": {"c": m1["chosen_c"], "thresholds": thresholds(m1)},
        "M2": {"chunk_max_words": m2["chosen_chunk_max_words"], "thresholds": thresholds(m2)},
        "M3": {**m3["chosen"], "thresholds": thresholds(m3)},
        "M4": {
            "c": m4["chosen_c"],
            "groups": m4["groups"],
            "train_sources": config["m4"]["train_sources"],
            "thresholds": thresholds(m4),
        },
        "M5": {
            "chunk_max_words": config["m5"]["chunk_max_words"],
            "top_k": config["m5"]["top_k"],
            "learning_rate": finetuned["training"]["best_learning_rate"],
            "epoch": finetuned["training"]["best"]["epoch"],
            "weights_sha256": file_sha256(paths["models"] / "m5" / "model" / "model.safetensors"),
            "thresholds": thresholds(finetuned["M5"]),
        },
        # Pairs to compare on test: is the second method better than the first?
        "planned_comparisons": [["M1", "M4"], ["M1", "M5"], ["M3", "M5"], ["M4", "M5"]],
    }
    text = json.dumps(frozen, indent=2)
    (paths["results"] / "frozen_choices.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
