"""Score M3 (NLI verification) on validation and compare it with M1 and M2.

For each sentence, M2's embeddings retrieve the closest source chunks and the
NLI model judges whether each one entails, contradicts or is neutral to it.
Nothing is trained. The chunk size, the number of chunks, the type of score and
the thresholds are chosen on validation.

Slow on a CPU the first time (see results/timing.json). A stopped run resumes.

Run from the project root, after run_embeddings:  python -m scripts.run_nli
"""

import json
from functools import cache

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import load_config
from src.data import load_jsonl
from src.evaluation import compare_rankings, evaluate, recall_by_type
from src.plots import plot_precision_recall, save_figure, set_style
from src.retrieval import embed_and_retrieve
from src.verification import nli_scores, verify


def main():
    config = load_config()
    paths, models = config["paths"], config["models"]
    top_ks = config["m3"]["top_k"]
    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    validation = table[table["split"] == "validation"].reset_index(drop=True)
    labels = validation["label"]

    @cache
    def make_embedder():
        from src.neural import Embedder  # slow import, skipped when all is cached

        return Embedder(models["embedding"])

    @cache
    def make_nli():
        from src.neural import NLIModel

        return NLIModel(models["nli"])

    settings_tried, scores = [], {}
    for size in config["preprocessing"]["chunk_max_words"]:
        chunks = pd.DataFrame(load_jsonl(paths["processed_data"] / f"qa_chunks_{size}.jsonl"))
        chunks = chunks[chunks["source_id"].isin(validation["source_id"])].reset_index(drop=True)
        positions, _ = embed_and_retrieve(
            validation, chunks, models["embedding"], paths["cache"], make_embedder, max(top_ks)
        )
        # The top-5 results contain the top-1 and top-3 results.
        probabilities = verify(
            validation, chunks, positions, models["nli"], paths["cache"], make_nli
        )
        for top_k in top_ks:
            for kind, values in nli_scores(probabilities, top_k).items():
                scores[size, top_k, kind] = values
                settings_tried.append(
                    {
                        "chunk_max_words": size,
                        "top_k": top_k,
                        "score": kind,
                        "sentence_auroc": float(roc_auc_score(labels, values)),
                        "sentence_pr_auc": float(average_precision_score(labels, values)),
                    }
                )
    best = max(settings_tried, key=lambda row: row["sentence_pr_auc"])
    m3_scores = scores[best["chunk_max_words"], best["top_k"], best["score"]]
    m3_report = evaluate(validation, m3_scores, config)

    methods = {}
    for name, file in (("M1", "baseline"), ("M2", "embeddings")):
        saved = (paths["results"] / f"{file}_validation.json").read_text(encoding="utf-8")
        values = np.load(paths["cache"] / f"{name.lower()}_validation_scores.npy")
        methods[name] = (values, json.loads(saved)[name])
    methods["M3"] = (m3_scores, m3_report)

    bootstrap = (config["evaluation"]["bootstrap_samples"], config["seed"])
    report = {
        "split": "validation",
        "note": "The settings and thresholds were chosen on this same split, so the "
                "scores are slightly optimistic. The test split was not used.",
        "settings_tried": settings_tried,
        "M3": {
            "chosen": {name: best[name] for name in ("chunk_max_words", "top_k", "score")},
            **m3_report,
            "sentence_recall_by_type": recall_by_type(
                validation, m3_scores, m3_report["sentence"]["threshold"]
            ),
        },
        "M3_minus_M1": compare_rankings(validation, methods["M1"][0], m3_scores, *bootstrap),
        "M3_minus_M2": compare_rankings(validation, methods["M2"][0], m3_scores, *bootstrap),
        "precision_in_top_200_sentences": {
            name: float(labels[np.argsort(-values, kind="stable")[:200]].mean())
            for name, (values, _) in methods.items()
        },
        "rank_correlation_of_M1_and_M3": float(
            pd.Series(methods["M1"][0]).corr(pd.Series(m3_scores), method="spearman")
        ),
    }
    (paths["results"] / "nli_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.save(paths["cache"] / "m3_validation_scores.npy", m3_scores)

    set_style()
    figure = plot_precision_recall(validation, methods)
    save_figure(figure, paths["results"] / "figures" / "m1_m2_m3_precision_recall.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
