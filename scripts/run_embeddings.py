"""Score M2 (sentence embeddings) on validation and compare it with M1.

M2 has nothing to train. Its score is 1 minus the similarity between a sentence
and the closest source chunk: the further from every chunk, the more suspicious.
Only the chunk size and the thresholds are chosen, on validation.

Run from the project root, after run_baseline:  python -m scripts.run_embeddings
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


def main():
    config = load_config()
    paths, settings = config["paths"], config["models"]["embedding"]
    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    validation = table[table["split"] == "validation"].reset_index(drop=True)
    labels = validation["label"]

    @cache
    def make_embedder():
        from src.neural import Embedder  # slow import, skipped when all is cached

        return Embedder(settings)

    scores, by_chunk_size = {}, {}
    for size in config["preprocessing"]["chunk_max_words"]:
        chunks = pd.DataFrame(load_jsonl(paths["processed_data"] / f"qa_chunks_{size}.jsonl"))
        chunks = chunks[chunks["source_id"].isin(validation["source_id"])]
        _, similarities = embed_and_retrieve(
            validation, chunks, settings, paths["cache"], make_embedder, top_k=1
        )
        scores[size] = 1 - similarities[:, 0]
        by_chunk_size[str(size)] = {
            "chunks_per_source": round(len(chunks) / chunks["source_id"].nunique(), 2),
            "sentence_auroc": float(roc_auc_score(labels, scores[size])),
            "sentence_pr_auc": float(average_precision_score(labels, scores[size])),
        }
    best_size = max(scores, key=lambda size: by_chunk_size[str(size)]["sentence_pr_auc"])
    m2_scores = scores[best_size]
    m1_scores = np.load(paths["cache"] / "m1_validation_scores.npy")
    m1_report = json.loads(
        (paths["results"] / "baseline_validation.json").read_text(encoding="utf-8")
    )["M1"]

    m2_report = evaluate(validation, m2_scores, config)
    report = {
        "split": "validation",
        "note": "The chunk size and thresholds were chosen on this same split, so the "
                "scores are slightly optimistic. The test split was not used.",
        "by_chunk_size": by_chunk_size,
        "M2": {
            "chosen_chunk_max_words": best_size,
            **m2_report,
            "sentence_recall_by_type": recall_by_type(
                validation, m2_scores, m2_report["sentence"]["threshold"]
            ),
        },
        "M2_minus_M1": compare_rankings(
            validation, m1_scores, m2_scores,
            config["evaluation"]["bootstrap_samples"], config["seed"],
        ),
        # Are the most suspicious sentences really unsupported?
        "precision_in_top_200_sentences": {
            name: float(labels[np.argsort(-values, kind="stable")[:200]].mean())
            for name, values in (("M1", m1_scores), ("M2", m2_scores))
        },
        "rank_correlation_of_M1_and_M2": float(
            pd.Series(m1_scores).corr(pd.Series(m2_scores), method="spearman")
        ),
    }
    (paths["results"] / "embeddings_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.save(paths["cache"] / "m2_validation_scores.npy", m2_scores)

    set_style()
    figure = plot_precision_recall(
        validation, {"M1": (m1_scores, m1_report), "M2": (m2_scores, m2_report)}
    )
    save_figure(figure, paths["results"] / "figures" / "m1_m2_precision_recall.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
