"""Train M4 (fusion of M1, M2 and M3 features) and run an ablation on validation.

M4 is a logistic regression on four groups of features:
- lexical: the word-overlap features of M1
- embedding: the similarity to the closest chunk, as in M2
- nli: the best entailment and contradiction among the retrieved chunks, as in M3
- phrases: flags for sentences about the answer itself ("Here are the steps:")

The NLI model is slow on a CPU, so M4 is trained on a random third of the
training questions. M1 is retrained on the same third for a fair comparison.
The ablation removes one group at a time to show what each one contributes.

Slow the first time (about an hour). A stopped run resumes.

Run from the project root, after run_nli:  python -m scripts.run_fusion
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.data import get_passages, load_jsonl
from src.evaluation import compare_rankings, evaluate, recall_by_type
from src.features import LEXICAL_FEATURES, LexicalFeatures, phrase_features
from src.models import fit_best_classifier
from src.plots import horizontal_bars, plot_precision_recall, save_figure, set_style
from src.retrieval import embed_and_retrieve
from src.splits import sample_sources
from src.verification import nli_features, verify

GROUPS = {
    "lexical": LEXICAL_FEATURES,
    "embedding": ["similarity"],
    "nli": ["entailment", "contradiction"],
    "phrases": ["mentions_passages", "announces_answer"],
}
# Each variant lists the feature groups it keeps.
VARIANTS = {
    "M4 (all groups)": ["lexical", "embedding", "nli", "phrases"],
    "without lexical": ["embedding", "nli", "phrases"],
    "without embedding": ["lexical", "nli", "phrases"],
    "without nli": ["lexical", "embedding", "phrases"],
    "without phrases": ["lexical", "embedding", "nli"],
    "lexical + phrases": ["lexical", "phrases"],
    "lexical only (M1)": ["lexical"],
}


def neural_features(sentences, config, m2_chunk_size, m3_settings):
    """Compute the M2 and M3 features, reusing cached model outputs."""
    paths, models = config["paths"], config["models"]

    @cache
    def make_embedder():
        from src.neural import Embedder  # slow import, skipped when all is cached

        return Embedder(models["embedding"])

    @cache
    def make_nli():
        from src.neural import NLIModel

        return NLIModel(models["nli"])

    def retrieve_chunks(size, top_k):
        chunks = pd.DataFrame(load_jsonl(paths["processed_data"] / f"qa_chunks_{size}.jsonl"))
        chunks = chunks[chunks["source_id"].isin(sentences["source_id"])].reset_index(drop=True)
        return chunks, *embed_and_retrieve(
            sentences, chunks, models["embedding"], paths["cache"], make_embedder, top_k
        )

    _, _, similarities = retrieve_chunks(m2_chunk_size, 1)
    top_k = m3_settings["top_k"]
    chunks, positions, _ = retrieve_chunks(m3_settings["chunk_max_words"], top_k)
    probabilities = verify(sentences, chunks, positions, models["nli"], paths["cache"], make_nli)
    return nli_features(probabilities, top_k).assign(similarity=similarities[:, 0])


def alerts_in_common(labels, scores_a, scores_b, n_alerts):
    """Count the unsupported sentences found by two methods with equal alerts."""
    top_a, top_b = (
        set(np.argsort(-scores, kind="stable")[:n_alerts]) for scores in (scores_a, scores_b)
    )
    positives = set(np.flatnonzero(labels))
    return {
        "alerts_each": n_alerts,
        "both": len(top_a & top_b & positives),
        "first_only": len((top_a - top_b) & positives),
        "second_only": len((top_b - top_a) & positives),
    }


def main():
    config = load_config()
    paths = config["paths"]

    def read_result(name):
        return json.loads((paths["results"] / name).read_text(encoding="utf-8"))

    embedding_results = read_result("embeddings_validation.json")
    nli_results = read_result("nli_validation.json")

    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    train = table[table["split"] == "train"]
    chosen = sample_sources(train["source_id"], config["m4"]["train_sources"], config["seed"])
    train = train[train["source_id"].isin(chosen)].reset_index(drop=True)
    validation = table[table["split"] == "validation"].reset_index(drop=True)
    source_ids = chosen | set(validation["source_id"])
    passages = {
        source["source_id"]: get_passages(source)
        for source in load_jsonl(paths["raw_data"] / "source_info.jsonl")
        if source["source_id"] in source_ids
    }

    extractor = LexicalFeatures().fit(train, passages)
    features = {}
    for name, sentences in (("train", train), ("validation", validation)):
        features[name] = pd.concat(
            [
                extractor.transform(sentences, passages),
                neural_features(
                    sentences, config,
                    embedding_results["M2"]["chosen_chunk_max_words"],
                    nli_results["M3"]["chosen"],
                ),
                phrase_features(sentences["text"]),
            ],
            axis=1,
        )

    # Train every variant in the same way: only its feature columns differ.
    labels = validation["label"]
    models, scores, variants = {}, {}, {}
    for name, groups in VARIANTS.items():
        columns = [column for group in groups for column in GROUPS[group]]
        model, best_c, _ = fit_best_classifier(
            features["train"][columns], train["label"],
            features["validation"][columns], labels, config["m4"]["c_values"],
        )
        models[name] = (model, columns)
        scores[name] = model.predict_proba(features["validation"][columns])[:, 1]
        report = evaluate(validation, scores[name], config)
        variants[name] = {"groups": groups, "chosen_c": best_c, **report}

    m4_name, m1_same_name = "M4 (all groups)", "lexical only (M1)"
    m4_scores, m4_report = scores[m4_name], variants[m4_name]
    model, columns = models[m4_name]

    saved = {
        "M1": read_result("baseline_validation.json")["M1"],
        "M2": embedding_results["M2"],
        "M3": nli_results["M3"],
    }
    methods = {
        name: (np.load(paths["cache"] / f"{name.lower()}_validation_scores.npy"), report)
        for name, report in saved.items()
    }
    methods["M4"] = (m4_scores, m4_report)

    bootstrap = (config["evaluation"]["bootstrap_samples"], config["seed"])
    about_answer = features["validation"][GROUPS["phrases"]].max(axis=1).to_numpy() == 1
    supported = labels.to_numpy() == 0
    false_alarms, found = {}, {}
    for name, (values, method_report) in methods.items():
        flagged = values >= method_report["sentence"]["threshold"]
        wrong, right = flagged & supported, flagged & ~supported
        false_alarms[name] = {
            "all": int(wrong.sum()), "with_answer_phrases": int((wrong & about_answer).sum())
        }
        found[name] = {
            "all": int(right.sum()), "with_answer_phrases": int((right & about_answer).sum())
        }
    m1_alerts = saved["M1"]["sentence"]["confusion_matrix"]
    report = {
        "split": "validation",
        "note": "C and the thresholds were chosen on this same split, so the scores "
                "are slightly optimistic. The test split was not used.",
        "training_sample": {
            "sources": len(chosen),
            "sentences": len(train),
            "unsupported_rate": float(train["label"].mean()),
        },
        "M4": {
            **m4_report,
            "sentence_recall_by_type": recall_by_type(
                validation, m4_scores, m4_report["sentence"]["threshold"]
            ),
            "weights_on_scaled_features": dict(zip(columns, model[-1].coef_[0].tolist())),
        },
        "variants": variants,
        # Negative differences mean that removing the group makes M4 worse.
        "variant_minus_M4": {
            name: compare_rankings(validation, m4_scores, values, *bootstrap)
            for name, values in scores.items()
            if name != m4_name
        },
        "M4_minus_M1_trained_on_all": compare_rankings(
            validation, methods["M1"][0], m4_scores, *bootstrap
        ),
        "M4_minus_M3": compare_rankings(validation, methods["M3"][0], m4_scores, *bootstrap),
        "false_alarms": false_alarms,
        # The phrase flags have a cost: real hallucinations in such sentences.
        "unsupported_found": found,
        "unsupported_in_total": {
            "all": int((~supported).sum()),
            "with_answer_phrases": int((~supported & about_answer).sum()),
        },
        "unsupported_found_by_M1_and_M3": alerts_in_common(
            labels, methods["M1"][0], methods["M3"][0], m1_alerts["tp"] + m1_alerts["fp"]
        ),
    }
    (paths["results"] / "fusion_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.save(paths["cache"] / "m4_validation_scores.npy", m4_scores)

    set_style()
    figures = paths["results"] / "figures"
    save_figure(plot_precision_recall(validation, methods),
                figures / "m1_to_m4_precision_recall.png")
    figure, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    horizontal_bars(
        ax, list(variants), [variant["sentence"]["pr_auc"] for variant in variants.values()],
        "M4 ablation: sentence PR-AUC on validation", label_format="{:.3f}",
    )
    save_figure(figure, figures / "m4_ablation.png")

    summary = {name: {level: {metric: round(variant[level][metric], 3)
                              for metric in ("precision", "recall", "f1", "auroc", "pr_auc")}
                      for level in ("sentence", "answer")}
               for name, variant in variants.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
