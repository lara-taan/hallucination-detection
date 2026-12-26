"""Score new sentences with every method, using only the frozen choices.

Used by the final test, so that nothing can be adjusted once the test results
are known. The settings come from results/frozen_choices.json.
"""

import hashlib
from functools import cached_property

import numpy as np
import pandas as pd

from src.data import get_passages, load_jsonl
from src.features import LEXICAL_FEATURES, LexicalFeatures, phrase_features
from src.models import make_classifier
from src.retrieval import embed_and_retrieve
from src.splits import sample_sources
from src.verification import combine_evidence, nli_features, nli_scores, score_pairs, verify

# The feature groups of M4 (see scripts/run_fusion.py for what each one means).
FEATURE_GROUPS = {
    "lexical": LEXICAL_FEATURES,
    "embedding": ["similarity"],
    "nli": ["entailment", "contradiction"],
    "phrases": ["mentions_passages", "announces_answer"],
}


def file_sha256(path):
    """Return the fingerprint of a file, to check that a model has not changed."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_chunks(processed_dir, dataset, size, source_ids):
    """Load the chunks of some sources; `dataset` is "qa" or "summary_test"."""
    chunks = pd.DataFrame(load_jsonl(processed_dir / f"{dataset}_chunks_{size}.jsonl"))
    return chunks[chunks["source_id"].isin(source_ids)].reset_index(drop=True)


class NeuralModels:
    """The three pretrained or fine-tuned models, loaded only when first needed."""

    def __init__(self, config, m5_revision=None):
        self.config = config
        self.cache = config["paths"]["cache"]
        self.m5_settings = {
            "name": str(config["paths"]["models"] / "m5" / "model"),
            "revision": m5_revision,
            "max_tokens": config["models"]["nli"]["max_tokens"],
        }

    @cached_property
    def embedder(self):
        from src.neural import Embedder  # slow import, skipped when all is cached

        return Embedder(self.config["models"]["embedding"])

    @cached_property
    def nli(self):
        from src.neural import NLIModel

        return NLIModel(self.config["models"]["nli"])

    @cached_property
    def fine_tuned(self):
        from src.neural import NLIModel

        return NLIModel(self.m5_settings)

    def retrieve(self, sentences, chunks, top_k):
        """Return the positions and similarities of the closest chunks."""
        return embed_and_retrieve(
            sentences, chunks, self.config["models"]["embedding"], self.cache,
            lambda: self.embedder, top_k,
        )

    def verify(self, sentences, chunks, top_k):
        """Return the NLI probabilities of the closest chunks (M3)."""
        positions, _ = self.retrieve(sentences, chunks, top_k)
        return verify(sentences, chunks, positions, self.config["models"]["nli"],
                      self.cache, lambda: self.nli)

    def fine_tuned_scores(self, sentences, chunks, top_k):
        """Return 1 - P(entailment) of the fine-tuned model on the joined chunks (M5)."""
        positions, _ = self.retrieve(sentences, chunks, top_k)
        evidence = combine_evidence(chunks["text"].tolist(), positions)
        probabilities = score_pairs(evidence, sentences["text"], self.m5_settings,
                                    self.cache, lambda: self.fine_tuned)
        return 1 - probabilities[:, 0]


class FrozenDetectors:
    """All methods, set up exactly as chosen on validation."""

    def __init__(self, config, frozen):
        self.config, self.frozen = config, frozen
        self.processed = config["paths"]["processed_data"]
        self.models = NeuralModels(config, frozen["M5"]["weights_sha256"])
        self.all_passages = {
            source["source_id"]: get_passages(source)
            for source in load_jsonl(config["paths"]["raw_data"] / "source_info.jsonl")
            if source["task_type"] in ("QA", "Summary")
        }
        self._fit()

    def _fit(self):
        """Retrain the two small classifiers, M1 and M4, on the training split only."""
        table = pd.DataFrame(load_jsonl(self.processed / "qa_sentences.jsonl"))
        train = table[table["split"] == "train"]
        self.m1_features = LexicalFeatures().fit(train, self.all_passages)
        self.m1 = make_classifier(self.frozen["M1"]["c"]).fit(
            self.m1_features.transform(train, self.all_passages), train["label"]
        )
        sample = sample_sources(
            train["source_id"], self.frozen["M4"]["train_sources"], self.config["seed"]
        )
        train = train[train["source_id"].isin(sample)].reset_index(drop=True)
        self.m4_features = LexicalFeatures().fit(train, self.all_passages)
        similarity, probabilities = self._neural_outputs(train, "qa")
        self.m4 = make_classifier(self.frozen["M4"]["c"]).fit(
            self._fusion_table(train, similarity, probabilities), train["label"]
        )

    def _chunks(self, sentences, dataset, method):
        size = self.frozen[method]["chunk_max_words"]
        return load_chunks(self.processed, dataset, size, sentences["source_id"])

    def _neural_outputs(self, sentences, dataset):
        """Return M2's similarities and M3's probabilities."""
        _, similarities = self.models.retrieve(
            sentences, self._chunks(sentences, dataset, "M2"), top_k=1
        )
        probabilities = self.models.verify(
            sentences, self._chunks(sentences, dataset, "M3"), self.frozen["M3"]["top_k"]
        )
        return similarities[:, 0], probabilities

    def _fusion_table(self, sentences, similarity, probabilities):
        """Put M4's features side by side, in a fixed order."""
        features = pd.concat(
            [
                self.m4_features.transform(sentences, self.all_passages),
                nli_features(probabilities, self.frozen["M3"]["top_k"]),
                phrase_features(sentences["text"]),
            ],
            axis=1,
        ).assign(similarity=similarity)
        return features[[c for g in self.frozen["M4"]["groups"] for c in FEATURE_GROUPS[g]]]

    def score_feature_models(self, sentences, dataset):
        """Return the scores of M0 to M4, one column per method."""
        similarity, probabilities = self._neural_outputs(sentences, dataset)
        m3 = nli_scores(probabilities, self.frozen["M3"]["top_k"])[self.frozen["M3"]["score"]]
        lexical = self.m1_features.transform(sentences, self.all_passages)
        fusion = self._fusion_table(sentences, similarity, probabilities)
        return pd.DataFrame(
            {
                "M0": np.zeros(len(sentences)),  # always "supported"
                "M1": self.m1.predict_proba(lexical)[:, 1],
                "M2": 1 - similarity,
                "M3": m3,
                "M4": self.m4.predict_proba(fusion)[:, 1],
            }
        )

    def score(self, sentences, dataset):
        """Return the scores of all methods. `sentences` needs a 0..n-1 index."""
        scores = self.score_feature_models(sentences, dataset)
        scores["M5"] = self.models.fine_tuned_scores(
            sentences, self._chunks(sentences, dataset, "M5"), self.frozen["M5"]["top_k"]
        )
        return scores
