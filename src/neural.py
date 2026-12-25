"""The two pretrained models: sentence embeddings (M2) and NLI (M3), on CPU."""

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class Embedder:
    """Turn texts into vectors, so that similar meanings get similar vectors."""

    def __init__(self, settings):
        self.model = SentenceTransformer(
            settings["name"], revision=settings["revision"], device="cpu"
        )
        self.model.max_seq_length = settings["max_tokens"]

    def encode(self, texts, batch_size=32):
        """Return one vector of length 1 per text.

        With length-1 vectors, a dot product is directly the cosine similarity.
        """
        return self.model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=False,
        )


class NLIModel:
    """Judge whether a premise entails, contradicts or is neutral to a hypothesis."""

    def __init__(self, settings):
        source = {
            "pretrained_model_name_or_path": settings["name"],
            "revision": settings["revision"],
        }
        self.tokenizer = AutoTokenizer.from_pretrained(**source)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            **source, dtype=torch.float32
        ).eval()
        self.max_tokens = settings["max_tokens"]
        # The order of the outputs differs between models: read it, never assume it.
        id2label = self.model.config.id2label
        self.labels = [id2label[i].lower() for i in range(len(id2label))]
        if set(self.labels) != {"entailment", "neutral", "contradiction"}:
            raise ValueError(f"Unexpected NLI labels: {self.labels}")

    @torch.inference_mode()
    def predict(self, premises, hypotheses, batch_size=16):
        """Return a table of probabilities, one row per (premise, hypothesis)."""
        lengths = [len(p) + len(h) for p, h in zip(premises, hypotheses, strict=True)]
        # Batch texts of similar length together, to waste less time on padding.
        order = np.argsort(lengths, kind="stable")
        probabilities = np.zeros((len(order), len(self.labels)), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = self.tokenizer(
                [premises[i] for i in rows], [hypotheses[i] for i in rows],
                padding=True, truncation=True, max_length=self.max_tokens,
                return_tensors="pt",
            )
            probabilities[rows] = self.model(**batch).logits.softmax(dim=1).numpy()
        return pd.DataFrame(probabilities, columns=self.labels)
