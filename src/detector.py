"""Check any answer against any document with the final detector (M5)."""

import warnings
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from src.confidence import PlattCalibrator, best_evidence
from src.data import chunk_source
from src.pipeline import NeuralModels, file_sha256
from src.text import split_sentences


MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


def find_weights(config):
    """Return the path of M5's weights, downloading the published model if needed.

    A model that is already in the folder, such as a retrained one, is never replaced.
    """
    folder = config["paths"]["models"] / "m5" / "model"
    if not all((folder / name).exists() for name in MODEL_FILES):
        if (folder / "model.safetensors").exists():
            raise FileNotFoundError(f"Some model files are missing in {folder}")
        published = config["models"]["fine_tuned"]
        print(f"Downloading the fine-tuned model (292 MB) from {published['name']}...")
        snapshot_download(
            published["name"], revision=published["revision"], local_dir=folder,
            allow_patterns=list(MODEL_FILES),
        )
    return folder / "model.safetensors"


class Detector:
    """M5 with its frozen thresholds, calibrated probabilities and evidence.

    It runs the same steps as the test experiments, on new text instead of RAGTruth.
    """

    def __init__(self, config, frozen, confidence):
        self.settings = frozen["M5"]
        fingerprint = file_sha256(find_weights(config))
        if fingerprint != self.settings["weights_sha256"]:
            # A retrained model works too, but the thresholds were chosen for the original.
            warnings.warn("Not the model used in the experiments: results may differ.")
        self.models = NeuralModels(config, fingerprint)
        self.calibrator = PlattCalibrator(
            confidence["methods"]["M5"]["slope"], confidence["methods"]["M5"]["intercept"]
        )

    def analyse(self, document, answer):
        """Return one row per answer sentence, and a verdict on the whole answer.

        Columns: `start` and `end` (position in the answer), `text`, `unsupported`,
        `probability` (calibrated) and `evidence` (the source chunk to check first).
        """
        source = {"source_id": "document", "source_info": {"passages": document}}
        chunks = pd.DataFrame(chunk_source(source, self.settings["chunk_max_words"]))
        sentences = pd.DataFrame(split_sentences(answer), columns=["start", "end"])
        if chunks.empty or sentences.empty:
            raise ValueError("Both the document and the answer need some text.")
        sentences["text"] = [answer[s:e] for s, e in zip(sentences["start"], sentences["end"])]
        sentences["source_id"] = "document"

        top_k = self.settings["top_k"]
        # The experiments keep their results on disk. Here the folder is temporary, so
        # that nothing computed from the user's text stays on the computer.
        with TemporaryDirectory() as folder:
            self.models.cache = type(self.models.config["paths"]["cache"])(folder)
            positions, _ = self.models.retrieve(sentences, chunks, top_k)
            scores = self.models.fine_tuned_scores(sentences, chunks, top_k)
            support = self.models.verify(sentences, chunks, top_k)[:, :, 0]

        thresholds = self.settings["thresholds"]
        best = best_evidence(positions, support)
        table = sentences.drop(columns="source_id").assign(
            unsupported=scores >= thresholds["sentence"],
            probability=self.calibrator.transform(scores),
            evidence=chunks["text"].to_numpy()[positions[np.arange(len(sentences)), best]],
        )
        return table, bool(scores.max() >= thresholds["answer"])
