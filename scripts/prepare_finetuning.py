"""Pack the train and validation sentences with their evidence, to fine-tune M5.

The result is one small zip file, to upload to the Colab notebook
(notebooks/finetune_colab.ipynb). It holds the same splits and labels as the
other methods, plus the settings from config.yaml. The test split is left out.

Embedding all training sentences takes several minutes the first time.

Run from the project root, after preprocess:  python -m scripts.prepare_finetuning
"""

import json
import zipfile
from functools import cache

import pandas as pd

from src.config import load_config
from src.data import load_jsonl
from src.features import clean_sentence
from src.retrieval import embed_and_retrieve
from src.verification import combine_evidence

COLUMNS = ["sentence_id", "source_id", "evidence", "sentence", "label"]


def main():
    config = load_config()
    paths, m5 = config["paths"], config["m5"]
    table = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    all_chunks = pd.DataFrame(
        load_jsonl(paths["processed_data"] / f"qa_chunks_{m5['chunk_max_words']}.jsonl")
    )

    @cache
    def make_embedder():
        from src.neural import Embedder  # slow import, skipped when all is cached

        return Embedder(config["models"]["embedding"])

    path = paths["processed_data"] / "m5_colab.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "settings.json",
            json.dumps({"seed": config["seed"], "model": config["models"]["nli"], **m5}, indent=2),
        )
        for split in ("train", "validation"):
            sentences = table[table["split"] == split].reset_index(drop=True)
            chunks = all_chunks[all_chunks["source_id"].isin(sentences["source_id"])]
            chunks = chunks.reset_index(drop=True)
            positions, _ = embed_and_retrieve(
                sentences, chunks, config["models"]["embedding"], paths["cache"],
                make_embedder, m5["top_k"],
            )
            sentences["evidence"] = combine_evidence(chunks["text"].tolist(), positions)
            sentences["sentence"] = [clean_sentence(text) for text in sentences["text"]]
            archive.writestr(
                f"{split}.jsonl",
                sentences[COLUMNS].to_json(orient="records", lines=True, force_ascii=False),
            )
            print(f"{split}: {len(sentences)} sentences, {sentences['label'].mean():.2%} unsupported")
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
