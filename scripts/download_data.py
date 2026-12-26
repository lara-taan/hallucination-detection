"""Download the RAGTruth dataset and verify that every file is intact.

Dataset
-------
Source:   https://github.com/ParticleMedia/RAGTruth
Paper:    Niu et al., "RAGTruth: A Hallucination Corpus for Developing
          Trustworthy Retrieval-Augmented Language Models", ACL 2024
Language: English
Task:     detecting hallucinated spans in LLM answers based on source documents
Records:  17,790 responses over 2,965 sources (checked by scripts/check_data.py)
Labels:   human-annotated character spans, each with a hallucination type
Licence:  MIT (data/raw/LICENSE, downloaded with the data). The QA passages come from
          MS MARCO, which is intended for non-commercial research only

Run from the project root:  python -m scripts.download_data
"""

import hashlib
import urllib.request
from pathlib import PurePosixPath

from src.config import load_config


def git_sha1(content):
    """Return the checksum Git gives a file: SHA-1 of a short header + content."""
    header = f"blob {len(content)}\0".encode()
    return hashlib.sha1(header + content).hexdigest()


def main():
    config = load_config()
    dataset = config["dataset"]
    raw_dir = config["paths"]["raw_data"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    for remote_path, expected in dataset["files"].items():
        target = raw_dir / PurePosixPath(remote_path).name
        if target.exists() and git_sha1(target.read_bytes()) == expected:
            print(f"{target.name}: already downloaded and verified")
            continue

        url = f"{dataset['base_url']}/{dataset['commit']}/{remote_path}"
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()

        # Verify before saving, so a damaged file never reaches data/raw.
        if git_sha1(content) != expected:
            raise ValueError(f"Checksum mismatch for {url}")
        target.write_bytes(content)
        print(f"{target.name}: downloaded and verified ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
