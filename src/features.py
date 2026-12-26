"""Lexical features for the baseline (M1): how much wording is shared?"""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

WORD = re.compile(r"\d+(?:[.,]\d+)*|\w+")
# Text that is not a claim about the source: list numbers and passage citations.
LIST_NUMBER = re.compile(r"^[\s*•-]*\d{1,2}[.)]\s+")
CITATION = re.compile(r"\bpassages?\s+\d+(?:\s*(?:,|and|&)\s*\d+)*", re.IGNORECASE)

# Phrases about the answer itself, chosen from frequent phrases in training
# answers. Such sentences are rarely labelled unsupported.
MENTIONS_PASSAGES = re.compile(
    r"\b(?:given|provided|these|the) (?:passages?|text|context)\b", re.IGNORECASE
)
ANNOUNCES_ANSWER = re.compile(
    r"^\W*(?:sure|certainly|here(?:'s|\u2019s| is| are))\b|\bunable to answer\b"
    r"|\banswer (?:to )?(?:the|your|this) question\b|\bhope (?:this|that) helps\b"
    r"|\blet me know if\b|:\s*$",
    re.IGNORECASE,
)

LEXICAL_FEATURES = [
    "tfidf_best_passage",
    "tfidf_whole_source",
    "word_overlap",
    "bigram_overlap",
    "number_overlap",
    "missing_words",
]


def clean_sentence(text):
    """Remove list numbers and citations, which never appear in the source."""
    return CITATION.sub(" ", LIST_NUMBER.sub("", text)).strip()


def tokenize(text):
    """Return the lower-case words and numbers of a text."""
    return WORD.findall(text.lower())


def share_found(items, source_items):
    """Return the share of items that also occur in the source.

    With nothing to check (as in "Sure!"), nothing is missing, so return 1.
    """
    return sum(item in source_items for item in items) / len(items) if items else 1.0


def overlap_features(sentence, source_words, source_bigrams):
    """Compare the words, word pairs and numbers of a sentence with the source."""
    words = tokenize(sentence)
    # Words such as "the" appear everywhere and say nothing about support.
    content = {word for word in words if word not in ENGLISH_STOP_WORDS}
    numbers = {word for word in words if word[0].isdigit()}
    return {
        "word_overlap": share_found(content, source_words),
        "bigram_overlap": share_found(set(zip(words, words[1:])), source_bigrams),
        "number_overlap": share_found(numbers, source_words),
        "missing_words": float(np.log1p(len(content - source_words))),
    }


def phrase_features(texts):
    """Flag sentences that talk about the answer or the passages (1 or 0)."""
    texts = [clean_sentence(text) for text in texts]
    return pd.DataFrame(
        {
            "mentions_passages": [float(bool(MENTIONS_PASSAGES.search(t))) for t in texts],
            "announces_answer": [float(bool(ANNOUNCES_ANSWER.search(t))) for t in texts],
        }
    )


class LexicalFeatures:
    """Turn sentences into word-overlap and TF-IDF similarity features.

    TF-IDF gives a high weight to words that are frequent in one text but rare
    elsewhere. Its vocabulary and weights are learnt from training text only.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                                          stop_words=None, sublinear_tf=True)

    def fit(self, sentences, passages):
        """Learn the TF-IDF weights from the training sentences and passages."""
        training_ids = sentences["source_id"].unique()
        texts = [passage for i in training_ids for passage in passages[i]]
        self.vectorizer.fit(texts + [clean_sentence(text) for text in sentences["text"]])
        return self

    def transform(self, sentences, passages):
        """Return one row of features per sentence, in the same order."""
        parts = []
        for source_id, group in sentences.groupby("source_id", sort=False):
            source = passages[source_id]
            texts = [clean_sentence(text) for text in group["text"]]
            # TF-IDF rows have length 1, so a dot product is a cosine similarity.
            matrix = self.vectorizer.transform(texts)
            by_passage = matrix @ self.vectorizer.transform(source).T
            by_source = matrix @ self.vectorizer.transform([" ".join(source)]).T

            passage_words = [tokenize(passage) for passage in source]
            source_words = {word for words in passage_words for word in words}
            source_bigrams = {pair for words in passage_words for pair in zip(words, words[1:])}
            features = pd.DataFrame(
                [overlap_features(text, source_words, source_bigrams) for text in texts],
                index=group.index,
            )
            features["tfidf_best_passage"] = by_passage.toarray().max(axis=1)
            features["tfidf_whole_source"] = by_source.toarray().ravel()
            parts.append(features)
        return pd.concat(parts).loc[sentences.index, LEXICAL_FEATURES]
