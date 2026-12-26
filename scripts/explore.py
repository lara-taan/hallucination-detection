"""Explore the processed QA data: class balance, lengths, LLMs and label types.

Everything except the split overview uses train and validation only, so that no
modelling idea comes from looking at the test set.

Writes results/exploration.json and four figures to results/figures.

Run from the project root:  python -m scripts.explore
"""

import json

import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config
from src.data import get_passages, load_jsonl
from src.plots import (
    BLUE, ORANGE, histogram, horizontal_bars, save_figure, set_style,
)

SPLITS = ["train", "validation", "test"]


def load_tables(paths):
    """Return the QA answers and sentences as tables with a few extra columns."""
    answers = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_responses.jsonl"))
    sentences = pd.DataFrame(load_jsonl(paths["processed_data"] / "qa_sentences.jsonl"))
    answers["hallucinated"] = answers["labels"].str.len() > 0
    answers["words"] = answers["response"].str.split().str.len()
    answers["sentences"] = answers["id"].map(sentences.groupby("response_id").size())
    sentences["words"] = sentences["text"].str.split().str.len()
    return answers, sentences


def load_passage_lengths(paths, source_ids):
    """Return the length in words of every passage of the given sources."""
    sources = load_jsonl(paths["raw_data"] / "source_info.jsonl")
    return pd.Series(
        [
            len(passage.split())
            for source in sources
            if source["source_id"] in source_ids
            for passage in get_passages(source)
        ]
    )


def class_balance(answers, sentences):
    """Percentage of positive answers and sentences in each split."""
    return pd.DataFrame(
        {
            "answers": len_by(answers, "split"),
            "hallucinated_answers_pct": 100 * answers.groupby("split")["hallucinated"].mean(),
            "sentences": len_by(sentences, "split"),
            "unsupported_sentences_pct": 100 * sentences.groupby("split")["label"].mean(),
        }
    ).loc[SPLITS]


def len_by(table, column):
    """Count rows per value of a column."""
    return table.groupby(column).size()


def per_model(answers, sentences):
    """Hallucination rates and typical answer size for each generating LLM."""
    by_model = answers.groupby("model")
    return pd.DataFrame(
        {
            "answers": by_model.size(),
            "hallucinated_answers_pct": 100 * by_model["hallucinated"].mean(),
            "unsupported_sentences_pct": 100 * sentences.groupby("model")["label"].mean(),
            "median_words": by_model["words"].median(),
            "median_sentences": by_model["sentences"].median(),
        }
    ).sort_values("hallucinated_answers_pct", ascending=False)


def rate_by_length(answers):
    """Hallucination rate in four equal-sized groups, from short to long answers."""
    quartile = pd.qcut(answers["words"], 4, labels=["shortest", "short", "long", "longest"])
    groups = answers.groupby(quartile, observed=True)
    return pd.DataFrame(
        {
            "min_words": groups["words"].min(),
            "max_words": groups["words"].max(),
            "answers": groups.size(),
            "hallucinated_answers_pct": 100 * groups["hallucinated"].mean(),
        }
    )


def label_types(answers):
    """Count annotated spans by type, separating those that are true in reality."""
    spans = pd.DataFrame([span for spans in answers["labels"] for span in spans])
    table = pd.crosstab(spans["label_type"], spans["implicit_true"])
    table = table.rename(columns={False: "not_known_true", True: "implicit_true"})
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def plot_class_balance(balance):
    """Show how rare hallucinated answers and unsupported sentences are, per split."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 2), layout="constrained")
    names = [name.capitalize() for name in balance.index]
    horizontal_bars(
        axes[0], names, balance["hallucinated_answers_pct"],
        "Answers with at least one hallucination",
    )
    horizontal_bars(
        axes[1], names, balance["unsupported_sentences_pct"], "Unsupported sentences"
    )
    return figure


def plot_lengths(answers, sentences, passage_lengths):
    """Show how long passages, answers and sentences are, in words."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    histogram(axes[0], passage_lengths, range(0, 221, 10), "Source passages", "words")
    histogram(axes[1], answers["words"], range(0, 401, 20), "Answers", "words")
    histogram(axes[2], sentences["words"], range(0, 92, 3), "Answer sentences", "words")
    axes[0].set_ylabel("count")
    return figure


def plot_per_model(models):
    """Compare the hallucination rates of the LLMs that wrote the answers."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained", sharey=True)
    horizontal_bars(
        axes[0], models.index, models["hallucinated_answers_pct"],
        "Answers with at least one hallucination",
    )
    horizontal_bars(
        axes[1], models.index, models["unsupported_sentences_pct"], "Unsupported sentences"
    )
    # Both panels share one name axis, and each call flips it: flip it back.
    axes[1].invert_yaxis()
    return figure


def plot_label_types(types):
    """Count the marked spans of each type, and those that are true in reality."""
    figure, ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
    style = {"height": 0.5, "edgecolor": "white", "linewidth": 1.5}
    ax.barh(types.index, types["not_known_true"], color=BLUE, label="Other spans", **style)
    bars = ax.barh(
        types.index, types["implicit_true"], left=types["not_known_true"],
        color=ORANGE, label="True in reality, but not in the source", **style,
    )
    ax.bar_label(bars, [f"{total:,}" for total in types["total"]], padding=4)
    ax.invert_yaxis()
    ax.set_title("Annotated spans by hallucination type", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0.2, handlelength=1)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    return figure


def main():
    paths = load_config()["paths"]
    set_style()
    answers, sentences = load_tables(paths)
    balance = class_balance(answers, sentences)

    # From here on, the test split is left out.
    answers = answers[answers["split"] != "test"]
    sentences = sentences[sentences["split"] != "test"]
    passage_lengths = load_passage_lengths(paths, set(answers["source_id"]))
    models = per_model(answers, sentences)
    types = label_types(answers)

    figures = {
        "class_balance": plot_class_balance(balance),
        "length_distributions": plot_lengths(answers, sentences, passage_lengths),
        "hallucination_rate_per_llm": plot_per_model(models),
        "label_types": plot_label_types(types),
    }
    for name, figure in figures.items():
        save_figure(figure, paths["results"] / "figures" / f"{name}.png")

    lengths = {
        "passages": passage_lengths,
        "answers": answers["words"],
        "sentences": sentences["words"],
        "supported_sentences": sentences.loc[sentences["label"] == 0, "words"],
        "unsupported_sentences": sentences.loc[sentences["label"] == 1, "words"],
    }
    report = {
        "class_balance": balance.round(2).to_dict("index"),
        "train_and_validation_only": {
            "length_in_words": {
                name: values.describe(percentiles=[0.5, 0.95]).round(1).to_dict()
                for name, values in lengths.items()
            },
            "rate_by_answer_length": rate_by_length(answers).round(2).to_dict("index"),
            "per_llm": models.round(2).to_dict("index"),
            "label_types": types.to_dict("index"),
        },
    }
    text = json.dumps(report, indent=2)
    (paths["results"] / "exploration.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
