"""Check that every result quoted in the README matches the files in results/."""

import json
import re

import pytest

from src.config import PROJECT_ROOT

README = PROJECT_ROOT / "README.md"
METHODS = ("M0", "M1", "M2", "M3", "M4", "M5")


def load(name):
    return json.loads((PROJECT_ROOT / "results" / name).read_text(encoding="utf-8"))


def with_interval(scores, metric):
    low, high = scores["ci95"][metric] if "ci95" in scores else (0, 0)
    interval = f" ({low:.2f}–{high:.2f})" if "ci95" in scores else ""
    return f"{scores[metric]:.3f}{interval}"


def main_table():
    """Test results: one row of cells per method."""
    rows = {}
    for name, scores in load("test_results.json")["methods"].items():
        s, a = scores["sentence"], scores["answer"]
        rows[name] = [
            f"{s['precision']:.3f}", f"{s['recall']:.3f}", with_interval(s, "f1"),
            f"{s['pr_auc']:.3f}", f"{s['auroc']:.3f}",
            with_interval(a, "f1"), f"{a['auroc']:.3f}",
        ]
    return rows


def confusion_table(level):
    """Correct and wrong verdicts on the test set, with the two overall metrics."""
    return {
        name: [f"{scores[level]['confusion_matrix'][cell]:,}" for cell in ("tp", "fn", "fp", "tn")]
        + [f"{scores[level]['accuracy']:.3f}", f"{scores[level]['macro_f1']:.3f}"]
        for name, scores in load("test_results.json")["methods"].items()
    }


def generalisation_table():
    """QA against Summary, for the trained and pretrained methods."""
    qa, summary = load("test_results.json")["methods"], load("generalisation.json")
    rows = {}
    for name in METHODS[1:]:
        new, change = summary["methods"][name], summary["auroc_change_from_qa"][name]["sentence"]
        low, high = change["ci95"]
        rows[name] = [
            f"{qa[name]['sentence']['auroc']:.3f}", f"{new['sentence']['auroc']:.3f}",
            f"{change['difference']:.3f} ({low:.3f} to {high:.3f})".replace("-", "−"),
            f"{qa[name]['sentence']['f1']:.3f}", f"{new['sentence']['f1']:.3f}",
        ]
    return rows


def facts():
    """Sentences and table rows that must appear in the README, built from the results."""
    test, frozen = load("test_results.json"), load("frozen_choices.json")
    errors, confidence = load("error_analysis.json"), load("confidence.json")
    fusion, tuned = load("fusion_validation.json"), load("finetuned_validation.json")
    summary, data = load("generalisation.json"), load("preprocessing.json")
    checked, tokens = load("data_check.json"), load("token_lengths.json")
    m = {name: scores["sentence"] for name, scores in test["methods"].items()}
    cm, by_type = m["M5"]["confusion_matrix"], errors["sentences_by_type"]
    alerts, unsupported = cm["tp"] + cm["fp"], cm["tp"] + cm["fn"]
    train, ece = data["qa"]["splits"]["train"], confidence["methods"]["M5"]
    yield f"{test['sentences']:,} sentences from {test['answers']} answers"
    # The key results at the top: M5, then the baseline.
    yield (f"| {m['M5']['f1']:.3f} | {m['M5']['auroc']:.3f} | {train['sentences']:,} sentences | "
           f"{ece['before']['ece']:.3f} → {ece['after']['ece']:.3f} |")
    yield (f"| Word-overlap baseline: {m['M1']['f1']:.3f} | "
           f"Word-overlap baseline: {m['M1']['auroc']:.3f} | from {train['sources']} questions |")
    yield (f"finds {cm['tp']} of the {unsupported} unsupported sentences, and "
           f"{cm['tp'] / alerts:.0%} of its {alerts} alerts are right")
    yield f"from {m['M3']['pr_auc']:.3f} to {m['M5']['pr_auc']:.3f}"
    yield f"M0 has an accuracy of {m['M0']['accuracy']:.3f}, against {m['M5']['accuracy']:.3f}"
    gain = test["comparisons"]["M5_minus_M4"]["sentence"]["pr_auc"]
    yield (f"{gain['difference']:.3f} above M4 (95% interval {gain['ci95'][0]:.3f} to "
           f"{gain['ci95'][1]:.3f})")
    validation = tuned["M5"]["sentence"]
    yield f"from {validation['f1']:.3f} on validation to {m['M5']['f1']:.3f} on test"

    added, conflict = by_type["Evident Baseless Info"], by_type["Evident Conflict"]
    yield f"{added['recall']:.0%} of evident additions"
    yield f"{conflict['found']} of {conflict['unsupported']} evident contradictions"
    yield (f"missed {errors['missed']} unsupported sentences and raised "
           f"{errors['false_alarms']} false alarms")
    for group in errors["sampled_categories"].values():
        for category, count in group.items():
            yield f"| `{category}` | {count} |"

    m5 = confidence["methods"]["M5"]
    yield f"{m5['before']['ece']:.3f} to {m5['after']['ece']:.3f}"
    yield f"{m5['before']['brier']:.3f} to {m5['after']['brier']:.3f}"
    review = {row["reviewed_share"]: row for row in m5["human_review"]}
    yield (f"from {review[0]['error_rate_of_rest']:.1%} to "
           f"{review[0.1]['error_rate_of_rest']:.1%}")
    yield f"{review[0.2]['missed_seen']} of the {errors['missed']} missed"

    for name, label in (("M4 (all groups)", "Nothing (full M4)"), ("without lexical", "Word overlap"),
                        ("without phrases", "Phrase flags"), ("without nli", "NLI"),
                        ("without embedding", "Embeddings")):
        yield f"| {label} | {fusion['variants'][name]['sentence']['pr_auc']:.3f} |"
    tried = {(s["chunk_max_words"], s["top_k"]): s["sentence_pr_auc"]
             for s in load("nli_validation.json")["settings_tried"]
             if s["score"] == "not_supported"}
    for size in (50, 120):
        yield f"| {size} words | " + " | ".join(f"{tried[size, k]:.3f}" for k in (1, 3, 5)) + " |"
    for rate, history in tuned["training"]["histories"].items():
        best = max(history, key=lambda step: step["pr_auc"])
        yield f"| {float(rate):.5f} | {best['pr_auc']:.3f} | {best['epoch']:.0f} |"

    generalised = summary["methods"]["M5"]["sentence"]["confusion_matrix"]
    on_summaries = summary["methods"]["M5"]["sentence"]
    yield f"AUROC falls from {m['M5']['auroc']:.3f} to {on_summaries['auroc']:.3f}"
    yield f"M5's F1 falls to {on_summaries['f1']:.3f}"
    yield (f"{generalised['tp']} of {generalised['tp'] + generalised['fn']} unsupported "
           "summary sentences")
    calibrated = summary["m5_calibrated"]
    yield (f"average risk of {calibrated['mean_probability']:.1%}, but the real rate is "
           f"{summary['unsupported_sentence_rate']:.1%}")

    for label, split in (("Train", "train"), ("Validation", "validation"), ("Test", "test")):
        row = data["qa"]["splits"][split]
        yield (f"| QA {label.lower()} | {row['sources']} | {row['responses']:,} | "
               f"{row['sentences']:,} | {row['hallucinated_response_rate']:.1%} | "
               f"{row['unsupported_sentence_rate']:.1%} |")
    row = data["summary"]["splits"]["test"]
    yield (f"| Summary test | {row['sources']} | {row['responses']:,} | {row['sentences']:,} | "
           f"{row['hallucinated_response_rate']:.1%} | {row['unsupported_sentence_rate']:.1%} |")
    yield f"{checked['checks']['total responses']['found']:,} answers"
    yield f"{checked['checks']['total sources']['found']:,} sources"
    qa = checked["tasks"]["QA"]
    yield f"QA part has {qa['responses']:,} answers to {qa['sources']} questions"
    removed = data["quality_removed"]["qa_official_splits"]
    yield f"{sum(sum(counts.values()) for counts in removed.values())} refused or cut-off answers"
    yield f"{len(data['near_duplicates']['train_sources_removed'])} training questions"
    implicit = sum(s["sentences_only_implicit_true"] for s in data["qa"]["splits"].values())
    positive = sum(s["unsupported_sentences"] for s in data["qa"]["splits"].values())
    yield f"{implicit} of the {positive:,} unsupported QA sentences"
    yield f"longest chunk has {tokens['embedding']['chunks_120_words']['max']} tokens"
    yield f"{load('timing.json')['nli']['chunks_120_words']['pairs_per_second']} pairs per second"
    yield f"`{frozen['M5']['weights_sha256']}`"


def readme_text():
    """The README on one line per paragraph or table row, without bold marks."""
    text = README.read_text(encoding="utf-8").replace("**", "")
    return re.sub(r"(?<!\n)\n(?![\n|]) *", " ", text)


def table_rows(heading):
    """Return the cells of each method's row in the first table after a heading."""
    lines = README.read_text(encoding="utf-8").split(heading, 1)[1].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    rows = {}
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.replace("**", "").strip("|").split("|")]
        if cells[0][:2] in METHODS:
            rows[cells[0][:2]] = cells[1:]
    return rows


@pytest.mark.parametrize("heading, expected", [
    ("## Model comparison", main_table),
    ("**Sentences:**", lambda: confusion_table("sentence")),
    ("**Whole answers:**", lambda: confusion_table("answer")),
    ("### Does it work on another task?", generalisation_table),
])
def test_tables_match_the_results(heading, expected):
    assert table_rows(heading) == expected()


@pytest.mark.parametrize("fact", list(facts()))
def test_numbers_match_the_results(fact):
    assert fact in readme_text()


def test_section_links_match_a_heading():
    """GitHub turns "## How it works" into the anchor #how-it-works."""
    text = README.read_text(encoding="utf-8")
    headings = re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", text, flags=re.S), flags=re.M)
    anchors = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
    links = re.findall(r"\]\(#([^)]+)\)", text)
    assert links and set(links) <= anchors


def test_local_links_and_images_exist():
    text = README.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    local = [link.split("#")[0] for link in links if not re.match(r"https?:|#", link)]
    assert local and [link for link in local if not (PROJECT_ROOT / link).exists()] == []
