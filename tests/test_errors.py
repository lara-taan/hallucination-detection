import pandas as pd
import pytest

from src.errors import group_metrics, load_annotations


def test_group_metrics_counts_each_group_separately():
    table = pd.DataFrame(
        {
            "model": ["a", "a", "a", "a", "b"],
            "label": [1, 1, 0, 0, 0],
            "prediction": [1, 0, 1, 0, 0],
        }
    )
    report = group_metrics(table, "model")
    assert report["a"]["found"] == 1 and report["a"]["false_alarms"] == 1
    assert report["a"]["precision"] == report["a"]["recall"] == 0.5
    assert report["a"]["false_alarm_rate"] == 0.5
    # Nothing to find and nothing flagged: these rates do not exist.
    assert report["b"]["recall"] is None and report["b"]["precision"] is None


def test_annotations_must_match_the_sampled_sentences(tmp_path):
    path = tmp_path / "categories.csv"
    path.write_text("sentence_id,category\n1_0,paraphrase\n", encoding="utf-8")
    assert load_annotations(path, ["1_0"])["category"].tolist() == ["paraphrase"]
    with pytest.raises(ValueError):
        load_annotations(path, ["1_0", "2_0"])
