"""Helpers for the error analysis: metrics per group and hand-made categories."""

import pandas as pd


def group_metrics(table, group):
    """Return M5's results for each value of a column, such as the generating LLM.

    `table` needs `label` and `prediction` (1 = unsupported). A rate with nothing
    to divide by is None. The false-alarm rate is the share of supported sentences
    that were flagged.
    """

    def rate(part, whole):
        return float(part / whole) if whole else None

    report = {}
    for name, rows in table.groupby(group):
        positive, flagged = rows["label"] == 1, rows["prediction"] == 1
        found = int((positive & flagged).sum())
        false_alarms = int((~positive & flagged).sum())
        report[name] = {
            "total": len(rows),
            "unsupported": int(positive.sum()),
            "found": found,
            "false_alarms": false_alarms,
            "precision": rate(found, found + false_alarms),
            "recall": rate(found, positive.sum()),
            "false_alarm_rate": rate(false_alarms, (~positive).sum()),
        }
    return report


def load_annotations(path, expected_ids):
    """Load hand-made categories, checking that they cover exactly these sentences."""
    annotations = pd.read_csv(path, dtype=str)
    ids = annotations["sentence_id"]
    if ids.duplicated().any() or set(ids) != set(expected_ids):
        raise ValueError(f"{path.name} does not match the sentences to categorise")
    return annotations
