"""Check thresholds and group errors for our reused internal holdout."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _check_indices(*values):
    series = [value for value in values if isinstance(value, pd.Series)]
    if series and any(not value.index.equals(series[0].index) for value in series[1:]):
        raise ValueError("Series inputs must have the same row indices and order")


def _labels(labels):
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Labels must be a nonempty one-dimensional array")
    if pd.isna(values).any() or not np.isin(values, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1, with no missing values")
    return values.astype(int)


def _scores(scores, n):
    values = np.asarray(scores)
    if values.ndim != 1 or len(values) != n or np.iscomplexobj(values):
        raise ValueError("Scores must have one numeric value for every label")
    try:
        values = values.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError("Scores must be numeric") from error
    if not np.isfinite(values).all():
        raise ValueError("Scores must not contain missing or infinite values")
    return values


def _threshold(value):
    if np.ndim(value) != 0:
        raise ValueError("The threshold must be one finite number")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("The threshold must be one finite number") from error
    if not np.isfinite(value):
        raise ValueError("The threshold must be one finite number")
    return value


def _groups(groups, n):
    values = np.asarray(groups, dtype=object)
    if values.ndim != 1 or len(values) != n:
        raise ValueError("Groups must have one value for every label")
    values = pd.Series(values, dtype=object)
    return values.where(values.notna(), "Unknown").to_numpy()


def _metrics(labels, scores, threshold):
    predicted = scores >= threshold
    positive = labels == 1
    tp = int(np.sum(positive & predicted))
    fp = int(np.sum(~positive & predicted))
    fn = int(np.sum(positive & ~predicted))
    tn = int(np.sum(~positive & ~predicted))
    positives = tp + fn
    negatives = tn + fp
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives if positives else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "accuracy": (tp + tn) / len(labels),
        "fpr": fp / negatives if negatives else np.nan,
        "flagged_share": (tp + fp) / len(labels),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def threshold_for_recall(labels, scores, target=0.9) -> float:
    """Find the highest validation cutoff that meets the recall target."""
    _check_indices(labels, scores)
    labels = _labels(labels)
    scores = _scores(scores, len(labels))
    target = _threshold(target)
    if not 0 < target <= 1:
        raise ValueError("Target recall must be greater than 0 and at most 1")
    positive_scores = scores[labels == 1]
    if len(positive_scores) == 0:
        raise ValueError("A recall threshold needs at least one positive label")
    needed = int(np.ceil(target * len(positive_scores)))
    # Avoid rounding an exact count up when decimal targets meet an integer.
    while needed > 1 and (needed - 1) / len(positive_scores) >= target:
        needed -= 1
    while needed / len(positive_scores) < target:
        needed += 1
    return float(np.sort(positive_scores)[-needed])


def operating_points(
    validation_labels,
    validation_scores,
    test_labels,
    test_scores,
    f1_threshold,
    target=0.9,
) -> pd.DataFrame:
    """Compare the default and validation cutoffs on both splits."""
    _check_indices(validation_labels, validation_scores)
    _check_indices(test_labels, test_scores)
    val_y = _labels(validation_labels)
    val_scores = _scores(validation_scores, len(val_y))
    test_y = _labels(test_labels)
    test_scores = _scores(test_scores, len(test_y))
    f1_threshold = _threshold(f1_threshold)
    recall_threshold = threshold_for_recall(val_y, val_scores, target)
    rules = [
        ("Default", 0.5),
        ("Best validation F1", f1_threshold),
        (f"{float(target) * 100:g}% validation recall", recall_threshold),
    ]
    rows = []
    for split, labels, scores in [
        ("validation", val_y, val_scores),
        ("test", test_y, test_scores),
    ]:
        for rule, threshold in rules:
            rows.append({
                "split": split,
                "rule": rule,
                "threshold": threshold,
                **_metrics(labels, scores, threshold),
            })
    return pd.DataFrame(rows)


def subgroup_errors(labels, scores, groups, threshold) -> pd.DataFrame:
    """Show error rates with their positive and negative group counts."""
    _check_indices(labels, scores, groups)
    labels = _labels(labels)
    scores = _scores(scores, len(labels))
    threshold = _threshold(threshold)
    data = pd.DataFrame({
        "group": _groups(groups, len(labels)),
        "label": labels,
        "score": scores,
    })
    rows = []
    for group, part in data.groupby("group", sort=False, observed=True):
        result = _metrics(part.label.to_numpy(), part.score.to_numpy(), threshold)
        positives = int(part.label.sum())
        rows.append({
            "group": group,
            "n": len(part),
            "positives": positives,
            "negatives": len(part) - positives,
            **result,
            "false_negative_rate": result["fn"] / positives if positives else np.nan,
        })
    return pd.DataFrame(rows)


def age_probability_summary(labels, groups, model_scores: Mapping) -> pd.DataFrame:
    """Compare actual fractions and mean model probabilities in each group."""
    if not isinstance(model_scores, Mapping) or not model_scores:
        raise ValueError("Provide a nonempty mapping of model names to probabilities")
    reserved = {"group", "n", "positives", "observed_rate", "label"}
    if any(not isinstance(name, str) or not name or name in reserved for name in model_scores):
        raise ValueError("Model names must be nonempty strings distinct from summary columns")
    _check_indices(labels, groups, *model_scores.values())
    labels = _labels(labels)
    data = pd.DataFrame({"group": _groups(groups, len(labels)), "label": labels})
    for name, values in model_scores.items():
        values = _scores(values, len(labels))
        if ((values < 0) | (values > 1)).any():
            raise ValueError("Mean probability summaries require scores between 0 and 1")
        data[name] = values
    grouped = data.groupby("group", sort=False, observed=True)
    summary = grouped["label"].agg(n="size", positives="sum", observed_rate="mean")
    means = grouped[list(model_scores)].mean()
    return summary.join(means).reset_index()
