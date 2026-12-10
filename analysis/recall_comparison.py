"""Compare models at the same observed recall."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def precision_at_shared_recall(labels, model_scores: Mapping, target=0.90) -> pd.DataFrame:
    """Compare precision at the lowest shared recall that meets the target."""
    actual = np.asarray(labels)
    if actual.ndim != 1 or not np.isin(actual, [0, 1]).all():
        raise ValueError("Labels must be a one-dimensional array of 0s and 1s")
    positive = actual == 1
    positive_count = int(positive.sum())
    if positive_count == 0 or not 0 < target <= 1:
        raise ValueError("Provide positive labels and a recall target in (0, 1]")
    if len(model_scores) < 2:
        raise ValueError("Provide prediction scores from at least two models")

    thresholds = {}
    shared_counts = np.arange(1, positive_count + 1)
    for name, values in model_scores.items():
        if isinstance(labels, pd.Series) and isinstance(values, pd.Series) and not labels.index.equals(values.index):
            raise ValueError(f"Scores for {name} must have the same index as the labels")
        scores = np.asarray(values, dtype=float)
        if scores.shape != actual.shape or not np.isfinite(scores).all():
            raise ValueError(f"Provide one finite score per label for {name}")

        order = np.argsort(-scores)
        sorted_scores = scores[order]
        # Evaluate only at the end of a tie, so equal scores stay together.
        ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
        true_positives = np.cumsum(positive[order])[ends]
        counts, first_at_count = np.unique(true_positives, return_index=True)
        # The first cutoff for a count flags the fewest rows at that recall.
        best_ends = ends[first_at_count]
        thresholds[name] = pd.DataFrame({
            "cutoff": sorted_scores[best_ends], "fp": best_ends + 1 - counts,
        }, index=counts)
        shared_counts = np.intersect1d(shared_counts, counts)

    # All models can reach full recall by including every score.
    tp = int(shared_counts[shared_counts / positive_count >= target][0])
    rows = []
    for name, points in thresholds.items():
        cutoff, fp = float(points.at[tp, "cutoff"]), int(points.at[tp, "fp"])
        rows.append({"model": name, "cutoff": cutoff, "recall": tp / positive_count,
                     "precision": tp / (tp + fp), "tp": tp, "fp": fp})
    return pd.DataFrame(rows)
