"""Plot held-out model diagnostics without fitting models or writing files."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from analysis.prepare_data import AGE_ORDER


_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def _require(table, columns):
    missing = sorted(set(columns) - set(table.columns))
    if missing:
        raise ValueError(f"Plot table is missing columns: {missing}")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8dde2", linewidth=0.7, alpha=0.7)


def _finish(fig, note):
    fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=8.5, color="#505a63")
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    return fig


def _ordered_groups(table):
    out = table.copy()
    out["group"] = out["group"].fillna("Unknown").astype(str)
    if out["group"].duplicated().any():
        raise ValueError("Each group must have one row")
    present = out["group"].tolist()
    order = [group for group in AGE_ORDER if group in present]
    order += [group for group in present if group not in AGE_ORDER and group != "Unknown"]
    if "Unknown" in present:
        order.append("Unknown")
    return out.set_index("group").loc[order].reset_index()


def _age_label(group):
    if group == "Age 80 or older":
        return "80+"
    return group.removeprefix("Age ").replace(" to ", "-")


def plot_threshold_tradeoff(table):
    """Show test scores and error counts at three cutoffs."""
    _require(table, ["rule", "precision", "recall", "tp", "fp", "fn"])
    data = table.copy()
    if "split" in data:
        data = data.loc[data["split"].eq("test")].copy()
    if data["rule"].duplicated().any():
        raise ValueError("Pass one selected model with one test row per threshold rule")
    order = ["Default", "Best validation F1", "90% validation recall"]
    if set(data["rule"]) != set(order):
        raise ValueError(f"Expected exactly these threshold rules: {order}")
    data = data.set_index("rule").loc[order]
    labels = ["Default", "Best validation\nF1", "90% validation\nrecall"]
    if "threshold" in data:
        labels = [f"{label}\n(t={value:.4f})" for label, value in zip(labels, data.threshold)]
    x = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    model = data.model.iloc[0] if 'model' in data else 'Selected model'
    fig.suptitle(f"Test cutoff tradeoffs for {model}", fontsize=14)
    for offset, column, label, color in [
        (-0.18, "precision", "Precision", _COLORS[0]),
        (0.18, "recall", "Recall", _COLORS[1]),
    ]:
        bars = axes[0].bar(x + offset, data[column], width=0.34, label=label, color=color)
        axes[0].bar_label(bars, labels=[f"{v:.2%}" for v in data[column]], padding=3, fontsize=9)
    axes[0].axhline(0.90, color="#777777", linestyle=":", linewidth=1, label="90% reference")
    axes[0].set(title="Precision and recall", ylabel="Positive-class score", ylim=(0, 1.18))
    axes[0].set_yticks(np.linspace(0, 1, 6))
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].legend(fontsize=8, loc="upper left", ncol=3)
    max_count = float(data[["tp", "fp", "fn"]].max().max())
    for offset, column, label, color in [
        (-0.25, "tp", "True positives", _COLORS[2]),
        (0, "fp", "fp", _COLORS[1]),
        (0.25, "fn", "fn", _COLORS[3]),
    ]:
        display_label = {"fp": "False positives", "fn": "False negatives"}.get(label, label)
        bars = axes[1].bar(x + offset, data[column], width=0.23, label=display_label, color=color)
        axes[1].bar_label(bars, labels=[f"{int(v):,}" for v in data[column]], padding=3, fontsize=8)
    axes[1].set(title="Positive reports found, missed, and false flags", ylabel="Respondents",
                ylim=(0, max(1, max_count) * 1.20))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes[1].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_xlabel("Cutoff used on the test set")
        _style(ax)
    return _finish(fig, "We used validation data to choose the cutoff for the 90% recall target.")


def plot_calibration(labels, model_scores):
    """Compare raw model scores with observed rates across ten bins."""
    actual = np.asarray(labels)
    if actual.ndim != 1 or len(actual) == 0 or not set(np.unique(actual)) <= {0, 1}:
        raise ValueError("labels must be a nonempty one-dimensional binary array")
    if not model_scores:
        raise ValueError("At least one model score array is required")
    fig, ax = plt.subplots(figsize=(8.2, 5.9))
    fig.suptitle("How closely do the model scores match reported history?", fontsize=14)
    for i, (name, scores) in enumerate(model_scores.items()):
        score = np.asarray(scores, dtype=float)
        if score.shape != actual.shape or not np.isfinite(score).all():
            raise ValueError(f"{name}: scores must be finite and align with labels")
        if np.any((score < 0) | (score > 1)):
            raise ValueError(f"{name}: scores must lie between zero and one")
        observed, predicted = calibration_curve(actual, score, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, "o-", color=_COLORS[i % len(_COLORS)], markersize=4,
                label=f"{name} (Brier={brier_score_loss(actual, score):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="#666666", label="Perfect calibration")
    ax.set(xlabel="Mean raw score in each quantile bin", ylabel="Observed positive fraction",
           xlim=(0, 1), ylim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(fontsize=8.5, loc="upper left")
    _style(ax)
    return _finish(fig, "The plot uses raw scores. A lower Brier score means less overall error.")


def plot_age_rates(table, model_columns: Mapping[str, str] | None = None):
    """Compare observed rates and average model scores by age."""
    model_columns = dict(model_columns or {"Core L2": "Core L2", "Extended L2": "Extended L2"})
    _require(table, ["group", "n", "observed_rate", *model_columns.values()])
    data = _ordered_groups(table)
    x = np.arange(len(data))
    known = data.group.ne("Unknown").to_numpy()
    fig, ax = plt.subplots(figsize=(11.8, 5.6))
    fig.suptitle("Observed and predicted history by age on the test set", fontsize=14)
    series = [("Observed history", "observed_rate", "#333333", "o", "-")]
    markers = ["s", "^"]
    series += [(name, column, _COLORS[i % len(_COLORS)], markers[i % len(markers)], "--")
               for i, (name, column) in enumerate(model_columns.items())]
    for name, column, color, marker, style in series:
        rate = data[column].to_numpy(dtype=float) * 100
        ax.plot(x[known], rate[known], marker=marker, linestyle=style, color=color,
                markersize=4.5, linewidth=1.5, label=name)
        if (~known).any():
            ax.scatter(x[~known], rate[~known], color=color, marker=marker, s=32, zorder=3)
    if (~known).any() and known.any():
        ax.axvline(float(x[~known][0]) - 0.5, color="#bbbbbb", linestyle=":", linewidth=1)
    labels = [f"{_age_label(group)}\n(n={int(n):,})" for group, n in zip(data.group, data.n)]
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8.8)
    ax.set(xlabel="Reported age group (years) and number of respondents (n)",
           ylabel="Observed percentage / mean score (%)", ylim=(0, None))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.legend(fontsize=8.5, loc="upper left")
    _style(ax)
    return _finish(fig, "Unknown marks the respondents who did not report an age.")


def plot_subgroup_recall(sex, age):
    """Show recall and positive counts by age and reported sex."""
    for table in [sex, age]:
        _require(table, ["group", "positives", "recall"])
    sex_data = sex.copy()
    sex_data["group"] = sex_data["group"].fillna("Unknown").astype(str)
    age_data = _ordered_groups(age)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.6), gridspec_kw={"width_ratios": [3, 7]})
    fig.suptitle("Test recall by group at the cutoff for 90% validation recall", fontsize=13)
    for ax, data, title in zip(axes, [sex_data, age_data], ["Reported sex", "Reported age group"]):
        x = np.arange(len(data))
        rates = data.recall.to_numpy(dtype=float)
        bars = ax.bar(x, rates, color=_COLORS[0], width=0.65, label="Positive-class recall")
        ax.bar_label(bars, labels=[f"{value:.1%}" if np.isfinite(value) else "n/a" for value in rates],
                     padding=3, fontsize=8)
        names = [_age_label(group) if title == "Reported age group" else group for group in data.group]
        labels = [f"{name}\n(pos={int(n):,})" for name, n in zip(names, data.positives)]
        ax.set_xticks(x, labels, rotation=55 if title == "Reported age group" else 0,
                      ha="right" if title == "Reported age group" else "center", fontsize=8)
        ax.set(title=title, ylabel="Recall", xlabel="Group and number of positive reports (pos)", ylim=(0, 1.08))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        _style(ax)
    return _finish(fig, "We apply the same cutoff to every group. Recall is less stable when positive counts are small.")
