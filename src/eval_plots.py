"""Plot helpers for Section 4. Each takes a summary from evaluation.summarize_splits
(columns `<metric>_mean` and `<metric>_std`) and returns the matplotlib Axes, so the
caller can add titles or save the figure.

Error bars are the standard deviation across random splits, so a bar whose error bar
overlaps another's is a difference the splits cannot separate.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The notebook's colorblind-checked palette, then a fallback for more than four series.
PALETTE = ["#257de0", "#f47230", "#00b894", "#8c8c8c", "#9b59b6", "#e84393", "#fdcb6e", "#2d3436"]


def bars_by_group(summary: pd.DataFrame, metric: str, group_col: str, series_col: str,
                  group_order: list[str] | None = None, series_order: list[str] | None = None,
                  ax=None, ylabel: str | None = None):
    """Grouped bars: one cluster per `group_col` value, one bar per `series_col` value.

    Example: bars_by_group(summary, "micro_F1", "platform", "model") shows every model's
    micro-F1 on each platform, with the spread across splits as error bars.
    """
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    groups = group_order or list(dict.fromkeys(summary[group_col]))
    series = series_order or list(dict.fromkeys(summary[series_col]))
    width = 0.8 / len(series)
    for k, s in enumerate(series):
        sub = summary[summary[series_col] == s].set_index(group_col).reindex(groups)
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * width
        ax.bar(x, sub[f"{metric}_mean"], width, yerr=sub[f"{metric}_std"].fillna(0.0), capsize=2,
               color=PALETTE[k % len(PALETTE)], label=s)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel or metric)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    return ax


def lines_by_bucket(summary: pd.DataFrame, metric: str, bucket_col: str, series_col: str,
                    bucket_order: list[str], series_order: list[str] | None = None, ax=None,
                    ylabel: str | None = None):
    """One line per `series_col` value across ordered buckets (alter degree, circle size)."""
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    series = series_order or list(dict.fromkeys(summary[series_col]))
    x = np.arange(len(bucket_order))
    for k, s in enumerate(series):
        sub = summary[summary[series_col] == s].set_index(bucket_col).reindex(bucket_order)
        ax.errorbar(x, sub[f"{metric}_mean"], yerr=sub[f"{metric}_std"].fillna(0.0), marker="o",
                    capsize=2, color=PALETTE[k % len(PALETTE)], label=s)
    ax.set_xticks(x)
    ax.set_xticklabels(bucket_order)
    ax.set_xlabel(bucket_col.replace("_", " "))
    ax.set_ylabel(ylabel or metric)
    ax.legend(frameon=False, fontsize=8)
    return ax


def paired_differences(diffs: pd.DataFrame, ax=None, title: str | None = None):
    """Mean per-ego difference with its bootstrap 95% interval, one point per platform.

    `diffs` is the output of evaluation.paired_ego_difference. A zero line marks "no
    difference"; an interval that excludes zero is a gain not carried by a few egos.
    """
    ax = ax or plt.subplots(figsize=(6, 3))[1]
    y = np.arange(len(diffs))[::-1]
    lo = diffs["mean_diff"] - diffs.get("ci95_low", diffs["mean_diff"])
    hi = diffs.get("ci95_high", diffs["mean_diff"]) - diffs["mean_diff"]
    ax.errorbar(diffs["mean_diff"], y, xerr=[lo.fillna(0), hi.fillna(0)], fmt="o", color=PALETTE[0], capsize=3)
    ax.axvline(0, color=PALETTE[3], linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{p} (n={n})" for p, n in zip(diffs["platform"], diffs["n_egos"])])
    ax.set_xlabel(f"{diffs['metric'].iloc[0]}: {diffs['a'].iloc[0]} minus {diffs['b'].iloc[0]}")
    if title:
        ax.set_title(title)
    return ax
