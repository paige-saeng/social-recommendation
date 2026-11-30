"""Section 4 evaluation protocol, run on the files Section 3 writes to outputs/.

Section 3 trains the models and scores held-out rows; this module only evaluates, so it
never changes a model's inputs. It reads:

    task_a_predictions.parquet   held-out (alter, circle) rows, five random splits, one
                                 score column per model
    task_a_thresholds.json       each model's tuned thresholds, per split, global and
                                 per platform: {random_state: {mode: {model: {platform: t}}}}
    task_b_ranks.parquet         rank of every hidden link, one rank column per method

Protocol (set in splits.py, restated here so the evaluation can be read alone):

    ego-level    rows of held-out alters in TEST egos. The model never saw these egos.
    within-ego   rows of held-out alters in TRAIN egos. The model saw the rest of the ego.
    val egos     used only to tune thresholds (done in Section 3), never scored here.

Everything is computed once per random split, then summarized as mean and standard
deviation across splits, because Facebook has only 10 egos and one split can be luck.

Typical use:

    pred, thresholds, ranks = load_outputs("outputs")
    models = list(thresholds["258"]["per_platform"])
    table = task_a_table(pred, thresholds, models, "ego-level")             # per split
    summary = summarize_splits(table, ["platform", "model"], ["micro_F1", "macro_F1", "AUC"])
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_metrics import (ALTER_KEY, CIRCLE_KEY, group_codes, query_metrics, task_a_metrics)

SETTINGS = {"ego-level": "test", "within-ego": "train"}   # setting -> which split's egos are scored
A_ID_COLUMNS = ["random_state", "platform", "ego", "alter", "circle", "split", "role",
                "alter_labeled", "y"]
B_ID_COLUMNS = ["random_state", "platform", "ego", "query", "target", "n_candidates"]
QUERY_COLS = ["random_state", "platform", "ego", "query", "method", "n_candidates", "n_hidden"]

DEGREE_BINS = [-1, 1, 5, 20, 100, np.inf]
DEGREE_LABELS = ["0-1", "2-5", "6-20", "21-100", "100+"]
CIRCLE_SIZE_BINS = [0, 4, 9, 24, 99, np.inf]
CIRCLE_SIZE_LABELS = ["3-4", "5-9", "10-24", "25-99", "100+"]


# ----------------------------------------------------------------------------
# Loading and checking
# ----------------------------------------------------------------------------

def load_outputs(out_dir: str | Path = "outputs"):
    """Read Section 3's files. Returns (predictions, thresholds, ranks)."""
    out_dir = Path(out_dir)
    pred = pd.read_parquet(out_dir / "task_a_predictions.parquet")
    thresholds = json.loads((out_dir / "task_a_thresholds.json").read_text())
    ranks = pd.read_parquet(out_dir / "task_b_ranks.parquet")
    check_schema(pred, thresholds, ranks)
    return pred, thresholds, ranks


def check_schema(pred: pd.DataFrame, thresholds: dict, ranks: pd.DataFrame) -> None:
    """Fail early, with a clear message, if a file does not look the way Section 3 says."""
    missing = [c for c in A_ID_COLUMNS if c not in pred.columns]
    if missing:
        raise ValueError(f"task_a_predictions is missing columns {missing}")
    missing = [c for c in B_ID_COLUMNS if c not in ranks.columns]
    if missing:
        raise ValueError(f"task_b_ranks is missing columns {missing}")
    splits = set(map(str, pred["random_state"].unique()))
    if not splits <= set(thresholds):
        raise ValueError(f"no thresholds for random_state(s) {sorted(splits - set(thresholds))}")
    for rs, modes in thresholds.items():
        for mode in ("global", "per_platform"):
            if mode not in modes:
                raise ValueError(f"thresholds[{rs}] has no {mode!r} entry")
    models = set(next(iter(thresholds.values()))["global"])
    absent = sorted(models - set(pred.columns))
    if absent:
        raise ValueError(f"models with thresholds but no score column: {absent}")


def model_names(thresholds: dict) -> list[str]:
    return list(next(iter(thresholds.values()))["global"])


def method_names(ranks: pd.DataFrame) -> list[str]:
    return [c for c in ranks.columns if c not in B_ID_COLUMNS]


# ----------------------------------------------------------------------------
# Task A
# ----------------------------------------------------------------------------

def task_a_rows(pred: pd.DataFrame, setting: str, labeled_only: bool = False) -> pd.DataFrame:
    """The held-out rows a setting scores. labeled_only keeps alters in at least one circle."""
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {list(SETTINGS)}")
    rows = pred[(pred["split"] == SETTINGS[setting]) & (pred["role"] == "holdout")]
    return rows[rows["alter_labeled"].astype(bool)] if labeled_only else rows


def task_a_table(pred: pd.DataFrame, thresholds: dict, models: list[str] | None = None,
                 setting: str = "ego-level", by: tuple[str, ...] = ("platform",),
                 mode: str = "per_platform", labeled_only: bool = False) -> pd.DataFrame:
    """Task A metrics per random split, per group in `by`, per model.

    by      columns that define a group: ("platform",), ("platform", "ego") for per-ego
            results, ("platform", "degree_bucket") after attach_buckets, and so on
    mode    "per_platform" or "global": which of Section 3's thresholds to apply
    """
    models = models or model_names(thresholds)
    by = list(by)
    rows = task_a_rows(pred, setting, labeled_only)
    out = []
    for rs, g_rs in rows.groupby("random_state"):
        thr = thresholds[str(rs)][mode]
        for key, g in g_rs.groupby(by, sort=True, observed=True):
            key = key if isinstance(key, tuple) else (key,)
            y = g["y"].to_numpy(bool)
            circles, alters = group_codes(g, CIRCLE_KEY), group_codes(g, ALTER_KEY)
            for m in models:
                t = g["platform"].map(thr[m]).to_numpy(float)
                score = g[m].to_numpy(float)
                out.append({"random_state": rs, "setting": setting, **dict(zip(by, key)),
                            "model": m, **task_a_metrics(y, score, score >= t, circles, alters)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Task B
# ----------------------------------------------------------------------------

def task_b_table(ranks: pd.DataFrame, methods: list[str] | None = None,
                 ks: tuple[int, ...] = (5, 10, 20)) -> pd.DataFrame:
    """Per-query metrics (see eval_metrics.query_metrics). One row per query per method."""
    return query_metrics(ranks, methods or method_names(ranks), ks)


def collapse_queries(queries: pd.DataFrame, by: tuple[str, ...] = ("platform", "method"),
                     ego_weighted: bool = False) -> pd.DataFrame:
    """Average the per-query metrics within each random split and group.

    ego_weighted=False averages over queries, so egos with many queries dominate.
    ego_weighted=True averages each ego first, then averages the egos, so every ego counts
    once. The two can differ a lot on Google+, where a few egos have thousands of queries.
    """
    metrics = [c for c in queries.columns if c not in QUERY_COLS]
    keys = ["random_state"] + list(by)
    if ego_weighted:
        per_ego = queries.groupby(["random_state", "platform", "ego", "method"], observed=True)[metrics].mean().reset_index()
        return per_ego.groupby(keys, observed=True)[metrics].mean().reset_index()
    return queries.groupby(keys, observed=True)[metrics].mean().reset_index()



# ----------------------------------------------------------------------------
# Summaries across the random splits
# ----------------------------------------------------------------------------

def summarize_splits(table: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Mean and standard deviation (ddof=1) of each metric across random splits.

    `table` has one row per (random_state, *by). Returns one row per group with
    `<metric>_mean`, `<metric>_std`, and `n_splits`.
    """
    g = table.groupby(by, observed=True, sort=False)[metrics]
    out = g.agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_splits"] = table.groupby(by, observed=True, sort=False)["random_state"].nunique()
    return out.reset_index()


def format_mean_std(summary: pd.DataFrame, metrics: list[str], digits: int = 3) -> pd.DataFrame:
    """Turn `<metric>_mean` and `<metric>_std` into one "mean ± std" text column per metric."""
    out = summary.drop(columns=[c for m in metrics for c in (f"{m}_mean", f"{m}_std")])
    for m in metrics:
        out[m] = [f"{a:.{digits}f} ± {b:.{digits}f}" for a, b in
                  zip(summary[f"{m}_mean"], summary[f"{m}_std"].fillna(0.0))]
    return out


# ----------------------------------------------------------------------------
# Paired comparison of two models, ego by ego
# ----------------------------------------------------------------------------

def paired_ego_difference(per_ego: pd.DataFrame, a: str, b: str, metric: str,
                          model_col: str = "model", n_boot: int = 2000, seed: int = 0
                          ) -> pd.DataFrame:
    """Difference (a minus b) in a metric, paired by ego, per platform and overall.

    `per_ego` has one row per (random_state, platform, ego, model); build it with
    task_a_table(..., by=("platform", "ego")) or per_ego_task_b. An ego that is scored in
    several random splits is averaged over them first, so each ego counts once.

    Reports the mean difference, a bootstrap 95% interval over egos, the share of egos
    where `a` is better, and a Wilcoxon signed-rank p-value when at least 6 egos differ.
    This is the check that a gain is not driven by one or two egos.
    """
    from scipy.stats import wilcoxon

    wide = per_ego.pivot_table(index=["random_state", "platform", "ego"], columns=model_col,
                               values=metric, observed=True)[[a, b]].dropna()
    per = wide.groupby(level=["platform", "ego"]).mean()
    diff = per[a] - per[b]
    rng = np.random.default_rng(seed)

    def one(d: pd.Series, label: str) -> dict:
        d = d.to_numpy()
        res = {"platform": label, "metric": metric, "a": a, "b": b, "n_egos": len(d),
               "mean_diff": float(d.mean()) if len(d) else np.nan,
               "share_a_better": float((d > 0).mean()) if len(d) else np.nan}
        if len(d) >= 2:
            boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
            res["ci95_low"], res["ci95_high"] = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
        if (d != 0).sum() >= 6:
            res["wilcoxon_p"] = float(wilcoxon(d[d != 0]).pvalue)
        return res

    rows = [one(diff[diff.index.get_level_values("platform") == p], p)
            for p in sorted(diff.index.get_level_values("platform").unique())]
    rows.append(one(diff, "all"))
    return pd.DataFrame(rows)


def per_ego_task_b(queries: pd.DataFrame) -> pd.DataFrame:
    """Per-ego Task B metrics in the shape paired_ego_difference expects (model = method)."""
    metrics = [c for c in queries.columns if c not in QUERY_COLS]
    return (queries.groupby(["random_state", "platform", "ego", "method"], observed=True)[metrics]
            .mean().reset_index().rename(columns={"method": "model"}))


# ----------------------------------------------------------------------------
# Breakdowns: alter degree and circle size
# ----------------------------------------------------------------------------

def degree_table(kept_egos: dict) -> pd.DataFrame:
    """Degree of every alter in the full graph. `kept_egos` is the notebook's {platform: [Ego]}.

    This is the degree before Task B hides any link, so for Task B it slightly overstates
    a query alter's degree in the graph the methods actually saw.
    """
    from snap_ego import adjacency

    frames = []
    for platform, egos in kept_egos.items():
        for ego in egos:
            frames.append(pd.DataFrame({"platform": platform, "ego": ego.ego_id,
                                        "alter": ego.alters, "degree": adjacency(ego).sum(axis=1)}))
    return pd.concat(frames, ignore_index=True)


def circle_size_table(kept_egos: dict, min_circle_size: int) -> pd.DataFrame:
    """True size of every kept circle, using the same cutoff as preprocessing."""
    from snap_ego import membership

    frames = []
    for platform, egos in kept_egos.items():
        for ego in egos:
            M, names = membership(ego, min_circle_size)
            frames.append(pd.DataFrame({"platform": platform, "ego": ego.ego_id,
                                        "circle": names, "circle_size": M.sum(axis=0)}))
    return pd.concat(frames, ignore_index=True)


def attach_buckets(pred: pd.DataFrame, degrees: pd.DataFrame | None = None,
                   circle_sizes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add `degree_bucket` and/or `circle_size_bucket` columns to a Task A predictions table."""
    out = pred
    if degrees is not None:
        out = out.merge(degrees, on=ALTER_KEY, how="left")
        out["degree_bucket"] = pd.cut(out["degree"], DEGREE_BINS, labels=DEGREE_LABELS)
    if circle_sizes is not None:
        out = out.merge(circle_sizes, on=CIRCLE_KEY, how="left")
        out["circle_size_bucket"] = pd.cut(out["circle_size"], CIRCLE_SIZE_BINS, labels=CIRCLE_SIZE_LABELS)
    return out


def attach_degree_to_queries(queries: pd.DataFrame, degrees: pd.DataFrame) -> pd.DataFrame:
    """Add `degree_bucket` to a Task B query table (query alter's degree in the full graph)."""
    d = degrees.rename(columns={"alter": "query"})
    out = queries.merge(d, on=["platform", "ego", "query"], how="left")
    out["degree_bucket"] = pd.cut(out["degree"], DEGREE_BINS, labels=DEGREE_LABELS)
    return out


# ----------------------------------------------------------------------------
# Checking this module against Section 3's own numbers
# ----------------------------------------------------------------------------

def compare_tables(mine: pd.DataFrame, theirs: pd.DataFrame, keys: list[str],
                   cols: list[str]) -> pd.DataFrame:
    """Largest absolute difference per column between two tables, matched on `keys`.

    A re-implementation check: Section 3's notebook computes some of the same metrics, so
    on the same files the two should agree to rounding error. Raises if no rows match.
    """
    m = mine[keys + cols].merge(theirs[keys + cols], on=keys, suffixes=("_mine", "_theirs"))
    if m.empty:
        raise ValueError("no rows matched on the keys; check column names and value types")
    rows = [{"column": c, "rows_matched": len(m),
             "max_abs_diff": float((m[f"{c}_mine"] - m[f"{c}_theirs"]).abs().max())} for c in cols]
    return pd.DataFrame(rows)


def check_task_a_against_notebook(pred: pd.DataFrame, thresholds: dict,
                                  notebook_metrics: pd.DataFrame) -> pd.DataFrame:
    """Compare AUC, micro-F1 and macro-F1 with the notebook's `metrics` DataFrame.

    The notebook has columns setting, platform, model, random_state, AUC, and
    micro_F1_global / macro_F1_global / micro_F1_per_platform / macro_F1_per_platform.
    """
    frames = []
    for mode in ("global", "per_platform"):
        mine = pd.concat([task_a_table(pred, thresholds, setting=s, mode=mode)
                          for s in SETTINGS]).rename(
            columns={"micro_F1": f"micro_F1_{mode}", "macro_F1": f"macro_F1_{mode}"})
        cols = ["AUC", f"micro_F1_{mode}", f"macro_F1_{mode}"]
        frames.append(compare_tables(mine, notebook_metrics, ["random_state", "setting", "platform", "model"], cols))
    return pd.concat(frames, ignore_index=True)


def check_task_b_against_notebook(queries: pd.DataFrame, notebook_queries: pd.DataFrame) -> pd.DataFrame:
    """Compare P@10, R@10, NDCG@10 and AP with the notebook's per-query `task_b_q` table."""
    keys = ["random_state", "platform", "ego", "query", "method"]
    return compare_tables(queries, notebook_queries, keys, ["P@10", "R@10", "NDCG@10", "AP"])
