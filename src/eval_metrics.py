"""Metrics for Section 4, computed from the files Section 3 writes to outputs/.

Task A (circle prediction) works on a table with one row per (held-out alter, circle):

    platform, ego, alter, circle   identify the pair (circle names are ego-local)
    y                              1 if the alter is really in that circle
    one score column per model     higher = more likely

A model's 0/1 prediction is `score >= threshold`, with the thresholds Section 3 tuned
on the validation egos. Definitions (all on held-out alters only):

    AUC            one AUC over all pairs pooled
    micro-F1       F1 over all pairs pooled; large circles dominate
    macro-F1       F1 per circle, averaged over circles. A circle with no positive
                   held-out alter has no defined F1 and is skipped (count reported)
    Hamming        share of (alter, circle) pairs predicted wrong
    subset_acc     share of alters whose whole circle set is exactly right
    circle_AUC     AUC inside each circle, averaged; circles missing a class are skipped

Task B (link recommendation) works on the hidden links' ranks, one row per
(query alter, hidden target), with one rank column per method (1 = top, ties share
their average rank). Per query, with n = its number of hidden links:

    P@k       hits in the top k / k              R@k      hits in the top k / n
    Hit@k     1 if any hidden link is in the top k
    NDCG@k    DCG / ideal DCG, binary relevance, discount 1 / log2(rank + 1)
    AP        mean over hidden links of (position among hidden links / rank)
    MRR       1 / rank of the best hidden link
    AUC       chance a hidden link outranks a random non-link among the candidates
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CIRCLE_KEY = ["platform", "ego", "circle"]
ALTER_KEY = ["platform", "ego", "alter"]
QUERY_KEY = ["random_state", "platform", "ego", "query"]


# ----------------------------------------------------------------------------
# Task A
# ----------------------------------------------------------------------------

def group_codes(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """An integer id for each distinct combination of `cols` (0, 1, 2, ...)."""
    return df.groupby(cols, sort=False).ngroup().to_numpy()


def auc_pooled(y: np.ndarray, score: np.ndarray) -> float:
    """AUC by the rank-sum formula, ties count half. NaN if only one class is present."""
    y = np.asarray(y, dtype=bool)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((rankdata(score)[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def grouped_auc(codes: np.ndarray, y: np.ndarray, score: np.ndarray) -> tuple[float, int]:
    """Mean AUC over groups that have both classes. Returns (mean, groups used)."""
    y = np.asarray(y, dtype=bool)
    rank = pd.Series(score).groupby(codes).rank(method="average").to_numpy()
    k = int(codes.max()) + 1
    n = np.bincount(codes, minlength=k).astype(float)
    pos = np.bincount(codes, weights=y, minlength=k)
    neg = n - pos
    rank_sum = np.bincount(codes, weights=rank * y, minlength=k)
    ok = (pos > 0) & (neg > 0)
    if not ok.any():
        return float("nan"), 0
    auc = (rank_sum[ok] - pos[ok] * (pos[ok] + 1) / 2) / (pos[ok] * neg[ok])
    return float(auc.mean()), int(ok.sum())


def micro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def macro_f1(codes: np.ndarray, y: np.ndarray, pred: np.ndarray) -> tuple[float, int]:
    """Mean per-circle F1 over circles with at least one positive. Returns (value, skipped)."""
    k = int(codes.max()) + 1
    tp = np.bincount(codes, weights=(y & pred), minlength=k)
    fp = np.bincount(codes, weights=(~y & pred), minlength=k)
    fn = np.bincount(codes, weights=(y & ~pred), minlength=k)
    has_pos = (tp + fn) > 0
    if not has_pos.any():
        return float("nan"), int(k)
    f1 = 2 * tp[has_pos] / (2 * tp[has_pos] + fp[has_pos] + fn[has_pos])
    return float(f1.mean()), int((~has_pos).sum())


def subset_accuracy(alter_codes: np.ndarray, y: np.ndarray, pred: np.ndarray) -> float:
    k = int(alter_codes.max()) + 1
    wrong = np.bincount(alter_codes, weights=(y != pred), minlength=k)
    seen = np.bincount(alter_codes, minlength=k) > 0
    return float((wrong[seen] == 0).mean())


def task_a_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray,
                   circle_codes: np.ndarray, alter_codes: np.ndarray) -> dict:
    """Every Task A metric for one set of rows, one model, one 0/1 prediction."""
    y = np.asarray(y, dtype=bool)
    macro, skipped = macro_f1(circle_codes, y, pred)
    c_auc, c_used = grouped_auc(circle_codes, y, score)
    return {
        "AUC": auc_pooled(y, score), "micro_F1": micro_f1(y, pred), "macro_F1": macro,
        "Hamming": float((y != pred).mean()), "subset_acc": subset_accuracy(alter_codes, y, pred),
        "circle_AUC": c_auc, "n_pairs": len(y), "n_alters": int(alter_codes.max()) + 1,
        "circles_scored": int(circle_codes.max()) + 1 - skipped, "circles_auc_used": c_used,
    }


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """The threshold that maximizes micro-F1 (exact: sweeps every distinct score).

    Only a fallback and a test helper: Section 3's thresholds (task_a_thresholds.json)
    are what the results use.
    """
    y = np.asarray(y, dtype=bool)
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    k = np.arange(1, len(s) + 1)
    f1 = 2 * np.cumsum(yy) / (k + y.sum())
    f1 = np.where(np.r_[s[1:] != s[:-1], True], f1, -1.0)   # only at the end of tie groups
    return float(s[int(np.argmax(f1))])


# ----------------------------------------------------------------------------
# Task B
# ----------------------------------------------------------------------------

def query_metrics(ranks: pd.DataFrame, methods: list[str], ks: tuple[int, ...] = (5, 10, 20)
                  ) -> pd.DataFrame:
    """Per-query ranking metrics for every method.

    `ranks` is task_b_ranks.parquet: one row per (query, hidden target) with a rank
    column per method. Returns one row per (random_state, platform, ego, query, method).
    A hit means rank <= k, so a tie that straddles k counts by its average rank.
    """
    frames = []
    for method in methods:
        d = ranks[QUERY_KEY + ["n_candidates", method]].rename(columns={method: "rank"})
        d = d.sort_values(QUERY_KEY + ["rank"], kind="stable")
        codes = group_codes(d, QUERY_KEY)
        k_groups = int(codes.max()) + 1
        r = d["rank"].to_numpy(float)
        n = np.bincount(codes, minlength=k_groups).astype(float)        # hidden links per query
        position = d.groupby(QUERY_KEY, sort=False).cumcount().to_numpy() + 1

        out = d.drop_duplicates(QUERY_KEY)[QUERY_KEY + ["n_candidates"]].reset_index(drop=True)
        out["method"] = method
        out["n_hidden"] = n.astype(int)
        for k in ks:
            hit = r <= k
            hits = np.bincount(codes, weights=hit, minlength=k_groups)
            dcg = np.bincount(codes, weights=np.where(hit, 1 / np.log2(r + 1), 0.0), minlength=k_groups)
            ideal = np.cumsum(1 / np.log2(np.arange(1, k + 1) + 1))
            out[f"P@{k}"] = hits / k
            out[f"R@{k}"] = hits / n
            out[f"Hit@{k}"] = (hits > 0).astype(float)
            out[f"NDCG@{k}"] = dcg / ideal[np.minimum(n, k).astype(int) - 1]
        out["AP"] = np.bincount(codes, weights=position / r, minlength=k_groups) / n
        out["MRR"] = 1.0 / d.groupby(QUERY_KEY, sort=False)["rank"].min().to_numpy()
        rank_sum = np.bincount(codes, weights=r, minlength=k_groups)
        negatives = out["n_candidates"].to_numpy(float) - n
        with np.errstate(divide="ignore", invalid="ignore"):
            auc = 1.0 - (rank_sum - n * (n + 1) / 2) / (n * negatives)
        out["AUC"] = np.where(negatives > 0, auc, np.nan)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)
