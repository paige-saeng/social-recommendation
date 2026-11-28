"""Task B: recommend links between alters, using Task A's circle predictions.

Setup (see splits.hide_edges): in each ego, 20% of the links between alters are hidden.
For every alter that lost at least one link (a "query"), rank all the alters it is not
linked to in the remaining graph. A good method puts the hidden links near the top.

Methods (each one is an alter-by-alter score matrix per ego):

    common_neighbors   shared neighbors (log scale; same ranking)
    jaccard            shared neighbors / neighbors of either
    adamic_adar        shared neighbors, each weighted by 1 / log(its degree), so a shared
                       friend with few friends counts more
    circle_score       sum over circles of p_i(c) * p_j(c): how likely the two alters are to
                       share a circle. Seed alters use their visible labels (0 or 1); every
                       other alter uses the Task A model's probability.
    ranker_structure   logistic regression on the three link scores plus degrees
    ranker_circle      the same plus circle_score; ranker_circle vs ranker_structure is
                       what circle-awareness adds

Leakage rules:
    - Every score is computed from the graph with the hidden links removed, including the
      Task A features behind circle_score.
    - The Task A model is trained on train egos. The rankers are trained on val egos, whose
      Task A scores are out-of-sample like the test egos'. Test egos are only scored.

Each platform gets its own rankers. Google+ val egos hold far more pairs than the others, so
one pooled ranker would mostly fit Google+.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_GROUPS, build_task_a, pair_features
from models import fit_shared
from snap_ego import Ego, adjacency, membership
from splits import SplitConfig, _rng, alter_roles, hide_edges

STRUCTURE_FEATURES = ["log_cn", "jaccard", "log_aa", "log_deg_sum"]
RANKERS = {
    "ranker_structure": STRUCTURE_FEATURES,
    "ranker_circle": STRUCTURE_FEATURES + ["circle_score"],
}
SINGLE_SCORES = {
    "common_neighbors": "log_cn",
    "jaccard": "jaccard",
    "adamic_adar": "log_aa",
    "circle_score": "circle_score",
}
METHODS = list(SINGLE_SCORES) + list(RANKERS)
TASK_A_MODEL = "hgb_both"


# ---------------------------------------------------------------------------
# Scores for one ego
# ---------------------------------------------------------------------------

def circle_probabilities(ego: Ego, A_obs: np.ndarray, M: np.ndarray, seed: np.ndarray,
                         task_a_model) -> np.ndarray:
    """Alter-by-circle matrix P of circle membership probabilities.

    Seed alters keep their visible labels. Every other alter gets the Task A model's
    probability, from features built on the graph with hidden links removed.
    """
    P = (M & seed[:, None]).astype(np.float32)
    rows = np.flatnonzero(~seed)
    if rows.size:
        feats = pair_features(ego, A_obs, M, seed, rows)
        cols = FEATURE_GROUPS["both"]
        X = pd.DataFrame({c: feats[c].astype(np.float32) for c in cols})
        P[rows] = task_a_model.predict_proba(X)[:, 1].reshape(len(rows), M.shape[1])
    return P


def pair_matrices(A_obs: np.ndarray, P: np.ndarray) -> dict[str, np.ndarray]:
    """Alter-by-alter matrices of every pair score, from the observed graph."""
    Af = A_obs.astype(np.float32)
    deg = Af.sum(axis=1)
    cn = Af @ Af
    union = deg[:, None] + deg[None, :] - cn
    jaccard = np.divide(cn, union, out=np.zeros_like(cn), where=union > 0)
    weight = np.zeros_like(deg)
    weight[deg > 1] = 1.0 / np.log(deg[deg > 1])
    aa = (Af * weight[None, :]) @ Af
    log_deg = np.log1p(deg)
    return {
        "log_cn": np.log1p(cn),
        "jaccard": jaccard,
        "log_aa": np.log1p(aa),
        "log_deg_sum": log_deg[:, None] + log_deg[None, :],
        "circle_score": (P @ P.T).astype(np.float32),
    }


def ranker_matrix(ranker, mats: dict[str, np.ndarray], cols: list[str]) -> np.ndarray:
    """A fitted ranker's score for every pair, without building n*n rows.

    The ranker is standardize-then-logistic-regression, which is linear in the features,
    so its decision value is a weighted sum of the score matrices. Ranking by the decision
    value is the same as ranking by the predicted probability.
    """
    scaler, lr = ranker.named_steps["standardscaler"], ranker.named_steps["logisticregression"]
    S = np.full(mats[cols[0]].shape, lr.intercept_[0], dtype=np.float32)
    for k, c in enumerate(cols):
        S += lr.coef_[0, k] * (mats[c] - scaler.mean_[k]) / scaler.scale_[k]
    return S


def method_scores(mats: dict[str, np.ndarray], rankers: dict) -> dict[str, np.ndarray]:
    """One alter-by-alter score matrix per method."""
    scores = {m: mats[col] for m, col in SINGLE_SCORES.items()}
    for name, ranker in rankers.items():
        scores[name] = ranker_matrix(ranker, mats, RANKERS[name])
    return scores


# ---------------------------------------------------------------------------
# Ranker training data (val egos)
# ---------------------------------------------------------------------------

def sample_pairs(A_full: np.ndarray, hidden: np.ndarray, rng: np.random.Generator,
                 neg_per_pos: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training pairs for the rankers: every hidden link (y=1) plus random non-links (y=0).

    Non-links are pairs that are not linked in the full graph, so they are true negatives.
    Returns (i, j, y).
    """
    n = A_full.shape[0]
    want = neg_per_pos * len(hidden)
    neg_i, neg_j = [], []
    for _ in range(20):  # a cap, in case the graph is nearly complete
        if sum(map(len, neg_i)) >= want or n < 2:
            break
        i = rng.integers(0, n, size=2 * want + 16)
        j = rng.integers(0, n, size=2 * want + 16)
        ok = (i != j) & ~A_full[i, j]
        neg_i.append(i[ok])
        neg_j.append(j[ok])
    ni = np.concatenate(neg_i)[:want] if neg_i else np.empty(0, int)
    nj = np.concatenate(neg_j)[:want] if neg_j else np.empty(0, int)
    i = np.concatenate([hidden[:, 0], ni])
    j = np.concatenate([hidden[:, 1], nj])
    y = np.concatenate([np.ones(len(hidden), np.int8), np.zeros(len(ni), np.int8)])
    return i, j, y


def fit_rankers(train_pairs: pd.DataFrame) -> dict:
    """Fit one logistic-regression ranker per feature set in RANKERS."""
    rankers = {}
    for name, cols in RANKERS.items():
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        )
        rankers[name] = model.fit(train_pairs[cols], train_pairs["y"])
    return rankers


# ---------------------------------------------------------------------------
# Ranking the hidden links (test egos)
# ---------------------------------------------------------------------------

def positive_ranks(scores: dict[str, np.ndarray], A_obs: np.ndarray,
                   hidden: np.ndarray, queries: np.ndarray | None = None) -> pd.DataFrame:
    """Where each hidden link lands in its query's ranking, for every method.

    Each hidden link (i, j) gives two lookups: i's ranking should contain j, and j's
    ranking should contain i. `queries` limits the lookups to those query alters (default:
    every alter that lost a link). The candidates for a query are every alter it is not
    linked to in the observed graph, itself excluded. Ties are given their average rank, the
    expected rank under random tie-breaking.

    Returns one row per (query, target, method): rank (1 = top) and n_candidates.
    From these ranks every top-k metric (precision@k, recall@k, NDCG@k, MAP) follows.
    """
    n = A_obs.shape[0]
    cand = ~A_obs
    np.fill_diagonal(cand, False)
    q_all = np.concatenate([hidden[:, 0], hidden[:, 1]])
    t_all = np.concatenate([hidden[:, 1], hidden[:, 0]])
    if queries is not None:
        keep = np.isin(q_all, queries)
        q_all, t_all = q_all[keep], t_all[keep]
    order = np.argsort(q_all, kind="stable")
    q_all, t_all = q_all[order], t_all[order]
    starts = np.flatnonzero(np.r_[True, q_all[1:] != q_all[:-1]])
    ends = np.r_[starts[1:], len(q_all)]

    out = {"query": [], "target": [], "method": [], "rank": [], "n_candidates": []}
    for s, e in zip(starts, ends):
        q, targets = q_all[s], t_all[s:e]
        c = cand[q]
        n_cand = int(c.sum())
        for method, S in scores.items():
            vals = S[q, c]
            t_scores = S[q, targets]
            greater = (vals[None, :] > t_scores[:, None]).sum(axis=1)
            equal = (vals[None, :] == t_scores[:, None]).sum(axis=1)  # includes the target
            out["query"].append(np.full(len(targets), q))
            out["target"].append(targets)
            out["method"].append(np.full(len(targets), method, dtype=object))
            out["rank"].append(greater + (equal + 1) / 2.0)
            out["n_candidates"].append(np.full(len(targets), n_cand))
    return pd.DataFrame({k: np.concatenate(v) if v else [] for k, v in out.items()})


def top_recommendations(S: np.ndarray, P: np.ndarray, A_obs: np.ndarray, hidden: np.ndarray,
                        queries: np.ndarray, k: int, circle_names: list[str]) -> pd.DataFrame:
    """The top-k alters for each query under one score matrix, with the circle the pair is
    most likely to share (argmax over c of p_q(c) * p_j(c)) and whether it was a hidden link.
    """
    hidden_set = {(int(a), int(b)) for a, b in hidden} | {(int(b), int(a)) for a, b in hidden}
    rows = []
    for q in queries:
        row = S[q].astype(np.float64).copy()
        row[A_obs[q]] = -np.inf
        row[q] = -np.inf
        top = np.argsort(-row, kind="stable")[:k]
        shared = P[q][None, :] * P[top]
        for r, j in enumerate(top, start=1):
            if not np.isfinite(row[j]):
                break
            best = int(shared[r - 1].argmax()) if P.shape[1] else -1
            rows.append({
                "query": int(q), "rank": r, "candidate": int(j), "score": float(row[j]),
                "shared_circle": circle_names[best] if best >= 0 else "",
                "shared_circle_prob": float(shared[r - 1, best]) if best >= 0 else 0.0,
                "is_hidden_link": (int(q), int(j)) in hidden_set,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Full run for one split config
# ---------------------------------------------------------------------------

def _ego_inputs(ego: Ego, split: str, min_circle_size: int, cfg: SplitConfig, task_a_model,
                oracle_circles: bool = False):
    """Everything Task B needs for one ego."""
    A_full = adjacency(ego)
    A_obs, hidden = hide_edges(ego, cfg)
    M, names = membership(ego, min_circle_size)
    if oracle_circles:
        P = M.astype(np.float32)
    else:
        seed = alter_roles(ego, M, split, cfg) == "seed"
        P = circle_probabilities(ego, A_obs, M, seed, task_a_model)
    return A_full, A_obs, hidden, P, names


def run_task_b(egos_by_platform: dict[str, list[Ego]], splits: pd.DataFrame,
               min_circle_size: int, cfg: SplitConfig, top_k: int = 10,
               neg_per_pos: int = 5, oracle_circles: bool = False,
               max_queries_per_ego: int | None = None,
               ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Train on train and val egos, then rank the hidden links of every test ego.

    oracle_circles=True replaces Task A's predictions with every alter's true circles. It
    is NOT a valid method (it reads hidden labels). It is a diagnostic: the most that
    circle information could add to link prediction if Task A were perfect.

    max_queries_per_ego scores a random sample of at most that many query alters per test
    ego (the same sample for every method), to keep runs over several splits fast. The big
    Google+ egos have thousands of queries each. None scores every query.

    Returns:
        ranks    one row per (test ego, query, hidden target, method): the target's rank
        top      the top_k recommendations per query from ranker_circle, with shared circles
        rankers  {platform: {ranker name: fitted ranker}} (see ranker_weights)
    """
    split_of = {(r.platform, r.ego): r.split for r in splits.itertuples()}

    # 1. Task A model on train egos, with features from the graph minus hidden links.
    task_a = None
    if not oracle_circles:
        X_obs = build_task_a(egos_by_platform, splits, min_circle_size, cfg, hide_links=True)
        task_a = fit_shared(X_obs, cfg.random_state, names=[TASK_A_MODEL],
                            balanced=False)[TASK_A_MODEL]
        del X_obs

    # 2. Rankers on val egos.
    rng = np.random.default_rng(cfg.random_state)
    pair_frames = []
    for platform, egos in egos_by_platform.items():
        for ego in egos:
            split = split_of[(platform, ego.ego_id)]
            if split != "val":
                continue
            A_full, A_obs, hidden, P, _ = _ego_inputs(
                ego, split, min_circle_size, cfg, task_a, oracle_circles)
            if len(hidden) == 0:
                continue
            mats = pair_matrices(A_obs, P)
            i, j, y = sample_pairs(A_full, hidden, rng, neg_per_pos)
            pair_frames.append(
                pd.DataFrame({c: mats[c][i, j] for c in mats}).assign(y=y, platform=platform))
    pairs = pd.concat(pair_frames, ignore_index=True)
    rankers = {p: fit_rankers(g) for p, g in pairs.groupby("platform")}

    # 3. Rank the hidden links of test egos.
    rank_frames, top_frames = [], []
    for platform, egos in egos_by_platform.items():
        for ego in egos:
            split = split_of[(platform, ego.ego_id)]
            if split != "test":
                continue
            _, A_obs, hidden, P, names = _ego_inputs(
                ego, split, min_circle_size, cfg, task_a, oracle_circles)
            if len(hidden) == 0:
                continue
            scores = method_scores(pair_matrices(A_obs, P), rankers[platform])
            alters = np.asarray(ego.alters, dtype=object)
            ids = {"random_state": cfg.random_state, "platform": platform, "ego": ego.ego_id}

            queries = np.unique(hidden)
            if max_queries_per_ego is not None and len(queries) > max_queries_per_ego:
                pick = _rng(cfg, "task_b_queries", platform, ego.ego_id)
                queries = np.sort(pick.choice(queries, max_queries_per_ego, replace=False))

            r = positive_ranks(scores, A_obs, hidden, queries)
            r["query"] = alters[r["query"].to_numpy(int)]
            r["target"] = alters[r["target"].to_numpy(int)]
            rank_frames.append(r.assign(**ids))

            t = top_recommendations(scores["ranker_circle"], P, A_obs, hidden, queries, top_k, names)
            if len(t):
                t["query"] = alters[t["query"].to_numpy(int)]
                t["candidate"] = alters[t["candidate"].to_numpy(int)]
                top_frames.append(t.assign(**ids))

    first = ["random_state", "platform", "ego"]
    ranks = pd.concat(rank_frames, ignore_index=True)
    top = pd.concat(top_frames, ignore_index=True)
    return (ranks[first + [c for c in ranks.columns if c not in first]],
            top[first + [c for c in top.columns if c not in first]],
            rankers)


def ranker_weights(rankers: dict) -> pd.DataFrame:
    """Standardized coefficients of every ranker, for interpretation.

    `rankers` is the {platform: {name: model}} dict from run_task_b. A larger weight means
    the feature pushes a pair further up the ranking, per standard deviation of the feature.
    """
    rows = []
    for platform, by_name in rankers.items():
        for name, model in by_name.items():
            lr = model.named_steps["logisticregression"]
            for c, w in zip(RANKERS[name], lr.coef_[0]):
                rows.append({"platform": platform, "ranker": name, "feature": c, "weight": w})
    return pd.DataFrame(rows)
