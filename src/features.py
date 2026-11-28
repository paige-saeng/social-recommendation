"""Task A features: one row per (alter, circle) pair inside one ego.

The question for each row is "is this alter in this circle?". Circle names only mean
something inside their own ego, so no feature uses a circle's name. Every feature instead
describes how the alter relates to the circle: how many of its neighbors are in the circle,
how similar its profile is to the circle's members, and how big the circle is. That lets one
model serve every ego, including egos it has never seen.

Leakage rule: features are built from the labels of seed alters only (see splits.py). Rows
are built only for non-seed alters, so an alter's own label never enters its own features.
`check_no_label_leak` tests this.

Feature groups (used for the graph-only / profile-only / both comparison):

graph
    log_degree          log(1 + number of links the alter has in the ego network)
    has_seed_nbr        1 if at least one neighbor is a seed alter (0 = cold start)
    nbr_count           log(1 + neighbors who are seed members of the circle)
    nbr_frac            neighbors in the circle / all neighbors
    nbr_seed_frac       neighbors in the circle / neighbors who are seeds (neighbor vote)
    nbr_lift            nbr_seed_frac / circle_rate (how much more common the circle is
                        among the alter's neighbors than among all seeds)
    circle_cover        seed members of the circle linked to the alter / all seed members
    two_hop_frac        paths of length 2 ending in the circle / all length-2 paths to seeds
profile
    prof_sim_member     cosine similarity to the average seed member of the circle
    prof_sim_nonmember  cosine similarity to the average seed non-member
    prof_sim_diff       prof_sim_member - prof_sim_nonmember
    prof_enrich         average, over the alter's active features, of (member rate -
                        non-member rate): positive when its features are typical of members
    prof_cat_diff_max   per feature category (school, employer, hashtags, ...), the
    prof_cat_diff_mean  member-minus-non-member similarity; max and mean over categories
    prof_sim_ego        cosine similarity between the alter and the ego
    log_n_active        log(1 + number of profile features the alter has)
context
    circle_rate         share of seed alters in the circle (most-frequent baseline)
    log_circle_seed     log(1 + seed members of the circle)
    circle_sim_ego      cosine similarity between the circle's average member and the ego
    n_circles           circles in the ego
    log_n_alters        log(1 + alters in the ego)
    labeled_rate        share of seed alters in at least one circle
    is_facebook, is_twitter, is_gplus
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from snap_ego import Ego, adjacency, membership
from splits import SplitConfig, alter_roles, hide_edges

GRAPH_FEATURES = [
    "log_degree", "has_seed_nbr", "nbr_count", "nbr_frac", "nbr_seed_frac", "nbr_lift",
    "circle_cover", "two_hop_frac",
]
PROFILE_FEATURES = [
    "prof_sim_member", "prof_sim_nonmember", "prof_sim_diff", "prof_enrich",
    "prof_cat_diff_max", "prof_cat_diff_mean", "prof_sim_ego", "log_n_active",
]
CONTEXT_FEATURES = [
    "circle_rate", "log_circle_seed", "circle_sim_ego", "n_circles", "log_n_alters",
    "labeled_rate", "is_facebook", "is_twitter", "is_gplus",
]
FEATURES = GRAPH_FEATURES + PROFILE_FEATURES + CONTEXT_FEATURES
FEATURE_GROUPS = {
    "graph": GRAPH_FEATURES + CONTEXT_FEATURES,
    "profile": PROFILE_FEATURES + CONTEXT_FEATURES,
    "both": FEATURES,
}

# Columns that describe a row but must never be used as model inputs.
ID_COLUMNS = ["platform", "ego", "alter", "circle", "split", "role", "alter_labeled", "y"]


def feature_category(name: str, platform: str) -> str:
    """The category a profile feature belongs to, read from its name in .featnames.

    facebook  "education;school;id;anonymized feature 538" -> "education;school;id"
    twitter   "#python" -> "#",  "@jack" -> "@"
    gplus     "institution:ucsd" -> "institution"
    """
    if platform == "facebook":
        return name.split(";anonymized")[0]
    if platform == "twitter":
        return name[:1]
    if platform == "gplus":
        return name.split(":")[0]
    raise ValueError(f"unknown platform {platform!r}")


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, with 0 wherever den is 0."""
    num, den = np.broadcast_arrays(np.asarray(num, np.float64), np.asarray(den, np.float64))
    out = np.zeros(num.shape)
    np.divide(num, den, out=out, where=den != 0)
    return out


def _unit_rows(X: np.ndarray) -> np.ndarray:
    """Scale each row to length 1 (rows of zeros stay zero), for cosine similarity."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return _safe_div(X, norms)


def pair_features(
    ego: Ego, A: np.ndarray, M: np.ndarray, seed: np.ndarray, rows: np.ndarray
) -> dict[str, np.ndarray]:
    """Features for every (alter in `rows`, circle) pair of one ego.

    A     alter-by-alter adjacency (the full graph for Task A; the graph with hidden links
          removed for Task B)
    M     alter-by-circle membership; only the rows of seed alters are read
    seed  which alters' labels are visible
    rows  indices of the alters to build rows for; none of them may be a seed

    Returns a dict of flat arrays of length len(rows) * n_circles, in row-major order
    (all circles of the first alter, then all circles of the second, ...).
    """
    if seed[rows].any():
        raise ValueError("rows must not include seed alters")
    n, C = M.shape
    R = len(rows)

    # ---- labels the model may see -------------------------------------------------------
    S = seed.astype(np.float64)
    Ms = (M & seed[:, None]).astype(np.float64)       # seed members of each circle
    n_seed = S.sum()
    c_seed = Ms.sum(axis=0)                           # seed members per circle
    circle_rate = _safe_div(c_seed, n_seed)           # (C,)

    # ---- graph --------------------------------------------------------------------------
    Af = A.astype(np.float64)
    Ar = Af[rows]                                     # (R, n)
    deg = Ar.sum(axis=1)                              # (R,)
    nbr_seed = Ar @ S                                 # seed neighbors
    nbr_in = Ar @ Ms                                  # (R, C) neighbors in each circle
    two_hop_in = Ar @ (Af @ Ms)                       # length-2 paths into each circle
    two_hop_all = Ar @ (Af @ S)                       # length-2 paths to any seed
    nbr_seed_frac = _safe_div(nbr_in, nbr_seed[:, None])

    # ---- profile ------------------------------------------------------------------------
    F = ego.features.to_numpy(np.float64)             # (n, d), 0/1
    Fr = F[rows]
    ego_f = ego.ego_features.to_numpy(np.float64)
    non = (S[:, None] - Ms)                           # seed non-members of each circle
    mem_mean = _safe_div(Ms.T @ F, c_seed[:, None])   # (C, d) feature rates among members
    non_mean = _safe_div(non.T @ F, non.sum(axis=0)[:, None])

    Fr_u = _unit_rows(Fr)
    sim_mem = Fr_u @ _unit_rows(mem_mean).T           # (R, C)
    sim_non = Fr_u @ _unit_rows(non_mean).T
    n_active = Fr.sum(axis=1)
    enrich = _safe_div(Fr @ (mem_mean - non_mean).T, n_active[:, None])

    # Same similarity gap, one feature category at a time. Categories where the alter has
    # no active feature carry no information, so they are left out of the max and mean.
    cats = np.array([feature_category(c, ego.platform) for c in ego.features.columns])
    gap_sum = np.zeros((R, C))
    gap_max = np.full((R, C), -np.inf)
    n_cats = np.zeros((R, 1))
    for cat in np.unique(cats):
        cols = cats == cat
        active = Fr[:, cols].any(axis=1)[:, None]
        if not active.any():
            continue
        Fk = _unit_rows(Fr[:, cols])
        gap = Fk @ _unit_rows(mem_mean[:, cols]).T - Fk @ _unit_rows(non_mean[:, cols]).T
        gap_sum += np.where(active, gap, 0.0)
        gap_max = np.where(active, np.maximum(gap_max, gap), gap_max)
        n_cats += active
    cat_diff_mean = _safe_div(gap_sum, n_cats)
    cat_diff_max = np.where(np.isfinite(gap_max), gap_max, 0.0)

    ego_u = _unit_rows(ego_f[None, :])[0]
    sim_ego = Fr_u @ ego_u                            # (R,)
    circle_sim_ego = _unit_rows(mem_mean) @ ego_u     # (C,)

    # ---- assemble -----------------------------------------------------------------------
    def per_alter(x):  # (R,) -> (R*C,)
        return np.repeat(np.asarray(x, np.float64), C)

    def per_circle(x):  # (C,) -> (R*C,)
        return np.tile(np.asarray(x, np.float64), R)

    def per_pair(x):  # (R, C) -> (R*C,)
        return np.asarray(x, np.float64).reshape(-1)

    labeled_rate = _safe_div(M[seed].any(axis=1).sum(), n_seed)
    return {
        "log_degree": per_alter(np.log1p(deg)),
        "has_seed_nbr": per_alter(nbr_seed > 0),
        "nbr_count": per_pair(np.log1p(nbr_in)),
        "nbr_frac": per_pair(_safe_div(nbr_in, deg[:, None])),
        "nbr_seed_frac": per_pair(nbr_seed_frac),
        "nbr_lift": per_pair(_safe_div(nbr_seed_frac, circle_rate[None, :])),
        "circle_cover": per_pair(_safe_div(nbr_in, c_seed[None, :])),
        "two_hop_frac": per_pair(_safe_div(two_hop_in, two_hop_all[:, None])),
        "prof_sim_member": per_pair(sim_mem),
        "prof_sim_nonmember": per_pair(sim_non),
        "prof_sim_diff": per_pair(sim_mem - sim_non),
        "prof_enrich": per_pair(enrich),
        "prof_cat_diff_max": per_pair(cat_diff_max),
        "prof_cat_diff_mean": per_pair(cat_diff_mean),
        "prof_sim_ego": per_alter(sim_ego),
        "log_n_active": per_alter(np.log1p(n_active)),
        "circle_rate": per_circle(circle_rate),
        "log_circle_seed": per_circle(np.log1p(c_seed)),
        "circle_sim_ego": per_circle(circle_sim_ego),
        "n_circles": np.full(R * C, float(C)),
        "log_n_alters": np.full(R * C, np.log1p(n)),
        "labeled_rate": np.full(R * C, float(labeled_rate)),
        "is_facebook": np.full(R * C, float(ego.platform == "facebook")),
        "is_twitter": np.full(R * C, float(ego.platform == "twitter")),
        "is_gplus": np.full(R * C, float(ego.platform == "gplus")),
    }


def ego_rows(
    ego: Ego, split: str, min_circle_size: int, cfg: SplitConfig, A: np.ndarray | None = None
) -> pd.DataFrame:
    """The Task A table for one ego: one row per (non-seed alter, circle) pair.

    `A` defaults to the full graph. Pass the observed graph from hide_edges for Task B.
    """
    if A is None:
        A = adjacency(ego)
    M, names = membership(ego, min_circle_size)
    roles = alter_roles(ego, M, split, cfg)
    seed = roles == "seed"
    rows = np.flatnonzero(~seed)
    C = len(names)

    feats = pair_features(ego, A, M, seed, rows)
    alters = np.asarray(ego.alters, dtype=object)
    table = pd.DataFrame({
        "platform": ego.platform,
        "ego": ego.ego_id,
        "alter": np.repeat(alters[rows], C),
        "circle": np.tile(np.asarray(names, dtype=object), len(rows)),
        "split": split,
        "role": np.repeat(roles[rows], C),
        "alter_labeled": np.repeat(M[rows].any(axis=1), C),
        "y": M[rows].reshape(-1).astype(np.int8),
    })
    for name in FEATURES:
        table[name] = feats[name].astype(np.float32)
    return table


def build_task_a(
    egos_by_platform: dict[str, list[Ego]],
    splits: pd.DataFrame,
    min_circle_size: int,
    cfg: SplitConfig,
    hide_links: bool = False,
) -> pd.DataFrame:
    """The Task A table for every kept ego, for one split config.

    `splits` is the output of splits.ego_split for the same config. The `alter_labeled`
    column marks alters in at least one circle, for the labeled-only check. It comes from
    the true labels, so it is not a model input.

    hide_links=True builds the graph features from the graph with Task B's hidden links
    removed (splits.hide_edges), so a Task A model trained on it can feed Task B.
    """
    split_of = {(r.platform, r.ego): r.split for r in splits.itertuples()}
    frames = []
    for platform, egos in egos_by_platform.items():
        for ego in egos:
            A = hide_edges(ego, cfg)[0] if hide_links else None
            frames.append(ego_rows(ego, split_of[(platform, ego.ego_id)], min_circle_size, cfg, A))
    return pd.concat(frames, ignore_index=True)


def check_no_label_leak(ego: Ego, min_circle_size: int, cfg: SplitConfig, split: str = "train"):
    """Scramble the labels of every non-seed alter and confirm no feature changes.

    If a feature read a non-seed label (including the alter's own), it would change here.
    Raises AssertionError on a leak.
    """
    A = adjacency(ego)
    M, _ = membership(ego, min_circle_size)
    roles = alter_roles(ego, M, split, cfg)
    seed = roles == "seed"
    rows = np.flatnonzero(~seed)

    rng = np.random.default_rng(0)
    M_scrambled = M.copy()
    M_scrambled[rows] = rng.random((len(rows), M.shape[1])) < 0.5

    before = pair_features(ego, A, M, seed, rows)
    after = pair_features(ego, A, M_scrambled, seed, rows)
    for name in FEATURES:
        assert np.allclose(before[name], after[name]), f"{name} reads non-seed labels"
