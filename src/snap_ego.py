"""Load and preprocess the SNAP ego-network files (Social Circles).

Each ego network is stored as five files named after the ego's id:

    <ego>.edges      one edge per line: "u v" (links between two alters)
    <ego>.circles    one circle per line: "name<whitespace>member<whitespace>member ..."
    <ego>.feat       one alter per line: "node f1 f2 ... fk" (0/1 profile features)
    <ego>.egofeat    the ego's own features on one line: "f1 f2 ... fk"
    <ego>.featnames  one feature per line: "index name"

Terms used throughout:
    ego      the user at the center of a network
    alter    a friend of the ego (a node in the ego's network)
    circle   a user-defined group of alters, labeled by the ego
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Ego:
    """One ego network, loaded from its five files."""

    ego_id: str
    platform: str
    directed: bool
    alters: list[str]                      # alter ids that have a feature row
    edges: list[tuple[str, str]]           # alter-to-alter links, as listed in the file
    circles: dict[str, set[str]]           # circle name -> member ids (may include non-alters)
    features: pd.DataFrame                 # index = alter id, columns = feature names
    ego_features: pd.Series = field(repr=False)


def _lines(path: Path) -> list[str]:
    """Return the non-empty lines of a text file, without trailing newlines."""
    with path.open(encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def _feature_names(path: Path, n_features: int) -> list[str]:
    """Read feature names from a .featnames file and check the count matches the data."""
    names = []
    for line in _lines(path):
        _, _, name = line.partition(" ")
        names.append(name)
    if len(names) != n_features:
        raise ValueError(
            f"{path.name} lists {len(names)} features, but the .feat rows have {n_features}"
        )
    return names


def load_ego(folder: Path, ego_id: str, platform: str, directed: bool) -> Ego:
    """Load the five files for one ego network."""
    folder = Path(folder)

    feat_rows = [line.split() for line in _lines(folder / f"{ego_id}.feat")]
    alters = [row[0] for row in feat_rows]
    values = np.array([[int(x) for x in row[1:]] for row in feat_rows], dtype=np.int8)
    names = _feature_names(folder / f"{ego_id}.featnames", values.shape[1])
    features = pd.DataFrame(values, index=alters, columns=names)

    # Some ego files are empty or missing. Fall back to zeros: the ego's own features are
    # the same for every alter in that ego, so they cannot change within-ego rankings.
    egofeat_path = folder / f"{ego_id}.egofeat"
    egofeat_lines = _lines(egofeat_path) if egofeat_path.exists() else []
    if egofeat_lines:
        ego_values = [int(x) for x in egofeat_lines[0].split()]
        if len(ego_values) != len(names):
            raise ValueError(
                f"{egofeat_path.name} has {len(ego_values)} values, expected {len(names)}"
            )
    else:
        ego_values = [0] * len(names)
    ego_features = pd.Series(ego_values, index=names, name=ego_id)

    edges = [tuple(line.split()[:2]) for line in _lines(folder / f"{ego_id}.edges")]

    circles: dict[str, set[str]] = {}
    for line in _lines(folder / f"{ego_id}.circles"):
        name, *members = line.split()
        circles[name] = set(members)

    return Ego(ego_id, platform, directed, alters, edges, circles, features, ego_features)


def load_platform(folder: Path, platform: str, directed: bool) -> list[Ego]:
    """Load every ego network in one platform folder (for example data/facebook)."""
    folder = Path(folder)
    ego_ids = sorted(
        {p.name.removesuffix(".circles") for p in folder.glob("*.circles")}, key=int
    )
    return [load_ego(folder, ego_id, platform, directed) for ego_id in ego_ids]


# ---------------------------------------------------------------------------
# Matrices for one ego network
# ---------------------------------------------------------------------------

def adjacency(ego: Ego) -> np.ndarray:
    """Symmetric alter-by-alter adjacency matrix.

    Direction is ignored here on purpose: neighbor features treat any link as a
    connection. Edges whose endpoints lack a feature row are dropped.
    """
    index = {a: i for i, a in enumerate(ego.alters)}
    n = len(ego.alters)
    A = np.zeros((n, n), dtype=bool)
    for u, v in ego.edges:
        if u in index and v in index and u != v:
            A[index[u], index[v]] = True
            A[index[v], index[u]] = True
    return A


def membership(ego: Ego, min_circle_size: int = 1) -> tuple[np.ndarray, list[str]]:
    """Alter-by-circle 0/1 matrix M, where M[i, j] = 1 if alter i is in circle j.

    Only circles with at least `min_circle_size` members that have feature rows are kept.
    Members without a feature row are ignored.
    """
    index = {a: i for i, a in enumerate(ego.alters)}
    kept_names = []
    for name, members in ego.circles.items():
        in_network = {m for m in members if m in index}
        if len(in_network) >= min_circle_size:
            kept_names.append(name)

    M = np.zeros((len(ego.alters), len(kept_names)), dtype=bool)
    for j, name in enumerate(kept_names):
        for member in ego.circles[name]:
            if member in index:
                M[index[member], j] = True
    return M, kept_names


# ---------------------------------------------------------------------------
# Consistency checks
# ---------------------------------------------------------------------------

def check_ego(ego: Ego) -> dict:
    """Count mismatches between the five files, so problems show up before modeling."""
    alter_set = set(ego.alters)
    edge_nodes = {n for edge in ego.edges for n in edge}
    circle_nodes = set().union(*ego.circles.values()) if ego.circles else set()
    return {
        "ego": ego.ego_id,
        "alters": len(alter_set),
        "edges": len(ego.edges),
        "circles": len(ego.circles),
        "edge_nodes_without_features": len(edge_nodes - alter_set),
        "circle_members_without_features": len(circle_nodes - alter_set),
    }


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

@dataclass
class PreprocessConfig:
    """Cutoffs for preprocessing. Change these in one place and rerun the notebook."""

    min_circle_size: int = 3          # drop circles with fewer members than this
    min_labeled_alters: int = 10      # drop egos with fewer labeled alters than this
    max_alters_for_pairs: int = 3000  # skip O(n^2) pair checks above this size


def preprocess(egos: list[Ego], cfg: PreprocessConfig) -> tuple[list[Ego], pd.DataFrame]:
    """Apply the cutoffs and return the kept egos plus a log with one row per ego.

    The log records why each ego was kept or dropped, so every cutoff can be reported.
    """
    kept: list[Ego] = []
    rows = []
    for ego in egos:
        M, names = membership(ego, cfg.min_circle_size)
        labeled = int(M.any(axis=1).sum())

        if not names:
            reason = "no circles left after circle-size cutoff"
        elif labeled < cfg.min_labeled_alters:
            reason = "too few labeled alters"
        else:
            reason = ""
            kept.append(ego)

        rows.append({
            "ego": ego.ego_id,
            "alters": len(ego.alters),
            "circles_raw": len(ego.circles),
            "circles_kept": len(names),
            "labeled_alters": labeled,
            "kept": reason == "",
            "reason_dropped": reason,
        })
    return kept, pd.DataFrame(rows)


def alter_table(ego: Ego, A: np.ndarray, M: np.ndarray, names: list[str]) -> pd.DataFrame:
    """One row per alter: its degree and the circles it belongs to."""
    circle_lists = ["|".join(names[j] for j in np.flatnonzero(row)) for row in M]
    return pd.DataFrame({
        "ego": ego.ego_id,
        "alter": ego.alters,
        "degree": A.sum(axis=1),
        "n_circles": M.sum(axis=1),
        "circles": circle_lists,
    })


# ---------------------------------------------------------------------------
# Exploratory checks
# ---------------------------------------------------------------------------

def homophily(A: np.ndarray, M: np.ndarray) -> dict:
    """Edge rate for alter pairs that share a circle versus pairs that do not.

    Returns the raw counts too, so results can be pooled across egos and tested.
    """
    n = A.shape[0]
    M32 = M.astype(np.int32)
    share = (M32 @ M32.T) > 0
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    shared_pairs = share & upper
    other_pairs = (~share) & upper
    return {
        "pairs_shared": int(shared_pairs.sum()),
        "edges_shared": int(A[shared_pairs].sum()),
        "edge_rate_shared": float(A[shared_pairs].mean()) if shared_pairs.any() else np.nan,
        "pairs_not_shared": int(other_pairs.sum()),
        "edges_not_shared": int(A[other_pairs].sum()),
        "edge_rate_not_shared": float(A[other_pairs].mean()) if other_pairs.any() else np.nan,
    }


def profile_separation(ego: Ego, M: np.ndarray) -> float:
    """Average absolute gap in feature rates between circle members and non-members.

    For each circle, take each feature's mean among members minus its mean among
    non-members, then average the absolute gaps. Near zero means profiles do not
    separate the circle; larger values mean they do. Returns NaN if no circle has
    both members and non-members, or if the ego has no profile features.
    """
    F = ego.features.values.astype(float)
    if F.shape[1] == 0:  # a few Google+ egos have an empty featnames file
        return np.nan
    gaps = []
    for j in range(M.shape[1]):
        member = M[:, j]
        if member.any() and (~member).any():
            diff = F[member].mean(axis=0) - F[~member].mean(axis=0)
            gaps.append(np.abs(diff).mean())
    return float(np.mean(gaps)) if gaps else np.nan


def neighbor_circle_baseline(A: np.ndarray, M: np.ndarray) -> dict:
    """Predict each alter's top circle from its neighbors' circles, then score it.

    An alter is only scored if it has at least one neighbor and at least one label.
    Its own labels are never used to predict them.
    """
    counts = A.astype(np.int32) @ M.astype(np.int32)  # neighbors in each circle
    scored = (counts.sum(axis=1) > 0) & M.any(axis=1)
    if not scored.any():
        return {"scored_alters": 0, "top1_hit_rate": np.nan}
    predicted = counts.argmax(axis=1)
    hits = M[np.arange(M.shape[0]), predicted]
    return {"scored_alters": int(scored.sum()), "top1_hit_rate": float(hits[scored].mean())}


def most_frequent_baseline(M: np.ndarray) -> dict:
    """Predict the ego's most common circle for every labeled alter."""
    labeled = M.any(axis=1)
    if not labeled.any() or M.shape[1] == 0:
        return {"scored_alters": 0, "top1_hit_rate": np.nan}
    most = M.sum(axis=0).argmax()
    return {"scored_alters": int(labeled.sum()), "top1_hit_rate": float(M[labeled, most].mean())}
