"""Train/validation/test splits, shared by Section 3 (modeling) and Section 4 (evaluation).

This module is the only place that decides what the model is allowed to see. Three things
are hidden, at three levels:

1. Whole egos (`ego_split`). Each ego goes to train, val, or test, separately per platform.
   Test egos are never seen in training, which tests the model on new users.
2. Alter labels inside an ego (`alter_roles`). In every ego, some alters keep their circle
   labels visible ("seed"). Features are built from seed labels only. The other alters are
   what the model predicts:
       seed     labels visible; used to build features, never scored
       fit      train egos only; training targets
       holdout  scored. In test egos this is the ego-level result; in train egos it is the
                within-ego result (the model has seen other alters of the same ego)
3. Links between alters (`hide_edges`). Task B hides a share of the links and asks the model
   to recover them, so every feature for Task B must be built from the remaining links.

Every function is deterministic. The random draws depend only on SplitConfig and the
platform and ego ids, so the same config gives the same split on any machine and in any
load order.

Results are averaged over several random splits (`repeat_configs`). Facebook has only 10
egos, so a single split puts just 2 of them in test, and one split's numbers can be luck.
"""

from __future__ import annotations

import dataclasses
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from snap_ego import Ego, adjacency, membership

SPLITS = ("train", "val", "test")
ROLES = ("seed", "fit", "holdout")


@dataclass(frozen=True)
class SplitConfig:
    """Split settings. Change them in one place and every split follows."""

    train_frac: float = 0.70         # share of each platform's egos used for training
    test_frac: float = 0.15          # share held out for test; validation gets the rest
    seed_frac: float = 0.5           # share of an ego's alters whose labels stay visible
    holdout_frac: float = 0.3        # train egos only: share of non-seed alters kept for the
                                     # within-ego result instead of training
    hidden_edge_frac: float = 0.2    # Task B: share of alter-to-alter links hidden
    random_state: int = 258


N_REPEATS = 5  # number of random splits every result is averaged over


def repeat_configs(cfg: SplitConfig, n: int = N_REPEATS) -> list[SplitConfig]:
    """The same settings with n different random seeds: cfg.random_state, +1, +2, ...

    Each config gives a different ego split, different seed alters, and different hidden
    links. Run every model on all of them and report the mean and spread.
    """
    return [dataclasses.replace(cfg, random_state=cfg.random_state + k) for k in range(n)]


def _rng(cfg: SplitConfig, *keys: str) -> np.random.Generator:
    """A random generator that depends only on the config and the given names."""
    return np.random.default_rng([cfg.random_state, *(zlib.crc32(k.encode()) for k in keys)])


def _round(x: float) -> int:
    """Round half up (Python's round() rounds 2.5 to 2)."""
    return int(np.floor(x + 0.5))


# ---------------------------------------------------------------------------
# 1. Ego-level split
# ---------------------------------------------------------------------------

def ego_split(egos_by_platform: dict[str, list[Ego]], cfg: SplitConfig) -> pd.DataFrame:
    """Assign each ego to train, val, or test, separately within each platform.

    Splitting per platform keeps the platform mix the same in every split, so Facebook's
    10 egos are not all drawn into one split by chance. Each split gets at least one ego.

    Returns one row per ego: platform, ego, split.
    """
    val_frac = 1.0 - cfg.train_frac - cfg.test_frac
    rows = []
    for platform in sorted(egos_by_platform):
        ids = sorted(e.ego_id for e in egos_by_platform[platform])
        n = len(ids)
        if n < 3:
            raise ValueError(f"{platform} has {n} egos; need at least 3 to split")
        n_test = max(1, _round(cfg.test_frac * n))
        n_val = max(1, _round(val_frac * n))
        n_train = n - n_test - n_val

        order = _rng(cfg, "ego_split", platform).permutation(n)
        labels = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
        for idx, split in zip(order, labels):
            rows.append({"platform": platform, "ego": ids[idx], "split": split})
    return pd.DataFrame(rows).sort_values(["platform", "split", "ego"], ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Alter roles inside one ego
# ---------------------------------------------------------------------------

def alter_roles(ego: Ego, M: np.ndarray, split: str, cfg: SplitConfig) -> np.ndarray:
    """Role of each alter, in the order of ego.alters: "seed", "fit", or "holdout".

    M is the alter-by-circle membership matrix from snap_ego.membership.

    A random `seed_frac` of all alters become seeds, whether or not they are in a circle.
    Then every circle that drew no seed member gets one random member as a seed, because
    no model can place alters in a circle with no known members.

    In train egos, the non-seed alters are split into "fit" (training targets) and
    "holdout" (the within-ego result). In val and test egos, every non-seed alter is
    "holdout".
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    n = len(ego.alters)
    rng = _rng(cfg, "alter_roles", ego.platform, ego.ego_id)

    seed = np.zeros(n, dtype=bool)
    seed[rng.permutation(n)[: _round(cfg.seed_frac * n)]] = True
    for j in range(M.shape[1]):
        members = np.flatnonzero(M[:, j])
        if members.size and not seed[members].any():
            seed[rng.choice(members)] = True

    roles = np.full(n, "holdout")
    roles[seed] = "seed"
    if split == "train":
        rest = np.flatnonzero(~seed)
        rest = rest[rng.permutation(rest.size)]
        roles[rest[_round(cfg.holdout_frac * rest.size):]] = "fit"
    return roles


def alter_role_table(
    egos_by_platform: dict[str, list[Ego]],
    splits: pd.DataFrame,
    min_circle_size: int,
    cfg: SplitConfig,
) -> pd.DataFrame:
    """One row per alter: platform, ego, alter, split, role.

    `splits` is the output of ego_split. `min_circle_size` must match the preprocessing
    cutoff, so the circles used here are the circles the models see.
    """
    split_of = {(r.platform, r.ego): r.split for r in splits.itertuples()}
    frames = []
    for platform, egos in egos_by_platform.items():
        for ego in egos:
            split = split_of[(platform, ego.ego_id)]
            M, _ = membership(ego, min_circle_size)
            frames.append(pd.DataFrame({
                "platform": platform,
                "ego": ego.ego_id,
                "alter": ego.alters,
                "split": split,
                "role": alter_roles(ego, M, split, cfg),
            }))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Hidden links for Task B
# ---------------------------------------------------------------------------

def hide_edges(ego: Ego, cfg: SplitConfig) -> tuple[np.ndarray, np.ndarray]:
    """Hide a random `hidden_edge_frac` of the links between alters.

    Links are treated as undirected, as in snap_ego.adjacency.

    Returns:
        A_observed  alter-by-alter adjacency with the hidden links removed. Every Task B
                    feature, including the Task A features Task B uses, must be built from
                    this matrix and not from the full graph.
        hidden      (k, 2) array of alter index pairs (i < j) that were removed. These are
                    the positives Task B tries to recover.
    """
    A = adjacency(ego)
    i, j = np.nonzero(np.triu(A, k=1))
    rng = _rng(cfg, "hide_edges", ego.platform, ego.ego_id)
    pick = rng.choice(i.size, size=_round(cfg.hidden_edge_frac * i.size), replace=False)
    hidden = np.column_stack([i[pick], j[pick]])

    A_observed = A.copy()
    A_observed[hidden[:, 0], hidden[:, 1]] = False
    A_observed[hidden[:, 1], hidden[:, 0]] = False
    return A_observed, hidden
