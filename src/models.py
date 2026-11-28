"""Task A models: score every (alter, circle) row built by features.py.

Every model outputs a score per row; a higher score means "more likely in this circle".
An alter's predicted circle set is every circle whose score clears the threshold, and the
threshold is chosen on the val egos (`tune_thresholds`).

Models, from simplest to most flexible:

baselines (no training; read straight from the features)
    most_frequent   circle_rate: the circle's share of seed alters. Every alter gets the
                    same ranking of circles, so this is the ego's most-frequent circle.
    neighbor_vote   nbr_seed_frac: the share of the alter's seed neighbors in the circle.
                    The EDA version of this rule used every other alter's true label; this
                    one uses seed labels only, so it is the fair comparison.

shared models (one model for every ego; trained on `fit` rows of train egos)
    logreg_<group>  logistic regression on standardized features. Fast and interpretable,
                    but each feature acts on its own: it can't learn that profile similarity
                    matters more when the alter has few neighbors.
    hgb_<group>     gradient-boosted trees (scikit-learn HistGradientBoostingClassifier).
                    Learns feature interactions and thresholds; slower and less transparent.
    <group> is graph, profile, or both (see features.FEATURE_GROUPS).

per-ego model (the contrast)
    local_profile   inside each ego, one logistic regression per circle on the ego's raw
                    0/1 profile features, trained on the alters whose labels are visible in
                    that ego. It uses every profile detail, but it learns nothing across egos,
                    and it has few examples per circle.

Class imbalance: positives are 6-11% of rows, so the trained models weight the classes
equally (class_weight="balanced"). Their scores are then not probabilities, which is fine
because the threshold is tuned on val egos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_GROUPS
from snap_ego import Ego, membership
from splits import SplitConfig, alter_roles

BASELINES = {"most_frequent": "circle_rate", "neighbor_vote": "nbr_seed_frac"}
SHARED_MODELS = [f"{kind}_{group}" for kind in ("logreg", "hgb") for group in FEATURE_GROUPS]
KEYS = ["platform", "ego", "alter", "circle"]


def make_model(kind: str, random_state: int, balanced: bool = True):
    """An untrained model of the given kind.

    balanced=False leaves the classes unweighted, so predict_proba stays close to a real
    probability. Task B multiplies Task A scores, so it uses unweighted models.
    """
    class_weight = "balanced" if balanced else None
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight=class_weight, max_iter=2000),
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=1.0,
            early_stopping=False,  # its built-in split would mix rows of the same ego
            class_weight=class_weight,
            random_state=random_state,
        )
    raise ValueError(f"unknown model kind {kind!r}")


def training_rows(X: pd.DataFrame, labeled_only: bool = False) -> pd.DataFrame:
    """The rows the shared models train on: `fit` alters of train egos."""
    mask = (X["split"] == "train") & (X["role"] == "fit")
    if labeled_only:
        mask &= X["alter_labeled"]
    return X[mask]


def fit_shared(X: pd.DataFrame, random_state: int, labeled_only: bool = False,
               names: list[str] | None = None, balanced: bool = True) -> dict:
    """Train each shared model on the fit rows. Returns {name: fitted model}."""
    train = training_rows(X, labeled_only)
    fitted = {}
    for name in names or SHARED_MODELS:
        kind, group = name.split("_", 1)
        cols = FEATURE_GROUPS[group]
        fitted[name] = make_model(kind, random_state, balanced).fit(train[cols], train["y"])
    return fitted


def score_rows(X: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    """Score columns for every row of X: the baselines plus each fitted model.

    Returns the ID columns of X plus one score column per model.
    """
    out = X[["platform", "ego", "alter", "circle", "split", "role", "alter_labeled", "y"]].copy()
    for name, col in BASELINES.items():
        # Break ties (common for neighbor_vote, e.g. alters with no seed neighbors) by the
        # circle's size, which is what a person following the rule would do.
        tiebreak = X["circle_rate"] * 1e-6 if name == "neighbor_vote" else 0.0
        out[name] = (X[col] + tiebreak).astype(np.float32)
    for name, model in fitted.items():
        _, group = name.split("_", 1)
        out[name] = model.predict_proba(X[FEATURE_GROUPS[group]])[:, 1].astype(np.float32)
    return out


def local_profile_scores(ego: Ego, split: str, min_circle_size: int, cfg: SplitConfig,
                         C: float = 1.0) -> pd.DataFrame:
    """Per-ego, per-circle logistic regression on raw profile features.

    Trains on the alters whose labels are visible in this ego (seed, plus fit in train
    egos) and scores the non-seed alters, the same rows features.ego_rows builds. A circle
    whose training alters are all members or all non-members, or an ego with no profile
    features, gets the circle's training rate as a constant score.
    """
    M, names = membership(ego, min_circle_size)
    roles = alter_roles(ego, M, split, cfg)
    train = np.isin(roles, ["seed", "fit"])
    rows = np.flatnonzero(roles != "seed")
    F = ego.features.to_numpy(np.float32)

    scores = np.zeros((len(rows), len(names)), dtype=np.float32)
    for j in range(len(names)):
        y = M[train, j]
        if y.all() or not y.any() or F.shape[1] == 0:
            scores[:, j] = y.mean()
            continue
        model = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        model.fit(F[train], y)
        scores[:, j] = model.predict_proba(F[rows])[:, 1]

    alters = np.asarray(ego.alters, dtype=object)
    return pd.DataFrame({
        "platform": ego.platform,
        "ego": ego.ego_id,
        "alter": np.repeat(alters[rows], len(names)),
        "circle": np.tile(np.asarray(names, dtype=object), len(rows)),
        "local_profile": scores.reshape(-1),
    })


def add_local_profile(scored: pd.DataFrame, egos_by_platform: dict[str, list[Ego]],
                      splits: pd.DataFrame, min_circle_size: int,
                      cfg: SplitConfig) -> pd.DataFrame:
    """Add the local_profile score column to a table from score_rows."""
    split_of = {(r.platform, r.ego): r.split for r in splits.itertuples()}
    local = pd.concat([
        local_profile_scores(ego, split_of[(p, ego.ego_id)], min_circle_size, cfg)
        for p, egos in egos_by_platform.items() for ego in egos
    ], ignore_index=True)
    merged = scored.merge(local, on=KEYS, how="left", validate="one_to_one")
    assert merged["local_profile"].notna().all(), "local_profile missing for some rows"
    return merged


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """The score cutoff that maximizes F1 over all (alter, circle) pairs (micro-F1)."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def tune_thresholds(scored: pd.DataFrame, models: list[str],
                    per_platform: bool = False) -> dict[str, dict[str, float]]:
    """Thresholds chosen on the holdout rows of val egos: {model: {platform: threshold}}.

    per_platform=False gives one global threshold per model, repeated for every platform.
    per_platform=True tunes each platform on its own val egos. Twitter and Google+ have far
    more rows than Facebook, so a global threshold mostly fits them.
    """
    val = scored[(scored["split"] == "val") & (scored["role"] == "holdout")]
    platforms = sorted(scored["platform"].unique())
    out = {}
    for m in models:
        if per_platform:
            out[m] = {p: best_threshold(v["y"].to_numpy(), v[m].to_numpy())
                      for p, v in val.groupby("platform")}
        else:
            t = best_threshold(val["y"].to_numpy(), val[m].to_numpy())
            out[m] = {p: t for p in platforms}
    return out


def predict(scored: pd.DataFrame, model: str, thresholds: dict[str, dict[str, float]]) -> np.ndarray:
    """0/1 circle predictions for every row: score >= the row's platform threshold."""
    cutoff = scored["platform"].map(thresholds[model]).to_numpy()
    return (scored[model].to_numpy() >= cutoff).astype(np.int8)
