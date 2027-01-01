"""Model training: supervised Random Forest and unsupervised Isolation Forest.

Both detectors are wrapped behind a common interface returning a normalised
risk score in [0, 1], so downstream evaluation and explanation code does not
need to know which model produced a score.

Splitting is by USER via GroupKFold / GroupShuffleSplit. This is the single
most important methodological control in the pipeline: a user-day level split
would place the same malicious actor's behaviour in both train and test folds,
producing inflated and meaningless metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import config as C


def split_by_user(df: pd.DataFrame, test_size: float | None = None, seed: int | None = None):
    """Single held-out split, grouped by user."""
    test_size = C.TEST_SIZE if test_size is None else test_size
    seed = C.SEED if seed is None else seed
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, df["is_malicious"], groups=df["user"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def cv_folds(df: pd.DataFrame, n_splits: int | None = None):
    """User-grouped CV fold indices."""
    n_splits = C.N_SPLITS if n_splits is None else n_splits
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(df, df["is_malicious"], groups=df["user"]))


def X_y(df: pd.DataFrame, features: list[str] | None = None):
    features = features or C.ALL_FEATURES
    features = [f for f in features if f in df.columns]
    return df[features].to_numpy(dtype=float), df["is_malicious"].to_numpy(dtype=int), features


# ------------------------------------------------------------------ supervised
def train_rf(X, y, params: dict | None = None) -> RandomForestClassifier:
    p = dict(C.RF_PARAMS)
    if params:
        p.update(params)
    clf = RandomForestClassifier(**p)
    clf.fit(X, y)
    return clf


def score_rf(clf: RandomForestClassifier, X) -> np.ndarray:
    """Probability of the malicious class, already in [0, 1]."""
    return clf.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- unsupervised
def train_if(X, contamination=None, params: dict | None = None) -> IsolationForest:
    p = dict(C.IF_PARAMS)
    if contamination is not None:
        p["contamination"] = contamination
    if params:
        p.update(params)
    det = IsolationForest(**p)
    det.fit(X)
    return det


def score_if(det: IsolationForest, X) -> np.ndarray:
    """Map decision_function to a risk score where higher means more anomalous.

    decision_function is positive for inliers and negative for outliers, so it
    is negated and min-max normalised to align with the RF score convention.
    """
    raw = -det.decision_function(X)
    lo, hi = raw.min(), raw.max()
    if hi - lo < 1e-12:
        return np.zeros_like(raw)
    return (raw - lo) / (hi - lo)


# -------------------------------------------------------------------- training
def train_both(train_df: pd.DataFrame, features: list[str] | None = None):
    """Fit both detectors on the training split.

    Isolation Forest is fitted on the training set unsupervised. Its
    contamination is set to the observed base rate rather than left at 'auto',
    which materially improves its operating point on data this imbalanced.
    """
    Xtr, ytr, feats = X_y(train_df, features)
    rf = train_rf(Xtr, ytr)
    base_rate = float(ytr.mean())
    contam = min(max(base_rate, 1e-4), 0.5) if base_rate > 0 else "auto"
    iso = train_if(Xtr, contamination=contam)
    return {"rf": rf, "if": iso, "features": feats, "contamination": contam}
