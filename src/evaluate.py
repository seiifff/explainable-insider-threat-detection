"""Evaluation: metrics, curves, imbalance-strategy comparison, ablation.

Everything this module emits is written to outputs/tables and outputs/figures
and is stamped with data provenance, so that no synthetic-derived number can
be mistaken for a research finding.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config as C
from . import models as M


def metrics_at(y_true, scores, threshold: float = 0.5) -> dict:
    """Full metric set at a given decision threshold."""
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4) if len(set(y_true)) > 1 else float("nan"),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4) if len(set(y_true)) > 1 else float("nan"),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def best_f1_threshold(y_true, scores) -> float:
    """Threshold maximising F1 on the given scores (threshold tuning strategy)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    if len(thr) == 0:
        return 0.5
    return float(thr[int(np.nanargmax(f1[:-1]))])


# --------------------------------------------------------------- cross-validation
def cross_validate(df: pd.DataFrame, features=None) -> pd.DataFrame:
    """User-grouped CV for both detectors. Returns per-fold metrics."""
    rows = []
    for k, (tr, te) in enumerate(M.cv_folds(df), start=1):
        train_df, test_df = df.iloc[tr], df.iloc[te]
        if train_df["is_malicious"].sum() == 0 or test_df["is_malicious"].sum() == 0:
            continue
        fitted = M.train_both(train_df, features)
        Xte, yte, _ = M.X_y(test_df, fitted["features"])

        s_rf = M.score_rf(fitted["rf"], Xte)
        rows.append({"fold": k, "model": "RandomForest", **metrics_at(yte, s_rf, 0.5)})

        s_if = M.score_if(fitted["if"], Xte)
        thr_if = np.quantile(s_if, 1 - max(float(yte.mean()), 1e-4))
        rows.append({"fold": k, "model": "IsolationForest", **metrics_at(yte, s_if, thr_if)})
    return pd.DataFrame(rows)


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation per model across folds."""
    num = [c for c in cv.columns if c not in ("fold", "model")]
    g = cv.groupby("model")[num]
    out = g.mean().round(4).add_suffix("_mean").join(g.std().round(4).add_suffix("_std"))
    return out.reset_index()


# ------------------------------------------------------- imbalance strategy study
def compare_imbalance_strategies(train_df, test_df, features=None,
                                 val_df=None) -> pd.DataFrame:
    """Class weighting versus threshold tuning, compared empirically.

    The contextual report committed to testing these rather than assuming one.
    """
    Xtr, ytr, feats = M.X_y(train_df, features)
    Xte, yte, _ = M.X_y(test_df, feats)
    Xva, yva = (M.X_y(val_df, feats)[0], M.X_y(val_df, feats)[1]) if val_df is not None else (None, None)
    rows = []

    for label_, weight in [("No weighting", None), ("Class weighting (balanced)", "balanced")]:
        clf = M.train_rf(Xtr, ytr, {"class_weight": weight})
        s = M.score_rf(clf, Xte)
        rows.append({"strategy": f"{label_}, threshold 0.5", **metrics_at(yte, s, 0.5)})
        if Xva is not None and yva.sum() > 0:
            thr = best_f1_threshold(yva, M.score_rf(clf, Xva))
            rows.append({"strategy": f"{label_}, threshold tuned on validation",
                         **metrics_at(yte, s, thr)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- ablation
def ablation(train_df, test_df) -> pd.DataFrame:
    """Marginal contribution of each feature family."""
    configs = {
        "Frequency only": C.FREQUENCY_FEATURES,
        "Frequency + temporal": C.FREQUENCY_FEATURES + C.TEMPORAL_FEATURES,
        "All three families": C.ALL_FEATURES,
        "Without relational": C.FREQUENCY_FEATURES + C.TEMPORAL_FEATURES,
        "Relational only": C.RELATIONAL_FEATURES,
    }
    rows = []
    for name, feats in configs.items():
        feats = [f for f in feats if f in train_df.columns]
        if not feats:
            continue
        Xtr, ytr, _ = M.X_y(train_df, feats)
        Xte, yte, _ = M.X_y(test_df, feats)
        clf = M.train_rf(Xtr, ytr)
        s = M.score_rf(clf, Xte)
        rows.append({"feature_set": name, "n_features": len(feats), **metrics_at(yte, s, 0.5)})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- figures
def _stamp(fig, provenance: str):
    if provenance == "SYNTHETIC":
        fig.text(0.5, 0.5, "SYNTHETIC DATA\nNOT A RESEARCH RESULT",
                 fontsize=26, color="red", alpha=0.16, ha="center", va="center",
                 rotation=30, transform=fig.transFigure)


def plot_roc(y_true, scores_by_model: dict, provenance="", path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, s in scores_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    _stamp(fig, provenance)
    fig.tight_layout()
    path = path or C.FIGS / "roc_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_pr(y_true, scores_by_model: dict, provenance="", path=None):
    """Precision-recall is the more informative view at this base rate."""
    fig, ax = plt.subplots(figsize=(6, 5))
    base = float(np.mean(y_true))
    for name, s in scores_by_model.items():
        prec, rec, _ = precision_recall_curve(y_true, s)
        ap = average_precision_score(y_true, s)
        ax.plot(rec, prec, lw=2, label=f"{name} (AP = {ap:.3f})")
    ax.axhline(base, ls="--", c="k", lw=1, alpha=0.5, label=f"Base rate = {base:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    _stamp(fig, provenance)
    fig.tight_layout()
    path = path or C.FIGS / "pr_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_confusion(y_true, scores, threshold, title, provenance="", path=None):
    cm = confusion_matrix(y_true, (scores >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Pred benign", "Pred malicious"])
    ax.set_yticks([0, 1], ["True benign", "True malicious"])
    ax.set_title(title, fontsize=11)
    _stamp(fig, provenance)
    fig.tight_layout()
    path = path or C.FIGS / "confusion_matrix.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_threshold_tradeoff(y_true, scores, provenance="", path=None):
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(thr, prec[:-1], label="Precision", lw=2)
    ax.plot(thr, rec[:-1], label="Recall", lw=2)
    ax.plot(thr, f1[:-1], label="F1", lw=2, ls="--")
    if len(thr):
        best = thr[int(np.nanargmax(f1[:-1]))]
        ax.axvline(best, c="grey", ls=":", label=f"Best F1 at {best:.3f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision-recall trade-off across thresholds")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    _stamp(fig, provenance)
    fig.tight_layout()
    path = path or C.FIGS / "threshold_tradeoff.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def detector_overlap(y_true, s_rf, thr_rf, s_if, thr_if) -> dict:
    """Where do the two detectors agree and disagree? (report S7.4)"""
    p_rf = s_rf >= thr_rf
    p_if = s_if >= thr_if
    y = np.asarray(y_true).astype(bool)
    return {
        "flagged_by_both": int((p_rf & p_if).sum()),
        "flagged_by_rf_only": int((p_rf & ~p_if).sum()),
        "flagged_by_if_only": int((~p_rf & p_if).sum()),
        "true_positives_both": int((p_rf & p_if & y).sum()),
        "true_positives_rf_only": int((p_rf & ~p_if & y).sum()),
        "true_positives_if_only": int((~p_rf & p_if & y).sum()),
        "missed_by_both": int((~p_rf & ~p_if & y).sum()),
    }


def check_success_criteria(summary: dict) -> pd.DataFrame:
    rows = []
    for key, target in C.SUCCESS_CRITERIA.items():
        achieved = summary.get(key)
        if achieved is None:
            met = "not measured"
        elif key == "fpr":
            met = "Yes" if achieved <= target else "No"
        else:
            met = "Yes" if achieved >= target else "No"
        rows.append({
            "criterion": key,
            "target": (f"<= {target}" if key == "fpr" else f">= {target}"),
            "achieved": achieved if achieved is not None else "-",
            "met": met,
        })
    return pd.DataFrame(rows)


def save_table(df: pd.DataFrame, name: str, provenance: str = ""):
    path = C.TABLES / f"{name}.csv"
    if provenance:
        with open(path, "w") as fh:
            fh.write(f"# data_provenance: {provenance}\n")
            df.to_csv(fh, index=False)
    else:
        df.to_csv(path, index=False)
    return path


def save_json(obj: dict, name: str):
    path = C.TABLES / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path
