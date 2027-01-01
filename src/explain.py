"""Explanation layer: SHAP and LIME wrapped behind a single interface.

Two complementary techniques are used deliberately. SHAP is grounded in
cooperative game theory and satisfies local accuracy, missingness and
consistency, but is comparatively expensive. LIME is faster and model-agnostic
but fits a local surrogate and can be unstable between runs.

Because neither is a ground truth for the other, this module also measures:

  stability  - how much LIME's own output varies across random seeds
               (Jaccard similarity of the top-k feature sets)
  agreement  - how far SHAP and LIME concur on the same prediction
               (top-k overlap)

High agreement suggests both are recovering genuine model behaviour rather
than artefacts of their own machinery.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from . import config as C


# --------------------------------------------------------------------- SHAP
def build_shap(model, X_background=None):
    """TreeSHAP explainer. Polynomial time on tree ensembles, unlike KernelSHAP."""
    return shap.TreeExplainer(model, data=X_background,
                              feature_perturbation="tree_path_dependent"
                              if X_background is None else "interventional")


def shap_values_positive(explainer, X) -> np.ndarray:
    """Return SHAP values for the malicious class as an (n_samples, n_features) array.

    The shap API has returned several shapes across versions for binary
    classifiers (a list of two arrays, or a 3-D array with a trailing class
    axis). This normalises all of them.
    """
    sv = explainer.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        arr = sv[1] if len(sv) > 1 else sv[0]
    else:
        arr = np.asarray(sv)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return np.asarray(arr)


def expected_value_positive(explainer) -> float:
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = np.asarray(ev).ravel()
        return float(ev[1] if ev.size > 1 else ev[0])
    return float(ev)


def global_importance(shap_vals: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Mean absolute SHAP value per feature — the global ranking."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    return (pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True))


def local_shap(shap_vals: np.ndarray, features: list[str], idx: int) -> pd.DataFrame:
    """Signed per-feature contribution for one prediction."""
    row = shap_vals[idx]
    return (pd.DataFrame({"feature": features, "shap_value": row})
            .assign(abs_value=lambda d: d["shap_value"].abs())
            .sort_values("abs_value", ascending=False)
            .drop(columns="abs_value")
            .reset_index(drop=True))


def plot_shap_summary(shap_vals, X, features, provenance="", path=None, max_display=15):
    fig = plt.figure(figsize=(7.5, 6))
    shap.summary_plot(shap_vals, X, feature_names=features,
                      max_display=max_display, show=False)
    if provenance == "SYNTHETIC":
        fig.text(0.5, 0.5, "SYNTHETIC DATA", fontsize=30, color="red", alpha=0.15,
                 ha="center", va="center", rotation=30, transform=fig.transFigure)
    plt.title("Global feature importance (SHAP)", fontsize=12)
    plt.tight_layout()
    path = path or C.FIGS / "shap_summary.png"
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_shap_waterfall(local_df: pd.DataFrame, base_value: float, prediction: float,
                        title: str, provenance="", path=None, top_n=10):
    """Horizontal contribution plot for a single user-day."""
    d = local_df.head(top_n).iloc[::-1]
    colors = ["#c0392b" if v > 0 else "#2471a3" for v in d["shap_value"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(d) + 1.9))
    ax.barh(d["feature"], d["shap_value"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP contribution (positive pushes towards malicious)")
    ax.set_title(f"{title}\nbase = {base_value:.3f}, predicted risk = {prediction:.3f}",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    if provenance == "SYNTHETIC":
        fig.text(0.5, 0.5, "SYNTHETIC", fontsize=26, color="red", alpha=0.15,
                 ha="center", va="center", rotation=30, transform=fig.transFigure)
    fig.tight_layout()
    path = path or C.FIGS / "shap_waterfall.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# --------------------------------------------------------------------- LIME
def build_lime(X_train: np.ndarray, features: list[str], seed: int | None = None):
    return LimeTabularExplainer(
        training_data=X_train,
        feature_names=features,
        class_names=["benign", "malicious"],
        mode="classification",
        discretize_continuous=True,
        random_state=C.SEED if seed is None else seed,
    )


def local_lime(explainer, model, x_row: np.ndarray, features: list[str],
               num_features: int | None = None) -> pd.DataFrame:
    num_features = num_features or C.LIME_NUM_FEATURES
    exp = explainer.explain_instance(
        data_row=x_row,
        predict_fn=model.predict_proba,
        num_features=num_features,
        num_samples=C.LIME_NUM_SAMPLES,
    )
    pairs = exp.as_map()[1]  # contributions towards the malicious class
    return (pd.DataFrame({
        "feature": [features[i] for i, _ in pairs],
        "lime_weight": [w for _, w in pairs],
    }).assign(abs_w=lambda d: d["lime_weight"].abs())
      .sort_values("abs_w", ascending=False)
      .drop(columns="abs_w")
      .reset_index(drop=True))


# ------------------------------------------------------- stability & agreement
def _jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def lime_stability(model, X_train, x_row, features, runs=None, top_k=None) -> dict:
    """Repeat LIME under different seeds and measure top-k set agreement.

    Reported as the mean pairwise Jaccard similarity across runs. The project
    success criterion is >= 0.70.
    """
    runs = runs or C.STABILITY_RUNS
    top_k = top_k or C.TOP_K

    top_sets = []
    for r in range(runs):
        expl = build_lime(X_train, features, seed=C.SEED + r)
        df = local_lime(expl, model, x_row, features)
        top_sets.append(set(df["feature"].head(top_k)))

    sims = [_jaccard(top_sets[i], top_sets[j])
            for i in range(len(top_sets)) for j in range(i + 1, len(top_sets))]

    counts = pd.Series([f for s in top_sets for f in s]).value_counts()
    return {
        "runs": runs,
        "top_k": top_k,
        "mean_jaccard": round(float(np.mean(sims)), 4) if sims else float("nan"),
        "min_jaccard": round(float(np.min(sims)), 4) if sims else float("nan"),
        "max_jaccard": round(float(np.max(sims)), 4) if sims else float("nan"),
        "always_selected": counts[counts == runs].index.tolist(),
    }


def shap_lime_agreement(shap_local: pd.DataFrame, lime_local: pd.DataFrame,
                        top_k=None) -> dict:
    """Top-k overlap between the two explanation methods for one prediction."""
    top_k = top_k or C.TOP_K
    s = set(shap_local["feature"].head(top_k))
    l = set(lime_local["feature"].head(top_k))
    return {
        "top_k": top_k,
        "overlap_count": len(s & l),
        "overlap_fraction": round(len(s & l) / top_k, 4),
        "jaccard": round(_jaccard(s, l), 4),
        "shared_features": sorted(s & l),
        "shap_only": sorted(s - l),
        "lime_only": sorted(l - s),
    }


def agreement_over_sample(model, X_train, X_test, shap_vals, features,
                          indices, top_k=None, test_index=None) -> pd.DataFrame:
    """SHAP-LIME agreement across several predictions, not just one."""
    top_k = top_k or C.TOP_K
    lime_expl = build_lime(X_train, features)
    test_index = list(test_index) if test_index is not None else list(indices)
    rows = []
    for pos, t_idx in zip(indices, test_index):
        s_loc = local_shap(shap_vals, features, int(pos))
        l_loc = local_lime(lime_expl, model, X_test[int(t_idx)], features)
        rows.append({"index": int(t_idx), **shap_lime_agreement(s_loc, l_loc, top_k)})
    return pd.DataFrame(rows)
