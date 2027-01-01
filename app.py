"""
Analyst dashboard (Phase 3 presentation layer).

    streamlit run app.py

Loads the serialised models and the feature table, then lets an analyst pick
a user-day, see its risk score, and read the feature-level justification.
Models are loaded from disk rather than retrained, which is the point of
serialising them in Phase 2 -- the dashboard starts in seconds.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config, explain

st.set_page_config(page_title="Insider Threat Explorer", layout="wide")

MODELS = config.ROOT / "models"


# --------------------------------------------------------------------------
@st.cache_resource
def load_models():
    rf_path = MODELS / "random_forest.joblib"
    if_path = MODELS / "isolation_forest.joblib"
    if not rf_path.exists():
        return None, None
    rf = joblib.load(rf_path)
    iso = joblib.load(if_path) if if_path.exists() else None
    return rf, iso


@st.cache_data
def load_table():
    if not config.FEATURE_TABLE.exists():
        return None
    return pd.read_parquet(config.FEATURE_TABLE)


@st.cache_resource
def build_shap(_rf_model):
    return explain.ShapExplainer(_rf_model)


@st.cache_resource
def build_lime(_rf_model, _bg: pd.DataFrame):
    return explain.LimeExplainer(_rf_model, _bg)


# --------------------------------------------------------------------------
st.title("Insider Threat Explorer")
st.caption(
    "Explainable detection over CERT v4.2. Risk scores carry a feature-level "
    "justification so an alert can be triaged rather than merely received."
)

bundle, iso_bundle = load_models()
df = load_table()

if df is None:
    st.error("No feature table found. Run Phase 1 first.")
    st.stop()
if bundle is None:
    st.error("No trained model found. Run Phase 2 first.")
    st.stop()

rf, cols = bundle["model"], bundle["features"]
threshold = float(bundle.get("threshold", 0.5))
X = df[cols]

if "risk" not in st.session_state:
    st.session_state.risk = rf.predict_risk(X)
risk = st.session_state.risk

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.header("Filters")
thr = st.sidebar.slider("Alert threshold", 0.0, 1.0, threshold, 0.01)
only_flagged = st.sidebar.checkbox("Show flagged user-days only", value=True)
show_labels = st.sidebar.checkbox("Reveal ground truth", value=False)

view = df[["user", "day"]].copy()
view["risk"] = risk
view["flagged"] = view["risk"] >= thr
if "is_malicious" in df.columns:
    view["is_malicious"] = df["is_malicious"].to_numpy()

shown = view[view["flagged"]] if only_flagged else view
shown = shown.sort_values("risk", ascending=False)

# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("User-days", f"{len(df):,}")
c2.metric("Flagged", f"{int(view['flagged'].sum()):,}")
c3.metric("Alert rate", f"{view['flagged'].mean()*100:.2f}%")
if "is_malicious" in view.columns and view["is_malicious"].sum():
    caught = int(view.loc[view["flagged"], "is_malicious"].sum())
    total = int(view["is_malicious"].sum())
    c4.metric("Recall at threshold", f"{caught}/{total}")

st.subheader("Risk distribution")
hist = np.histogram(risk, bins=40, range=(0, 1))
st.bar_chart(pd.DataFrame({"count": hist[0]}, index=np.round(hist[1][:-1], 3)))

# --------------------------------------------------------------------------
# Global importance
# --------------------------------------------------------------------------
st.subheader("Global feature importance")
shap_exp = build_shap(rf)


@st.cache_data
def global_importance():
    """
    Prefer the table Phase 3 already computed.

    Recomputing here would re-run TreeSHAP on every page load, which at the
    measured cost of roughly 0.4 s per row means several minutes before the
    rest of the page renders. The saved CSV is the same computation.
    """
    cached = config.DATA_PROCESSED / "shap_global_importance.csv"
    if cached.exists():
        return pd.read_csv(cached).head(15), True
    sample = X.sample(n=min(300, len(X)), random_state=config.RANDOM_SEED)
    return shap_exp.global_importance(sample).head(15), False


with st.spinner("Loading global feature importance..."):
    imp, from_cache = global_importance()

st.bar_chart(imp.set_index("feature")["mean_abs_shap"])
st.caption(
    "Mean absolute TreeSHAP value. This is what the model relies on overall, "
    "not why any single alert fired."
    + ("" if from_cache else "  (Computed on a 300-row sample; run Phase 3 for the full estimate.)")
)

# --------------------------------------------------------------------------
# Per-prediction explanation
# --------------------------------------------------------------------------
st.subheader("Explain a single user-day")

if shown.empty:
    st.info("No rows match the current filter. Lower the threshold.")
    st.stop()

options = shown.head(300)
labels_ = [
    f"{r.user}  |  {pd.Timestamp(r.day).date()}  |  risk {r.risk:.3f}"
    for r in options.itertuples(index=False)
]
choice = st.selectbox("Select", range(len(labels_)), format_func=lambda i: labels_[i])
row_idx = int(options.index[choice])

left, right = st.columns([1, 1])

with left:
    st.markdown("**SHAP contributions (top 8)**")
    pairs = shap_exp.explain_row(X, df.index.get_loc(row_idx), k=8)
    sdf = pd.DataFrame(pairs, columns=["feature", "contribution"])
    sdf["direction"] = np.where(sdf["contribution"] > 0, "raises risk", "lowers risk")
    st.dataframe(sdf, use_container_width=True, hide_index=True)
    st.caption(f"Base (expected) risk: {shap_exp.base_value():.4f}")

with right:
    st.markdown("**LIME explanation**")
    if st.button("Compute LIME (slow)"):
        bg = X.sample(n=min(2000, len(X)), random_state=config.RANDOM_SEED)
        lime_exp = build_lime(rf, bg)
        lpairs = lime_exp.explain_row(X, df.index.get_loc(row_idx), k=8)
        st.dataframe(
            pd.DataFrame(lpairs, columns=["condition", "weight"]),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "LIME perturbs the input and fits a local surrogate. Re-running "
            "can give a different set — that instability is measured in Phase 3."
        )
    else:
        st.caption("LIME takes a few seconds per prediction.")

st.markdown("**Raw feature values**")
detail = X.loc[[row_idx]].T.reset_index()
detail.columns = ["feature", "value"]
st.dataframe(detail, use_container_width=True, hide_index=True, height=320)

if show_labels and "is_malicious" in df.columns:
    truth = int(df.loc[row_idx, "is_malicious"])
    (st.error if truth else st.success)(
        f"Ground truth: {'MALICIOUS' if truth else 'benign'}  "
        f"(scenario {int(df.loc[row_idx, 'scenario'])})"
    )

st.divider()
st.caption(
    "CERT v4.2 is synthetic. This is a methodological proof of concept, not a "
    "production tool; deployment would require governance, transparency and "
    "proportionality review."
)
