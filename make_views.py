"""Render the Investigate and Model-performance views directly as images.

    python make_views.py

Produces into screenshots/:
    S2_dashboard_investigate.png
    S3_dashboard_performance.png

This bypasses Streamlit entirely. It loads the same serialised models and
scored test set the dashboard uses and renders the same content with
matplotlib, so the output is deterministic and requires no browser, no
websocket and no interaction. Written after the Streamlit radio widget
proved unreliable during report preparation.

Requires the pipeline to have been run at least once.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config as C          # noqa: E402
from src import explain as ex        # noqa: E402
from src import scoring as sc        # noqa: E402

SHOTS = ROOT / "screenshots"
SHOTS.mkdir(exist_ok=True)

NAVY, CORAL, SKY, GREY = "#1a2f6e", "#c0392b", "#4a90d9", "#5d6d7e"


def load():
    mp, sp = C.MODELS / "models.joblib", C.PROC / "test_scored.parquet"
    if not mp.exists() or not sp.exists():
        sys.exit("Run 'python run.py' first — models or scored data missing.")
    bundle = joblib.load(mp)
    scored = sc.add_severity(pd.read_parquet(sp))
    return bundle, scored


def table(ax, df, title, colours=None, fs=8.5):
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=10,
                 color=NAVY)
    t = ax.table(cellText=df.values, colLabels=df.columns,
                 cellLoc="left", loc="upper left",
                 colWidths=[0.45, 0.27, 0.28][:len(df.columns)])
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    t.scale(1, 1.55)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#d5dbe5")
        if r == 0:
            cell.set_facecolor("#e8ecf3")
            cell.set_text_props(weight="bold", color=NAVY)
        elif colours is not None and r - 1 < len(colours):
            cell.set_facecolor(colours[r - 1])


def investigate(bundle, scored):
    feats, prov = bundle["features"], bundle.get("provenance", "UNKNOWN")
    X = scored[feats].to_numpy(dtype=float)
    labels = scored["is_malicious"].to_numpy() if "is_malicious" in scored else None

    # Cap SHAP the same way the pipeline does.
    cap = getattr(C, "SHAP_MAX_SAMPLES", 4000)
    if len(X) > cap and labels is not None:
        rng = np.random.default_rng(C.SEED)
        pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        keep = np.concatenate([pos, rng.choice(neg, min(cap - len(pos), len(neg)),
                                               replace=False)])
        keep.sort()
    else:
        keep = np.arange(len(X))

    print(f"  computing SHAP over {len(keep):,} rows...")
    expl = ex.build_shap(bundle["rf"])
    sv = ex.shap_values_positive(expl, X[keep])
    base = ex.expected_value_positive(expl)

    order = np.argsort(-scored["risk_score"].to_numpy())
    pos_map = {int(o): i for i, o in enumerate(keep)}
    idx = next(int(i) for i in order if int(i) in pos_map)
    row = scored.iloc[idx]

    local = ex.local_shap(sv, feats, pos_map[idx])
    print("  computing LIME (about a minute)...")
    lime_expl = ex.build_lime(X[keep], feats)
    ll = ex.local_lime(lime_expl, bundle["rf"], X[idx], feats)
    agree = ex.shap_lime_agreement(local, ll)

    fig = plt.figure(figsize=(13.5, 8.6))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.9, 3.4, 0.75], hspace=0.32,
                  wspace=0.14)

    hdr = fig.add_subplot(gs[0, :]); hdr.axis("off")
    hdr.text(0, 0.86, "Explainable Insider Threat Detection", fontsize=17,
             fontweight="bold", color=NAVY)
    hdr.text(0, 0.55, "Investigate — per-prediction explanation", fontsize=10.5,
             color=GREY)
    band = row["severity"]
    hdr.text(0, 0.12,
             f"User {row['user']}   ·   {pd.Timestamp(row['day']).date()}   ·   "
             f"risk score {row['risk_score']:.4f}   ·   ",
             fontsize=10.5)
    hdr.text(0.415, 0.12, band.upper(), fontsize=11.5, fontweight="bold",
             color=CORAL)
    truth = ("Malicious (ground truth)" if row.get("is_malicious", 0) == 1
             else "Benign (ground truth)")
    hdr.text(0.56, 0.12, f"·   {truth}   ·   data source {prov}", fontsize=10.5,
             color=GREY)

    top = local.head(10).copy()
    top["observed"] = [f"{row[f]:.3f}" for f in top["feature"]]
    sd = pd.DataFrame({"feature": top["feature"],
                       "contribution": [f"{v:+.4f}" for v in top["shap_value"]],
                       "observed": top["observed"]})
    cols = ["#fdecea" if v > 0 else "#eaf1fb" for v in top["shap_value"]]
    table(fig.add_subplot(gs[1, 0]), sd, "SHAP contributions", cols)

    ld = ll.head(10).copy()
    shared = set(agree["shared_features"])
    lt = pd.DataFrame({"feature": ld["feature"],
                       "weight": [f"{v:+.4f}" for v in ld["lime_weight"]]})
    lcols = ["#e7f4ea" if f in shared else "#ffffff" for f in ld["feature"]]
    table(fig.add_subplot(gs[1, 1]), lt, "LIME corroboration", lcols)

    ftr = fig.add_subplot(gs[2, :]); ftr.axis("off")
    ftr.text(0, 0.72, f"Baseline risk {base:.3f}. Positive SHAP contributions push "
                      f"this user-day towards malicious; negative pull it back.",
             fontsize=9, color=GREY)
    ftr.text(0, 0.34, f"Top-{agree['top_k']} agreement between SHAP and LIME: "
                      f"{agree['overlap_fraction']:.0%}", fontsize=10.5,
             fontweight="bold", color=NAVY)
    if agree["shared_features"]:
        ftr.text(0, 0.02, "Both methods identify: " +
                 ", ".join(agree["shared_features"]), fontsize=9, color="#1e7a34")

    if prov == "SYNTHETIC":
        fig.text(0.5, 0.5, "SYNTHETIC DATA", fontsize=44, color="red", alpha=0.13,
                 ha="center", va="center", rotation=28)

    p = SHOTS / "S2_dashboard_investigate.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {p.name}")


def performance(bundle):
    prov = bundle.get("provenance", "UNKNOWN")
    figs = [("roc_curves.png", "ROC curves"),
            ("pr_curves.png", "Precision-recall curves"),
            ("confusion_matrix.png", "Confusion matrix"),
            ("threshold_tradeoff.png", "Threshold trade-off")]
    have = [(f, t) for f, t in figs if (C.FIGS / f).exists()]
    if not have:
        print("  no performance figures found; run 'python run.py' first")
        return

    fig = plt.figure(figsize=(13.5, 9.4))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.55, 3, 3], hspace=0.12,
                  wspace=0.08)
    hdr = fig.add_subplot(gs[0, :]); hdr.axis("off")
    hdr.text(0, 0.75, "Explainable Insider Threat Detection", fontsize=17,
             fontweight="bold", color=NAVY)
    hdr.text(0, 0.3, f"Model performance   ·   data source {prov}", fontsize=10.5,
             color=GREY)

    for i, (f, t) in enumerate(have[:4]):
        ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        ax.imshow(plt.imread(C.FIGS / f))
        ax.axis("off")
        ax.set_title(t, fontsize=10, color=NAVY, pad=6)

    p = SHOTS / "S3_dashboard_performance.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {p.name}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Rendering dashboard views directly (no browser required)")
    print("=" * 60)
    b, s = load()
    print(f"\n[1/2] Investigate view  ({len(s):,} scored user-days)")
    investigate(b, s)
    print("\n[2/2] Model performance view")
    performance(b)
    print(f"\nOutput: {SHOTS}")
