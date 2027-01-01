"""
Phase 3 entry point: generate explanations and measure their quality.

    python run_phase3.py                  # defaults
    python run_phase3.py --n-rows 40      # explain more predictions
    python run_phase3.py --skip-lime      # SHAP only (much faster)

Outputs:
    data/processed/phase3_results.json
    data/processed/phase3_results.md          <- paste into the thesis
    data/processed/shap_global_importance.csv
    figures/shap_global_importance.png
    figures/shap_waterfall_row<N>.png
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, explain
from src.io_utils import LOG

FIGURES = config.ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
MODELS = config.ROOT / "models"


def plot_global(imp: pd.DataFrame, top: int = 20) -> None:
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(d))))
    ax.barh(d["feature"], d["mean_abs_shap"], color="#4472a8")
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"Global feature importance (top {top})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_global_importance.png", dpi=160)
    plt.close(fig)


def plot_waterfall(pairs: list[tuple[str, float]], base: float,
                   risk: float, row: int) -> None:
    names = [p[0] for p in pairs][::-1]
    vals = [p[1] for p in pairs][::-1]
    colors = ["#c0504d" if v > 0 else "#4472a8" for v in vals]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(names))))
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="#666", linewidth=0.8)
    ax.set_xlabel("SHAP contribution toward 'malicious'")
    ax.set_title(f"Row {row}  |  base {base:.3f}  ->  risk {risk:.3f}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"shap_waterfall_row{row}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rows", type=int, default=20,
                    help="predictions to explain and measure")
    ap.add_argument("--n-stability", type=int, default=5,
                    help="rows to run the LIME stability test on")
    ap.add_argument("--skip-lime", action="store_true")
    ap.add_argument("--background", type=int, default=2000,
                    help="rows used as the LIME training reference")
    ap.add_argument("--sample", type=int, default=20000,
                    help="rows sampled for global SHAP importance. TreeSHAP cost "
                         "scales with tree depth, and an unweighted forest on a "
                         "highly imbalanced table grows deep trees, so running "
                         "the full table is impractical. Global importance is a "
                         "mean over rows, so a sample estimates it reliably.")
    args = ap.parse_args()

    bundle_path = MODELS / "random_forest.joblib"
    if not bundle_path.exists():
        raise SystemExit("No trained model. Run Phase 2 first.")

    bundle = joblib.load(bundle_path)
    rf, cols = bundle["model"], bundle["features"]
    df = pd.read_parquet(config.FEATURE_TABLE)
    X = df[cols]

    LOG.info("=" * 62)
    LOG.info("Phase 3  |  rows=%d  features=%d  model arm=%s",
             len(df), len(cols), bundle.get("arm", "?"))
    LOG.info("=" * 62)

    t0 = time.time()
    risk = rf.predict_risk(X)

    # ---- SHAP: global ----
    n_sample = min(args.sample, len(X))
    LOG.info("Computing TreeSHAP global importance on %d sampled rows "
             "(of %d) ...", n_sample, len(X))
    shap_exp = explain.ShapExplainer(rf)

    X_sample = X.sample(n=n_sample, random_state=config.RANDOM_SEED)
    t_shap = time.time()
    imp = shap_exp.global_importance(X_sample)
    shap_seconds = time.time() - t_shap
    LOG.info("  TreeSHAP took %.1fs for %d rows (%.2f ms/row)",
             shap_seconds, n_sample, 1000 * shap_seconds / n_sample)
    LOG.info("  full-table extrapolation: ~%.0f minutes",
             shap_seconds / n_sample * len(X) / 60)

    imp.to_csv(config.DATA_PROCESSED / "shap_global_importance.csv", index=False)
    plot_global(imp)
    LOG.info("Top 5 global features:")
    for _, r in imp.head(5).iterrows():
        LOG.info("   %-32s %.5f", r["feature"], r["mean_abs_shap"])

    # ---- rows to explain ----
    rows = explain.sample_rows(df, risk, n=args.n_rows)
    base = shap_exp.base_value()

    local = []
    for r in rows[: min(3, len(rows))]:
        pairs = shap_exp.explain_row(X, int(r))
        plot_waterfall(pairs, base, float(risk[r]), int(r))
        local.append({"row": int(r), "risk": float(risk[r]),
                      "is_malicious": int(df["is_malicious"].iloc[r]),
                      "shap_top": pairs})

    results = {
        "shap_sample_rows": n_sample,
        "shap_seconds_for_sample": round(shap_seconds, 1),
        "shap_ms_per_row": round(1000 * shap_seconds / n_sample, 2),
        "shap_full_table_estimate_minutes": round(shap_seconds / n_sample * len(df) / 60, 1),
        "n_rows_explained": len(rows),
        "model_arm": bundle.get("arm"),
        "shap_base_value": base,
        "global_top20": imp.head(20).to_dict("records"),
        "local_examples": local,
    }

    # ---- LIME: stability and agreement ----
    if not args.skip_lime:
        LOG.info("")
        LOG.info("Building LIME explainer (background=%d rows) ...", args.background)
        bg = X.sample(n=min(args.background, len(X)),
                      random_state=config.RANDOM_SEED)
        lime_exp = explain.LimeExplainer(rf, bg)

        stab_rows = rows[: args.n_stability]
        LOG.info("Stability: %d LIME runs on each of %d rows "
                 "(this is the slow part) ...", explain.STABILITY_RUNS, len(stab_rows))

        stabs, agrees = [], []
        for n, r in enumerate(stab_rows, 1):
            s = explain.lime_stability(lime_exp, X, int(r))
            a = explain.shap_lime_agreement(shap_exp, lime_exp, X, int(r))
            s["row"], a["row"] = int(r), int(r)
            stabs.append(s)
            agrees.append(a)
            LOG.info("  row %-7d jaccard=%.3f  shap/lime overlap=%d/%d",
                     int(r), s["mean_jaccard"], a["overlap"], a["top_k"])

        mean_stab = float(np.mean([s["mean_jaccard"] for s in stabs]))
        mean_agree = float(np.mean([a["overlap"] for a in agrees]))

        results["stability"] = {
            "mean_jaccard": mean_stab,
            "target": 0.70,
            "met": bool(mean_stab >= 0.70),
            "per_row": stabs,
        }
        results["agreement"] = {
            "mean_overlap_of_top5": mean_agree,
            "mean_jaccard": float(np.mean([a["jaccard"] for a in agrees])),
            "per_row": agrees,
        }

    elapsed = time.time() - t0
    results["runtime_seconds"] = round(elapsed, 1)
    (config.DATA_PROCESSED / "phase3_results.json").write_text(
        json.dumps(results, indent=2))

    # ---- markdown ----
    md = [
        "# Phase 3 results — explanation layer",
        "",
        f"- model: {bundle.get('arm')}  |  rows explained: {len(rows)}  "
        f"|  runtime: {elapsed:.1f}s",
        f"- SHAP base value (expected risk): {base:.4f}",
        f"- TreeSHAP: {n_sample:,} sampled rows in {shap_seconds:.1f}s "
        f"({1000*shap_seconds/n_sample:.2f} ms/row); full table would take "
        f"approximately {shap_seconds/n_sample*len(df)/60:.0f} minutes",
        "",
        "## Global feature importance (TreeSHAP, top 15)",
        "",
        "| Rank | Feature | mean \\|SHAP\\| |",
        "|---|---|---|",
    ]
    for i, r in enumerate(imp.head(15).itertuples(index=False), 1):
        md.append(f"| {i} | `{r.feature}` | {r.mean_abs_shap:.5f} |")

    if "stability" in results:
        st, ag = results["stability"], results["agreement"]
        md += [
            "",
            "## Explanation quality",
            "",
            "| Measure | Value | Target | Met |",
            "|---|---|---|---|",
            f"| LIME stability (mean pairwise Jaccard, top-5, "
            f"{explain.STABILITY_RUNS} seeds) | {st['mean_jaccard']:.3f} | "
            f">= 0.70 | {'yes' if st['met'] else 'NO'} |",
            f"| SHAP–LIME agreement (mean overlap of top-5) | "
            f"{ag['mean_overlap_of_top5']:.2f} / 5 | — | — |",
            "",
            "> Stability is measured by re-running LIME on an identical input",
            "> with different random seeds. Values well below 1.0 mean the",
            "> explanation shown to an analyst depends partly on chance, which",
            "> is a limitation to report rather than tune away.",
        ]

    md += [
        "",
        "## Figures",
        "",
        "- `figures/shap_global_importance.png`",
        "- `figures/shap_waterfall_row*.png`",
    ]
    (config.DATA_PROCESSED / "phase3_results.md").write_text("\n".join(md))

    LOG.info("")
    LOG.info("=" * 62)
    LOG.info("Phase 3 complete in %.1fs", elapsed)
    if "stability" in results:
        LOG.info("  LIME stability (Jaccard) : %.3f  target >= 0.70  %s",
                 results["stability"]["mean_jaccard"],
                 "MET" if results["stability"]["met"] else "NOT MET")
        LOG.info("  SHAP-LIME top-5 overlap  : %.2f / 5",
                 results["agreement"]["mean_overlap_of_top5"])
    LOG.info("  results -> data/processed/phase3_results.md")
    LOG.info("  figures -> figures/")
    LOG.info("=" * 62)


if __name__ == "__main__":
    main()
