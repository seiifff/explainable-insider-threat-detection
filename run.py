"""End-to-end pipeline runner.

    python run.py --synthetic     # development harness, no real data needed
    python run.py                 # against CERT r4.2 unpacked in data/raw
    python run.py --quick         # skip stability + agreement (slow steps)

Produces, into outputs/:

  tables/  ingestion_stats, feature_stats, cv_results, cv_summary,
           imbalance_comparison, ablation, shap_global_importance,
           detector_overlap, lime_stability, shap_lime_agreement,
           severity_distribution, success_criteria, alert_reports
  figures/ roc_curves, pr_curves, confusion_matrix, threshold_tradeoff,
           shap_summary, shap_waterfall_*
  models/  serialised classifiers for the dashboard

Every artefact is stamped with data provenance so that results generated from
the synthetic harness can never be mistaken for research findings.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src import evaluate as ev
from src import explain as ex
from src import features as F
from src import ingest
from src import models as M
from src import scoring as sc


def banner(msg: str):
    print(f"\n{'=' * 66}\n  {msg}\n{'=' * 66}")


def main():
    ap = argparse.ArgumentParser(description="Explainable insider threat detection pipeline")
    ap.add_argument("--synthetic", action="store_true",
                    help="generate synthetic CERT-schema data first (development only)")
    ap.add_argument("--quick", action="store_true",
                    help="skip LIME stability and multi-instance agreement")
    ap.add_argument("--n-reports", type=int, default=10,
                    help="number of structured alert reports to export")
    args = ap.parse_args()

    t0 = time.time()
    manifest = {"started": datetime.now().isoformat(timespec="seconds"),
                "seed": C.SEED, "args": vars(args)}

    # ---------------------------------------------------------- 0. synthetic
    if args.synthetic:
        banner("0. Generating synthetic development data")
        from src import synth
        counts = synth.generate()
        for k, v in counts.items():
            print(f"   {k:16s} {v:>10,} rows")
        print("\n   WARNING: synthetic data. Metrics below are NOT research findings.")

    # ------------------------------------------------------------ 1. ingest
    banner("1. Ingesting log streams")
    data = ingest.load_all()
    prov = data["stats"]["provenance"]
    for k, v in data["stats"].items():
        print(f"   {k:28s} {v}")
    ev.save_json(data["stats"], "ingestion_stats")
    manifest["provenance"] = prov

    # ----------------------------------------------------------- 2. features
    banner("2. Engineering features")
    df, fstats = F.build(data)
    for k, v in fstats.items():
        print(f"   {k:28s} {v}")
    df.to_parquet(C.PROC / "features.parquet", index=False)
    ev.save_json(fstats, "feature_stats")

    if df["is_malicious"].sum() == 0:
        raise SystemExit("No positive labels found — check insiders.csv / answers/.")

    # --------------------------------------------------- 3. cross-validation
    banner("3. Cross-validation (user-grouped)")
    cv = ev.cross_validate(df)
    if len(cv):
        summary = ev.summarise_cv(cv)
        print(summary.to_string(index=False))
        ev.save_table(cv, "cv_results", prov)
        ev.save_table(summary, "cv_summary", prov)
    else:
        print("   Insufficient positives per fold; skipping CV.")
        summary = pd.DataFrame()

    # ------------------------------------------------- 4. held-out evaluation
    banner("4. Held-out evaluation")
    train_full, test_df = M.split_by_user(df)
    # Validation split (by user) for threshold selection. Selecting a threshold
    # on the test set and scoring on it inflates F1.
    train_df, val_df = M.split_by_user(train_full, test_size=C.VAL_SIZE,
                                       seed=C.SEED + 1)
    fitted = M.train_both(train_df)
    feats = fitted["features"]
    Xtr, ytr, _ = M.X_y(train_df, feats)
    Xte, yte, _ = M.X_y(test_df, feats)

    s_rf = M.score_rf(fitted["rf"], Xte)
    s_if = M.score_if(fitted["if"], Xte)
    thr_if = float(np.quantile(s_if, 1 - max(float(yte.mean()), 1e-4)))

    Xva, yva, _ = M.X_y(val_df, feats)
    m_rf = ev.metrics_at(yte, s_rf, 0.5)
    m_if = ev.metrics_at(yte, s_if, thr_if)
    if yva.sum() > 0:
        thr_best = ev.best_f1_threshold(yva, M.score_rf(fitted["rf"], Xva))
        print(f"   Threshold {thr_best:.4f} selected on validation "
              f"({len(val_df):,} user-days, {int(yva.sum())} positive)")
    else:
        thr_best = 0.5
        print("   Validation split contains no positives; retaining default "
              "threshold 0.5. Reported tuned figures are not meaningful.")
    m_rf_tuned = ev.metrics_at(yte, s_rf, thr_best)

    held = pd.DataFrame([
        {"model": "RandomForest (0.5)", **m_rf},
        {"model": "RandomForest (val-tuned threshold)", **m_rf_tuned},
        {"model": "IsolationForest", **m_if},
    ])
    print(held.to_string(index=False))
    ev.save_table(held, "heldout_results", prov)

    ev.plot_roc(yte, {"Random Forest": s_rf, "Isolation Forest": s_if}, prov)
    ev.plot_pr(yte, {"Random Forest": s_rf, "Isolation Forest": s_if}, prov)
    ev.plot_confusion(yte, s_rf, 0.5, "Random Forest, threshold 0.5", prov)
    ev.plot_threshold_tradeoff(yte, s_rf, prov)

    overlap = ev.detector_overlap(yte, s_rf, 0.5, s_if, thr_if)
    print("\n   Detector overlap:", overlap)
    ev.save_json(overlap, "detector_overlap")

    # ------------------------------------------------- 5. imbalance strategies
    banner("5. Class weighting versus threshold tuning")
    imb = ev.compare_imbalance_strategies(train_df, test_df, val_df=val_df)
    print(imb[["strategy", "precision", "recall", "f1", "fpr"]].to_string(index=False))
    ev.save_table(imb, "imbalance_comparison", prov)

    # ------------------------------------------------------------ 6. ablation
    banner("6. Ablation over feature families")
    abl = ev.ablation(train_df, test_df)
    print(abl[["feature_set", "n_features", "precision", "recall", "f1", "fpr"]]
          .to_string(index=False))
    ev.save_table(abl, "ablation", prov)

    # ------------------------------------------------------------ 7. SHAP
    banner("7. SHAP explanations")
    shap_expl = ex.build_shap(fitted["rf"])

    # Cap the explained set: TreeSHAP over the full test set exhausts memory.
    # All positives retained plus a seeded sample of negatives.
    if len(Xte) > C.SHAP_MAX_SAMPLES:
        rng = np.random.default_rng(C.SEED)
        pos_idx = np.flatnonzero(yte == 1)
        neg_idx = np.flatnonzero(yte == 0)
        n_neg = max(C.SHAP_MAX_SAMPLES - len(pos_idx), 0)
        keep = np.concatenate([pos_idx, rng.choice(neg_idx,
                               size=min(n_neg, len(neg_idx)), replace=False)])
        keep.sort()
        print(f"   SHAP computed on {len(keep):,} of {len(Xte):,} test rows "
              f"(all {len(pos_idx)} positives + {len(keep)-len(pos_idx):,} sampled negatives)")
    else:
        keep = np.arange(len(Xte))

    X_shap = Xte[keep]
    sv = ex.shap_values_positive(shap_expl, X_shap)
    base = ex.expected_value_positive(shap_expl)
    gi = ex.global_importance(sv, feats)
    print(gi.head(10).to_string(index=False))
    ev.save_table(gi, "shap_global_importance", prov)
    ex.plot_shap_summary(sv, X_shap, feats, prov)

    shap_pos = {int(o): i for i, o in enumerate(keep)}
    order = np.argsort(-s_rf)
    ranked = [int(i) for i in order if int(i) in shap_pos][:3]
    for rank, idx in enumerate(ranked, start=1):
        loc = ex.local_shap(sv, feats, shap_pos[idx])
        ex.plot_shap_waterfall(
            loc, base, float(s_rf[idx]),
            f"{test_df.iloc[idx]['user']} on {pd.Timestamp(test_df.iloc[idx]['day']).date()}",
            prov, path=C.FIGS / f"shap_waterfall_{rank}.png")

    # ------------------------------------------------------------- 8. LIME
    banner("8. LIME, stability and agreement")
    lime_expl = ex.build_lime(Xtr, feats)
    top_idx = ranked[0] if ranked else int(order[0])
    lime_loc = ex.local_lime(lime_expl, fitted["rf"], Xte[top_idx], feats)

    if args.quick:
        print("   --quick: skipping stability and multi-instance agreement.")
        stab, agree = {}, pd.DataFrame()
    else:
        stab = ex.lime_stability(fitted["rf"], Xtr, Xte[top_idx], feats)
        print(f"   LIME stability (mean Jaccard over {stab['runs']} runs): "
              f"{stab['mean_jaccard']}")
        ev.save_json(stab, "lime_stability")

        sample = [int(i) for i in order if int(i) in shap_pos][:15]
        agree = ex.agreement_over_sample(fitted["rf"], Xtr, Xte, sv, feats,
                                         [shap_pos[i] for i in sample], test_index=sample)
        print(f"   SHAP-LIME mean top-{C.TOP_K} overlap: "
              f"{agree['overlap_fraction'].mean():.3f}")
        ev.save_table(agree, "shap_lime_agreement", prov)

    # -------------------------------------------- 9. severity and alert reports
    banner("9. Severity scoring and analyst reports")
    scored = test_df.copy()
    scored["risk_score"] = s_rf
    scored = sc.add_severity(scored)
    dist = sc.severity_distribution(scored)
    print(dist.to_string(index=False))
    ev.save_table(dist, "severity_distribution", prov)

    reports = []
    report_idx = [int(i) for i in order if int(i) in shap_pos][:args.n_reports]
    for idx in report_idx:
        loc = ex.local_shap(sv, feats, shap_pos[idx])
        ll = ex.local_lime(lime_expl, fitted["rf"], Xte[idx], feats) if not args.quick else None
        reports.append(sc.build_alert_report(
            test_df.iloc[idx]["user"], test_df.iloc[idx]["day"], float(s_rf[idx]),
            dict(zip(feats, Xte[idx])), loc, ll, provenance=prov))
    sc.export_reports(reports)
    print(f"\n{sc.report_to_text(reports[0])}")

    # ------------------------------------------------------ 10. success criteria
    banner("10. Results against success criteria")
    achieved = {
        "f1": m_rf_tuned["f1"],
        "roc_auc": m_rf_tuned["roc_auc"],
        "fpr": m_rf_tuned["fpr"],
        "jaccard": stab.get("mean_jaccard") if stab else None,
    }
    crit = ev.check_success_criteria(achieved)
    print(crit.to_string(index=False))
    ev.save_table(crit, "success_criteria", prov)

    # ---------------------------------------------------------- persist models
    joblib.dump({"rf": fitted["rf"], "if": fitted["if"], "features": feats,
                 "threshold_rf": thr_best, "threshold_if": thr_if,
                 "provenance": prov},
                C.MODELS / "models.joblib")
    test_df.assign(risk_score=s_rf, risk_score_if=s_if).to_parquet(
        C.PROC / "test_scored.parquet", index=False)

    manifest["elapsed_seconds"] = round(time.time() - t0, 1)
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    (C.OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    banner(f"Complete in {manifest['elapsed_seconds']}s  |  provenance: {prov}")
    if prov == "SYNTHETIC":
        print("  REMINDER: synthetic data. Do not report these numbers as findings.")
    print(f"  Tables : {C.TABLES}\n  Figures: {C.FIGS}")


if __name__ == "__main__":
    main()
