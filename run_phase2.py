"""
Phase 2 entry point: train, cross-validate and compare the two classifiers.

    python run_phase2.py                  # user-grouped CV (default)
    python run_phase2.py --split time     # chronological CV
    python run_phase2.py --max-fpr 0.02   # tighter alert budget

Runs a four-arm experiment so the class-imbalance comparison promised in
Section 2.9 of the contextual report is answered with evidence rather than
asserted:

    A  RF, class_weight=balanced, threshold 0.5   (naive baseline)
    B  RF, class_weight=balanced, threshold tuned for F1
    C  RF, no class weighting,    threshold tuned for F1
    D  Isolation Forest, contamination = observed base rate

Outputs:
    data/processed/phase2_results.json
    data/processed/phase2_results.md      <- paste into the thesis
    models/*.joblib                       <- fitted on all data, for Phase 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config, evaluate, features
from src.evaluate import cross_val_risk, full_metrics, tune_threshold
from src.io_utils import LOG
from src.models import IsolationForestRisk, RandomForestRisk

MODELS_DIR = config.ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def markdown_table(rows: list[dict]) -> str:
    cols = [
        ("arm", "Arm"), ("model", "Model"), ("threshold", "Thr"),
        ("f1", "F1"), ("auc_roc", "AUC-ROC"), ("average_precision", "AUC-PR"),
        ("precision", "Prec"), ("recall", "Recall"),
        ("false_positive_rate", "FPR"), ("fp", "FP"), ("fn", "FN"),
    ]
    head = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, sep]
    for r in rows:
        cells = []
        for key, _ in cols:
            v = r.get(key, "")
            if isinstance(v, float):
                cells.append(f"{v:.4f}" if key != "threshold" else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["user", "time"], default="user")
    ap.add_argument("--max-fpr", type=float, default=0.05)
    args = ap.parse_args()

    if not config.FEATURE_TABLE.exists():
        raise SystemExit(f"No feature table at {config.FEATURE_TABLE}. Run Phase 1 first.")

    df = pd.read_parquet(config.FEATURE_TABLE)
    cols = features.feature_columns(df)
    y = df["is_malicious"].to_numpy()
    rate = evaluate.base_rate(df)

    LOG.info("=" * 62)
    LOG.info("Phase 2  |  split=%s  rows=%d  features=%d", args.split, len(df), len(cols))
    LOG.info("          positives=%d  base rate=%.4f%%", int(y.sum()), rate * 100)
    LOG.info("=" * 62)

    if y.sum() < config.N_FOLDS:
        raise SystemExit("Too few positive examples to cross-validate. Check Phase 1 labels.")

    arms = [
        ("A", "RF balanced, thr=0.5",
         lambda: RandomForestRisk(class_weight="balanced"), True, "fixed"),
        ("B", "RF balanced, thr tuned",
         lambda: RandomForestRisk(class_weight="balanced"), True, "f1"),
        ("C", "RF unweighted, thr tuned",
         lambda: RandomForestRisk(class_weight=None), True, "f1"),
        ("D", "Isolation Forest",
         lambda: IsolationForestRisk(contamination=rate), False, "f1"),
    ]

    rows, detail = [], {}
    t0 = time.time()

    for arm, label, make, supervised, thr_mode in arms:
        LOG.info("")
        LOG.info("--- Arm %s: %s ---", arm, label)
        oof = cross_val_risk(make, df, cols, split=args.split, supervised=supervised)

        mask = ~np.isnan(oof)
        if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
            LOG.warning("Arm %s produced no usable predictions -- skipped", arm)
            continue

        yv, rv = y[mask], oof[mask]
        thr = 0.5 if thr_mode == "fixed" else tune_threshold(yv, rv, "f1")
        m = full_metrics(yv, rv, thr)

        # Operating point under an explicit alert budget
        thr_fpr = tune_threshold(yv, rv, "fpr", max_fpr=args.max_fpr)
        m_fpr = full_metrics(yv, rv, thr_fpr)

        row = {"arm": arm, "model": label, **m}
        rows.append(row)
        detail[arm] = {"label": label, "tuned_for_f1": m,
                       f"tuned_for_fpr<={args.max_fpr}": m_fpr}

        LOG.info("  F1=%.4f  AUC-ROC=%.4f  AUC-PR=%.4f  FPR=%.4f  (thr=%.3f)",
                 m["f1"], m["auc_roc"], m["average_precision"],
                 m["false_positive_rate"], thr)
        LOG.info("  under FPR<=%.2f: recall=%.4f  F1=%.4f",
                 args.max_fpr, m_fpr["recall"], m_fpr["f1"])

    if not rows:
        raise SystemExit("No arm produced usable results.")

    # ---- refit best supervised arm on all data for Phase 3 ----
    sup_rows = [r for r in rows if r["arm"] in {"A", "B", "C"}]
    best = max(sup_rows, key=lambda r: r["average_precision"]) if sup_rows else None
    if best:
        cw = None if best["arm"] == "C" else "balanced"
        final_rf = RandomForestRisk(class_weight=cw).fit(df[cols], y)
        joblib.dump({"model": final_rf, "features": cols,
                     "threshold": best["threshold"], "arm": best["arm"]},
                    MODELS_DIR / "random_forest.joblib")
        LOG.info("")
        LOG.info("Refit arm %s on all data -> models/random_forest.joblib", best["arm"])

    final_if = IsolationForestRisk(contamination=rate).fit(df[cols])
    joblib.dump({"model": final_if, "features": cols, "contamination": rate},
                MODELS_DIR / "isolation_forest.joblib")

    # ---- write results ----
    elapsed = time.time() - t0
    targets = {"f1": 0.85, "auc_roc": 0.90, "false_positive_rate": 0.05}
    best_row = max(rows, key=lambda r: r["average_precision"])
    verdict = {
        k: {"target": v,
            "achieved": best_row[k],
            "met": bool(best_row[k] >= v) if k != "false_positive_rate"
                   else bool(best_row[k] <= v)}
        for k, v in targets.items()
    }

    payload = {"split": args.split, "rows": len(df), "features": len(cols),
               "positives": int(y.sum()), "base_rate": rate,
               "runtime_seconds": round(elapsed, 1),
               "summary": rows, "detail": detail,
               "success_criteria": verdict, "random_seed": config.RANDOM_SEED}

    (config.DATA_PROCESSED / "phase2_results.json").write_text(
        json.dumps(payload, indent=2))

    md = [
        f"# Phase 2 results ({args.split}-grouped {config.N_FOLDS}-fold CV)",
        "",
        f"- rows: {len(df)}  |  features: {len(cols)}  |  "
        f"positives: {int(y.sum())} ({rate*100:.4f}%)",
        f"- runtime: {elapsed:.1f}s  |  seed: {config.RANDOM_SEED}",
        "",
        markdown_table(rows),
        "",
        "## Against the stated success criteria",
        "",
        "| Criterion | Target | Best achieved | Met |",
        "|---|---|---|---|",
    ]
    for k, v in verdict.items():
        op = "<=" if k == "false_positive_rate" else ">="
        md.append(f"| {k} | {op} {v['target']} | {v['achieved']:.4f} | "
                  f"{'yes' if v['met'] else 'NO'} |")
    md += [
        "",
        "> Note: with a positive rate this low, AUC-ROC is inflated and should",
        "> not be read as the headline result. Average precision (AUC-PR) is",
        "> the honest threshold-free metric and is reported above.",
    ]
    (config.DATA_PROCESSED / "phase2_results.md").write_text("\n".join(md))

    LOG.info("")
    LOG.info("=" * 62)
    LOG.info("Phase 2 complete in %.1fs", elapsed)
    for k, v in verdict.items():
        LOG.info("  %-22s target %-6s achieved %.4f  %s",
                 k, v["target"], v["achieved"], "MET" if v["met"] else "NOT MET")
    LOG.info("  results -> data/processed/phase2_results.md")
    LOG.info("=" * 62)


if __name__ == "__main__":
    main()
