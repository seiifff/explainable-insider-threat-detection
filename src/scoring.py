"""Severity banding and structured analyst reports.

These close two commitments made in the approved project proposal that were
not carried through into the contextual report's design:

  * "Severity scoring of threats identified"
  * "Structured output reports that are appropriate for security analysis"

A raw probability is not directly actionable in a security operations centre.
Analysts triage by priority, so the continuous risk score is mapped onto
ordinal bands, and each flagged user-day is rendered as a self-contained
report combining the score, the band, the evidence and the explanation.
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from . import config as C

# Band thresholds on the normalised risk score. These are operational
# defaults; the report should note that in a real deployment they would be
# calibrated to the SOC's alert-handling capacity rather than chosen a priori.
SEVERITY_BANDS = [
    (0.85, "Critical", "Immediate investigation"),
    (0.65, "High", "Investigate within 24 hours"),
    (0.40, "Medium", "Review in routine triage"),
    (0.20, "Low", "Monitor; no action required"),
    (0.00, "Informational", "No action"),
]


def severity(score: float) -> tuple[str, str]:
    """Map a risk score in [0, 1] to (band, recommended action)."""
    for threshold, band, action in SEVERITY_BANDS:
        if score >= threshold:
            return band, action
    return "Informational", "No action"


def add_severity(df: pd.DataFrame, score_col: str = "risk_score") -> pd.DataFrame:
    """Attach severity band and recommended action columns."""
    bands = df[score_col].apply(severity)
    out = df.copy()
    out["severity"] = [b for b, _ in bands]
    out["recommended_action"] = [a for _, a in bands]
    return out


def severity_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Alert volume per band — the operational load a SOC would carry."""
    order = [b for _, b, _ in SEVERITY_BANDS]
    counts = df["severity"].value_counts().reindex(order).fillna(0).astype(int)
    total = max(int(counts.sum()), 1)
    out = counts.reset_index()
    out.columns = ["severity", "n_user_days"]
    out["percent"] = (100 * out["n_user_days"] / total).round(2)
    if "is_malicious" in df.columns:
        tp = df.groupby("severity")["is_malicious"].sum().reindex(order).fillna(0).astype(int)
        out["true_malicious"] = tp.values
        denom = out["n_user_days"].astype(float).replace(0, float("nan"))
        out["precision_in_band"] = (out["true_malicious"] / denom).round(4)
    return out


def build_alert_report(user: str, day, risk_score: float, feature_values: dict,
                       shap_local: pd.DataFrame, lime_local: pd.DataFrame | None = None,
                       provenance: str = "", top_n: int = 6) -> dict:
    """Assemble a structured, self-contained report for one flagged user-day."""
    band, action = severity(risk_score)
    top = shap_local.head(top_n)

    drivers = []
    for _, r in top.iterrows():
        feat = r["feature"]
        drivers.append({
            "feature": feat,
            "observed_value": feature_values.get(feat),
            "contribution": round(float(r["shap_value"]), 5),
            "direction": "increases risk" if r["shap_value"] > 0 else "decreases risk",
        })

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_provenance": provenance,
        "user": str(user),
        "date": str(pd.Timestamp(day).date()) if day is not None else None,
        "risk_score": round(float(risk_score), 4),
        "severity": band,
        "recommended_action": action,
        "primary_drivers": drivers,
    }
    if lime_local is not None and len(lime_local):
        report["lime_corroboration"] = [
            {"feature": r["feature"], "weight": round(float(r["lime_weight"]), 5)}
            for _, r in lime_local.head(top_n).iterrows()
        ]
        shap_top = set(top["feature"])
        lime_top = set(lime_local["feature"].head(top_n))
        report["explanation_agreement"] = {
            "shared": sorted(shap_top & lime_top),
            "overlap_fraction": round(len(shap_top & lime_top) / max(top_n, 1), 3),
        }
    return report


def report_to_text(report: dict) -> str:
    """Human-readable rendering for the dashboard and for report appendices."""
    lines = [
        "=" * 64,
        f"INSIDER RISK ALERT  |  {report['severity'].upper()}",
        "=" * 64,
        f"User            : {report['user']}",
        f"Date            : {report['date']}",
        f"Risk score      : {report['risk_score']:.4f}",
        f"Recommended     : {report['recommended_action']}",
        "",
        "PRIMARY BEHAVIOURAL DRIVERS",
        "-" * 64,
    ]
    for i, d in enumerate(report["primary_drivers"], 1):
        val = d["observed_value"]
        val_s = f"{val:.3f}" if isinstance(val, (int, float)) else str(val)
        lines.append(f"{i}. {d['feature']:<26} value={val_s:<10} "
                     f"contribution={d['contribution']:+.4f} ({d['direction']})")

    if "explanation_agreement" in report:
        ag = report["explanation_agreement"]
        lines += ["", "EXPLANATION CORROBORATION", "-" * 64,
                  f"SHAP and LIME agree on {len(ag['shared'])} of the top features "
                  f"({ag['overlap_fraction']:.0%} overlap)"]
        if ag["shared"]:
            lines.append("Shared: " + ", ".join(ag["shared"]))

    if report.get("data_provenance") == "SYNTHETIC":
        lines += ["", "!" * 64,
                  "WARNING: generated from SYNTHETIC development data.",
                  "Not a valid detection result.", "!" * 64]
    lines.append("=" * 64)
    return "\n".join(lines)


def export_reports(reports: list[dict], name: str = "alert_reports"):
    """Write all alert reports as JSON plus a flat CSV index."""
    json_path = C.TABLES / f"{name}.json"
    json_path.write_text(json.dumps(reports, indent=2, default=str))

    idx = pd.DataFrame([{
        "user": r["user"], "date": r["date"], "risk_score": r["risk_score"],
        "severity": r["severity"], "action": r["recommended_action"],
        "top_driver": r["primary_drivers"][0]["feature"] if r["primary_drivers"] else None,
    } for r in reports])
    csv_path = C.TABLES / f"{name}_index.csv"
    idx.to_csv(csv_path, index=False)
    return json_path, csv_path
