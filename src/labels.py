"""
Ground-truth labelling for CERT v4.2.

The r4.2 release ships `answers/insiders.csv` with one row per malicious
insider:

    dataset, scenario, details, user, start, end

Labelling convention used here: a (user, day) row is malicious if the user
appears in insiders.csv AND the day falls within [start, end] inclusive.

This is the convention used by most of the published CERT work (including
Le & Zincir-Heywood, 2020) and is what makes reported figures comparable.
It is deliberately *not* event-level labelling: a user-day containing a
single malicious action is labelled malicious in its entirety, which is the
granularity a SOC analyst actually triages at.
"""
from __future__ import annotations

import pandas as pd

from . import config
from .io_utils import LOG


def load_insiders() -> pd.DataFrame:
    path = config.DATA_RAW / config.ANSWERS_INSIDERS
    if not path.exists():
        LOG.warning(
            "No insiders file at %s -- all rows will be labelled benign. "
            "Supervised training requires this file.", path
        )
        return pd.DataFrame(columns=["user", "scenario", "start", "end"])

    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    # --- release filter (see config.DATASET_ID) ---
    if "dataset" in df.columns:
        before = len(df)
        wanted = str(config.DATASET_ID).lstrip("r")
        df = df[df["dataset"].astype(str).str.lstrip("r") == wanted]
        LOG.info(
            "insiders.csv: kept %d of %d rows for release r%s",
            len(df), before, wanted,
        )
        if df.empty:
            raise ValueError(
                f"No rows in insiders.csv match dataset '{config.DATASET_ID}'. "
                f"Values present: {sorted(pd.read_csv(path)['dataset'].astype(str).unique())}"
            )
    else:
        LOG.warning(
            "insiders.csv has no `dataset` column -- cannot filter by release. "
            "Verify this file belongs to r4.2 only."
        )

    # insiders.csv mixes zero-padded and non-padded values in the same column
    # ("3/6/2010 1:41:56" alongside "07/01/2010 01:24:58"). Inference would
    # decide MM/DD vs DD/MM per row, so the format is pinned explicitly --
    # strptime accepts unpadded values for %m, %d and %H, and a wrong guess
    # here would silently shift entire malicious windows by months.
    for col in ("start", "end"):
        parsed = pd.to_datetime(df[col], format=config.DATE_FORMAT, errors="coerce")
        n_bad = int(parsed.isna().sum())
        if n_bad:
            LOG.warning(
                "%s: %d/%d values did not match %s -- retrying with inference",
                col, n_bad, len(df), config.DATE_FORMAT,
            )
            fallback = pd.to_datetime(df[col], dayfirst=False, errors="coerce")
            parsed = parsed.fillna(fallback)
            still_bad = int(parsed.isna().sum())
            if still_bad:
                LOG.error("%s: %d values unparseable and will be dropped", col, still_bad)
        df[col] = parsed

    df = df.dropna(subset=["user", "start", "end"])
    df["start"] = df["start"].dt.normalize()
    df["end"] = df["end"].dt.normalize()
    LOG.info("Loaded %d malicious insider windows", len(df))
    return df[["user", "scenario", "start", "end"]]


def attach_labels(features: pd.DataFrame) -> pd.DataFrame:
    """Add `is_malicious` (0/1) and `scenario` (0 = benign) to the feature table."""
    insiders = load_insiders()
    out = features.copy()
    out["is_malicious"] = 0
    out["scenario"] = 0

    if insiders.empty:
        return out

    for row in insiders.itertuples(index=False):
        mask = (
            (out["user"] == row.user)
            & (out["day"] >= row.start)
            & (out["day"] <= row.end)
        )
        out.loc[mask, "is_malicious"] = 1
        out.loc[mask, "scenario"] = int(row.scenario)

    n_pos = int(out["is_malicious"].sum())
    rate = n_pos / max(len(out), 1)
    LOG.info(
        "Labelled %d / %d malicious user-days (%.4f%% positive rate)",
        n_pos, len(out), rate * 100,
    )
    if rate > 0.05:
        LOG.warning(
            "Positive rate above 5%% is unexpected for CERT v4.2 -- "
            "check that insiders.csv start/end dates parsed correctly."
        )
    return out
