"""Feature engineering: raw event streams -> per-user, per-day vectors.

Three feature families are built, matching the taxonomy set out in the
literature review:

  frequency  - how much of each activity occurred
  temporal   - when it occurred relative to normal working patterns
  relational - how the user compares to peers sharing their role

The relational family is the one Lin et al. (2017) found most valuable, and it
is isolated here so the ablation study can quantify its contribution
independently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _daily_counts(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Count events per user-day for a stream."""
    if df.empty:
        return pd.DataFrame(columns=["user", "day", name])
    g = df.assign(day=df["date"].dt.normalize())
    return g.groupby(["user", "day"]).size().reset_index(name=name)


def _merge(base: pd.DataFrame, add: pd.DataFrame) -> pd.DataFrame:
    if add.empty:
        return base
    return base.merge(add, on=["user", "day"], how="outer")


def _files_during_device_sessions(files: pd.DataFrame,
                                 device: pd.DataFrame) -> pd.DataFrame:
    """Count file events occurring while a removable device was connected.

    Builds connect -> disconnect intervals per (user, pc) from device.csv and
    counts file events falling inside them. This reconstructs, for r4.2, the
    signal that later releases expose directly as to_removable_media.

    Implemented as an as-of join rather than a full merge. A naive merge of
    file events against sessions on (user, pc) is close to a cartesian product
    per key and exhausted memory on the real dataset; merge_asof matches each
    file event to the most recent preceding session start in O(n log n).
    """
    d = device.copy()
    act = d["activity"].astype(str).str.lower()
    d["_is_connect"] = act.str.contains("connect") & ~act.str.contains("disconnect")

    key = ["user", "pc"] if ("pc" in d.columns and "pc" in files.columns) else ["user"]
    d = d.sort_values(key + ["date"])

    # Pair each Connect with the next Disconnect for the same key.
    d["_grp"] = d.groupby(key, sort=False).cumcount()
    conn = d[d["_is_connect"]].copy()
    disc = d[~d["_is_connect"]].copy()
    if conn.empty:
        return pd.DataFrame(columns=["user", "day", "n_file_to_removable"])

    conn = conn.sort_values("date")
    disc = disc.sort_values("date")
    if disc.empty:
        conn["end"] = conn["date"] + pd.Timedelta(hours=8)
        sess = conn[key + ["date"]].assign(end=conn["end"].values)
    else:
        sess = pd.merge_asof(
            conn[key + ["date"]].rename(columns={"date": "start"}),
            disc[key + ["date"]].rename(columns={"date": "end"}),
            left_on="start", right_on="end", by=key,
            direction="forward", allow_exact_matches=False,
        )
        sess["end"] = sess["end"].fillna(sess["start"] + pd.Timedelta(hours=8))
        sess = sess.rename(columns={"start": "date"})

    sess = sess.rename(columns={"date": "start"})[key + ["start", "end"]]
    sess = sess.dropna(subset=["start"]).sort_values("start")

    f = files.sort_values("date")
    matched = pd.merge_asof(
        f[key + ["date", "day"]], sess,
        left_on="date", right_on="start", by=key,
        direction="backward", allow_exact_matches=True,
    )
    inside = matched[matched["end"].notna() & (matched["date"] <= matched["end"])]
    if inside.empty:
        return pd.DataFrame(columns=["user", "day", "n_file_to_removable"])
    return (inside.groupby(["user", "day"]).size()
            .reset_index(name="n_file_to_removable"))


def build_frequency(streams: dict) -> pd.DataFrame:
    """Volume features across all five activity streams."""
    logon, device = streams.get("logon"), streams.get("device")
    fil, email, http = streams.get("file"), streams.get("email"), streams.get("http")

    frames = []

    if logon is not None and not logon.empty:
        lg = logon.assign(day=logon["date"].dt.normalize())
        act = lg["activity"].astype(str).str.lower()
        frames.append(lg[act.str.contains("logon")].groupby(["user", "day"]).size()
                      .reset_index(name="n_logon"))
        frames.append(lg[act.str.contains("logoff")].groupby(["user", "day"]).size()
                      .reset_index(name="n_logoff"))
        if "pc" in lg.columns:
            frames.append(lg.groupby(["user", "day"])["pc"].nunique()
                          .reset_index(name="n_distinct_pc"))

    if fil is not None and not fil.empty:
        f = fil.assign(day=fil["date"].dt.normalize())
        frames.append(f.groupby(["user", "day"]).size().reset_index(name="n_file_access"))

        # Exfiltration proxy. Releases r5.x/r6.x carry an explicit
        # to_removable_media flag; r4.2 does not. Where it is absent we derive
        # the signal by intersecting file events with the device
        # connect/disconnect windows for the same user and PC, which is the
        # standard treatment for r4.2 in the literature.
        if "to_removable_media" in f.columns:
            rem = f["to_removable_media"].astype(str).str.lower().isin(["true", "1", "yes"])
            frames.append(f[rem].groupby(["user", "day"]).size()
                          .reset_index(name="n_file_to_removable"))
        elif device is not None and not device.empty and "activity" in device.columns:
            frames.append(_files_during_device_sessions(f, device))

    if email is not None and not email.empty:
        e = email.assign(day=email["date"].dt.normalize())
        frames.append(e.groupby(["user", "day"]).size().reset_index(name="n_email_sent"))
        if "to" in e.columns:
            ext = ~e["to"].astype(str).str.contains("dtaa.com", na=False)
            frames.append(e[ext].groupby(["user", "day"]).size()
                          .reset_index(name="n_email_ext_recipients"))
        if "attachments" in e.columns:
            att = pd.to_numeric(e["attachments"], errors="coerce").fillna(0)
            frames.append(e.assign(_a=att).groupby(["user", "day"])["_a"].sum()
                          .reset_index(name="n_email_attachments"))

    if device is not None and not device.empty:
        d = device.assign(day=device["date"].dt.normalize())
        con = d["activity"].astype(str).str.lower().str.contains("connect")
        frames.append(d[con].groupby(["user", "day"]).size()
                      .reset_index(name="n_device_connect"))

    if http is not None and not http.empty:
        frames.append(_daily_counts(http, "n_http"))

    if not frames:
        raise ValueError("No usable events found in any stream.")

    out = frames[0]
    for f in frames[1:]:
        out = _merge(out, f)
    return out


def build_temporal(streams: dict) -> pd.DataFrame:
    """When activity happened: after-hours ratio, weekend flag, day span."""
    parts = [df[["user", "date"]] for df in streams.values()
             if df is not None and not df.empty and "date" in df.columns]
    if not parts:
        return pd.DataFrame(columns=["user", "day"])

    ev = pd.concat(parts, ignore_index=True)
    ev["day"] = ev["date"].dt.normalize()
    ev["hour"] = ev["date"].dt.hour

    after = (ev["hour"] < C.WORK_START_HOUR) | (ev["hour"] >= C.WORK_END_HOUR)
    ev["_after"] = after.astype(int)

    g = ev.groupby(["user", "day"])
    out = g.agg(
        frac_after_hours=("_after", "mean"),
        first_activity_hour=("hour", "min"),
        last_activity_hour=("hour", "max"),
        n_afterhours_logon=("_after", "sum"),
    ).reset_index()
    out["activity_span_hours"] = out["last_activity_hour"] - out["first_activity_hour"]
    out["is_weekend"] = (out["day"].dt.weekday >= 5).astype(int)
    return out


def build_relational(df: pd.DataFrame, ldap: pd.DataFrame) -> pd.DataFrame:
    """Peer-group z-scores: user-day versus the role's overall distribution.

    An employee logging on at 23:00 is unremarkable if their whole team does
    it, and highly suspicious if nobody else in the role ever does. These
    features encode exactly that comparison.
    """
    df = df.merge(ldap.rename(columns={"user_id": "user"})[["user", "role"]],
                  on="user", how="left")
    df["role"] = df["role"].fillna("UNKNOWN")

    pairs = {
        "z_logon_vs_role": "n_logon",
        "z_file_vs_role": "n_file_access",
        "z_email_vs_role": "n_email_sent",
        "z_device_vs_role": "n_device_connect",
        "z_afterhours_vs_role": "frac_after_hours",
    }
    for zcol, src in pairs.items():
        if src not in df.columns:
            df[zcol] = 0.0
            continue
        grp = df.groupby("role")[src]
        mu, sd = grp.transform("mean"), grp.transform("std")
        df[zcol] = ((df[src] - mu) / sd.replace(0, np.nan)).fillna(0.0)
    return df


def label(df: pd.DataFrame, insiders: pd.DataFrame) -> pd.DataFrame:
    """Mark a user-day malicious if it falls inside that user's threat window."""
    df["is_malicious"] = 0
    for _, row in insiders.iterrows():
        m = (df["user"] == row["user"]) & (df["day"] >= row["start"]) & (df["day"] <= row["end"])
        df.loc[m, "is_malicious"] = 1
    return df


def build(data: dict) -> tuple[pd.DataFrame, dict]:
    """Full feature build. Returns (feature_table, stats)."""
    streams, ldap, insiders = data["streams"], data["ldap"], data["insiders"]

    freq = build_frequency(streams)
    temp = build_temporal(streams)
    df = freq.merge(temp, on=["user", "day"], how="outer") if not temp.empty else freq

    for col in C.FREQUENCY_FEATURES + C.TEMPORAL_FEATURES:
        if col not in df.columns:
            df[col] = 0.0
    df[C.FREQUENCY_FEATURES + C.TEMPORAL_FEATURES] = (
        df[C.FREQUENCY_FEATURES + C.TEMPORAL_FEATURES].fillna(0.0)
    )

    df = build_relational(df, ldap)
    df = label(df, insiders)

    df = df.sort_values(["user", "day"]).reset_index(drop=True)
    cols = ["user", "day", "role"] + C.ALL_FEATURES + ["is_malicious"]
    df = df[[c for c in cols if c in df.columns]]

    n_pos = int(df["is_malicious"].sum())
    stats = {
        "feature_rows": len(df),
        "feature_cols": len(C.ALL_FEATURES),
        "users": df["user"].nunique(),
        "positive_user_days": n_pos,
        "positive_rate_pct": round(100 * n_pos / max(1, len(df)), 4),
    }
    return df, stats
