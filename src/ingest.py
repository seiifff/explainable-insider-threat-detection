"""Ingestion of the six CERT r4.2 log streams.

Design notes
------------
* Large streams are read in chunks (config.CHUNK_SIZE) so that the HTTP log,
  which dominates r4.2 by row count, never has to fit in memory at once.
* User subsetting happens during ingestion rather than after, so rows for
  discarded users are never materialised.
* All timestamps are parsed to a single tz-naive datetime dtype and streams are
  sorted before any downstream aggregation, which is what makes the pipeline
  deterministic (NFR1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Real CERT releases are inconsistent in two ways that break naive ingestion:
#
#  * Activity streams may prefix the user with a domain ("DTAA/KEE0997") while
#    LDAP and the answer key use the bare ID ("KEE0997"). Left unnormalised,
#    every activity row is filtered out and the pipeline silently yields an
#    empty dataset.
#  * Some streams (notably http.csv in several releases) ship with no header
#    row, so pandas promotes the first data record to column names.
#
# Both are handled below rather than assumed away.
EXPECTED_COLUMNS = {
    "logon": ["id", "date", "user", "pc", "activity"],
    "device": ["id", "date", "user", "pc", "activity"],
    "file": ["id", "date", "user", "pc", "filename", "content"],
    "email": ["id", "date", "user", "pc", "to", "cc", "bcc", "from",
              "size", "attachments", "content"],
    "http": ["id", "date", "user", "pc", "url", "content"],
}

STREAM_FILES = {
    "logon": "logon.csv",
    "device": "device.csv",
    "file": "file.csv",
    "email": "email.csv",
    "http": "http.csv",
}


def normalise_user(series: pd.Series) -> pd.Series:
    """Strip any domain prefix so user IDs match across streams and LDAP."""
    return series.astype(str).str.strip().str.rsplit("/", n=1).str[-1]


def _has_header(path) -> bool:
    """CERT event IDs are brace-delimited, so a leading '{' means no header."""
    with open(path, "r", errors="ignore") as fh:
        first = fh.readline()
    return not first.lstrip().startswith("{")


def data_provenance() -> str:
    """Infer data provenance without labelling an empty workspace as CERT."""
    marker = C.RAW / "PROVENANCE.txt"
    if marker.exists():
        if marker.read_text().strip().startswith("SYNTHETIC"):
            return "SYNTHETIC"
        return "UNKNOWN"
    if not C.RAW.exists() or not any(path.is_file() for path in C.RAW.rglob("*")):
        return "UNKNOWN"
    return "CERT_R4.2"


def _find(name: str):
    """Locate a stream file case-insensitively anywhere under data/raw."""
    direct = C.RAW / name
    if direct.exists():
        return direct
    matches = [p for p in C.RAW.rglob("*") if p.is_file() and p.name.lower() == name.lower()]
    return matches[0] if matches else None


def load_ldap() -> pd.DataFrame:
    """Load organisational metadata: user -> role, department.

    The real r4.2 ships LDAP as monthly snapshots under LDAP/. We take the
    most recent snapshot per user, which is adequate given role changes are
    rare in the simulated period and are not part of any studied scenario.
    """
    single = _find("LDAP.csv")
    if single is not None:
        df = pd.read_csv(single)
    else:
        ldap_dir = C.RAW / "LDAP"
        if not ldap_dir.exists():
            raise FileNotFoundError(
                "No LDAP.csv or LDAP/ directory under data/raw. "
                "Unpack the CERT archive there, or run: python -m src.synth"
            )
        parts = [pd.read_csv(p) for p in sorted(ldap_dir.glob("*.csv"))]
        df = pd.concat(parts, ignore_index=True)

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "user_id" not in df.columns:
        for cand in ("user", "employee_name", "user_name"):
            if cand in df.columns:
                df = df.rename(columns={cand: "user_id"})
                break
    if "user_id" in df.columns:
        df["user_id"] = normalise_user(df["user_id"])
    # Real LDAP snapshots vary: r4.2 carries functional_unit/department/team,
    # r1 carries neither. Fall back through the plausible names.
    for alt in ("functional_unit", "department", "team", "business_unit"):
        if alt in df.columns:
            df["functional_unit"] = df[alt]
            break
    keep = [c for c in ("user_id", "role", "functional_unit", "department") if c in df.columns]
    df = df[keep].drop_duplicates(subset="user_id", keep="last")
    if "functional_unit" not in df.columns:
        df["functional_unit"] = df.get("department", "UNKNOWN")
    df["role"] = df.get("role", "UNKNOWN").fillna("UNKNOWN")
    return df[["user_id", "role", "functional_unit"]]


def load_insiders() -> pd.DataFrame:
    """Ground truth: one row per malicious user with an activity window.

    Prefers the top-level ``insiders.csv`` shipped with the CERT release.
    Falls back to parsing the per-scenario files under ``answers/``.
    """
    path = _find("insiders.csv")
    if path is not None:
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        if "dataset" in df.columns:
            # insiders.csv covers every CERT release; keep only r4.2 rows.
            ds = df["dataset"].astype(str).str.strip()
            mask = ds.isin(["4.2", "4.20", "synthetic"])
            if mask.any():
                df = df[mask]
        df["user"] = normalise_user(df["user"])
        df["start"] = pd.to_datetime(df["start"], errors="coerce")
        df["end"] = pd.to_datetime(df["end"], errors="coerce")
        return df[["user", "start", "end"]].dropna(subset=["user"])

    answers = C.RAW / "answers"
    if answers.exists():
        rows = []
        for p in answers.rglob("*.csv"):
            try:
                a = pd.read_csv(p, header=None, on_bad_lines="skip")
            except Exception:
                continue
            if a.shape[1] < 4:
                continue
            rows.append(pd.DataFrame({
                "user": a.iloc[:, 3].astype(str),
                "start": pd.to_datetime(a.iloc[:, 2], errors="coerce"),
                "end": pd.to_datetime(a.iloc[:, 2], errors="coerce"),
            }))
        if rows:
            out = pd.concat(rows, ignore_index=True).dropna(subset=["start"])
            return out.groupby("user", as_index=False).agg(start=("start", "min"), end=("end", "max"))

    raise FileNotFoundError(
        "No ground truth found. Expected insiders.csv or an answers/ directory "
        "under data/raw."
    )


def select_users(ldap: pd.DataFrame, insiders: pd.DataFrame) -> tuple[set, dict]:
    """Choose the working user set: all malicious plus a sample of normal.

    Returns (user_set, stats). Sampling is seeded, so the selection is stable
    across runs — a precondition for the reproducibility check.
    """
    all_users = set(ldap["user_id"])
    mal_users = set(insiders["user"]) & all_users
    normal = sorted(all_users - mal_users)

    if not C.SUBSET_USERS or C.N_NORMAL_USERS >= len(normal):
        chosen_normal = set(normal)
    else:
        rng = np.random.default_rng(C.SEED)
        chosen_normal = set(rng.choice(normal, size=C.N_NORMAL_USERS, replace=False).tolist())

    stats = {
        "users_total_in_ldap": len(all_users),
        "malicious_users_retained": len(mal_users),
        "normal_users_sampled": len(chosen_normal),
        "users_working_set": len(mal_users | chosen_normal),
    }
    return mal_users | chosen_normal, stats


def _read_stream(name: str, users: set, usecols=None) -> pd.DataFrame:
    """Chunked read of one stream, filtered to the working user set."""
    path = _find(STREAM_FILES[name])
    if path is None:
        return pd.DataFrame()

    if name == "http" and C.HTTP_MODE == "skip":
        return pd.DataFrame()

    expected = EXPECTED_COLUMNS.get(name)
    if _has_header(path):
        read_kw = dict(header=0)
    else:
        # Headerless file: supply names, trimming to the observed column count.
        probe = pd.read_csv(path, nrows=1, header=None, on_bad_lines="skip")
        names = (expected[:probe.shape[1]] if expected and probe.shape[1] <= len(expected)
                 else [f"col{i}" for i in range(probe.shape[1])])
        read_kw = dict(header=None, names=names)

    rng = np.random.default_rng(C.SEED)
    parts = []
    reader = pd.read_csv(path, chunksize=C.CHUNK_SIZE, on_bad_lines="skip",
                         low_memory=False, **read_kw)
    for chunk in reader:
        chunk.columns = [str(c).strip().lower() for c in chunk.columns]
        if "user" not in chunk.columns:
            continue
        chunk["user"] = normalise_user(chunk["user"])
        chunk = chunk[chunk["user"].isin(users)]
        if name == "http" and C.HTTP_MODE == "sample" and len(chunk):
            chunk = chunk[rng.random(len(chunk)) < C.HTTP_SAMPLE_FRAC]
        if len(chunk):
            parts.append(chunk)

    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def load_all() -> dict:
    """Ingest everything. Returns a dict of DataFrames plus ingestion stats."""
    ldap = load_ldap()
    insiders = load_insiders()
    users, stats = select_users(ldap, insiders)

    streams = {}
    for name in STREAM_FILES:
        df = _read_stream(name, users)
        streams[name] = df
        stats[f"rows_{name}"] = len(df)

    stats["provenance"] = data_provenance()
    stats["http_mode"] = C.HTTP_MODE

    return {
        "ldap": ldap[ldap["user_id"].isin(users)].reset_index(drop=True),
        "insiders": insiders[insiders["user"].isin(users)].reset_index(drop=True),
        "streams": streams,
        "stats": stats,
    }
