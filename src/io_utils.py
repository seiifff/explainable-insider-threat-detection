"""
Low-level IO helpers shared by the ingest and feature modules.

The CERT v4.2 http.csv stream is several gigabytes; every reader in this
module is therefore chunked and never holds a whole stream in memory.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Iterator, Sequence

import pandas as pd

from . import config


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def get_logger(name: str = "pipeline") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    fileh = logging.FileHandler(config.LOGS / "pipeline.log", mode="a")
    fileh.setFormatter(fmt)
    logger.addHandler(fileh)
    return logger


LOG = get_logger()


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def raw_path(key: str) -> Path:
    """Resolve a raw CERT stream path, raising a clear error if absent."""
    p = config.DATA_RAW / config.FILES[key]
    if not p.exists():
        raise FileNotFoundError(
            f"Expected raw CERT stream at {p}.\n"
            f"Place the unzipped r4.2 CSVs in {config.DATA_RAW} "
            f"(or run `make synthetic` to generate a small test dataset)."
        )
    return p


def read_chunks(
    key: str,
    usecols: Sequence[str],
    dtype: dict | None = None,
) -> Iterator[pd.DataFrame]:
    """
    Yield chunks of a raw CERT stream with the `date` column already parsed.

    Timestamps are parsed with an explicit format rather than letting pandas
    infer, because inference on 28M rows is both slow and silently ambiguous
    between MM/DD and DD/MM.
    """
    path = raw_path(key)
    reader = pd.read_csv(
        path,
        usecols=list(usecols),
        dtype=dtype,
        chunksize=config.CHUNK_SIZE,
    )
    for i, chunk in enumerate(reader):
        chunk["date"] = pd.to_datetime(
            chunk["date"], format=config.DATE_FORMAT, errors="coerce"
        )
        bad = chunk["date"].isna().sum()
        if bad:
            LOG.warning("%s chunk %d: %d unparseable timestamps dropped", key, i, bad)
            chunk = chunk.dropna(subset=["date"])
        yield chunk


def add_day_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the calendar-day key and hour used by every aggregation."""
    df = df.copy()
    df["day"] = df["date"].dt.normalize()
    df["hour"] = df["date"].dt.hour
    df["weekday"] = df["date"].dt.weekday
    return df


def is_after_hours(df: pd.DataFrame) -> pd.Series:
    """After-hours = outside the working window, or any time at the weekend."""
    outside = (df["hour"] < config.WORK_START_HOUR) | (
        df["hour"] >= config.WORK_END_HOUR
    )
    weekend = df["weekday"].isin(config.WEEKEND_DAYS)
    return outside | weekend


# --------------------------------------------------------------------------
# Reproducibility helpers
# --------------------------------------------------------------------------
def file_checksum(path: Path, block: int = 1 << 20) -> str:
    """SHA-256 of a file, used to prove the pipeline is idempotent."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str))
    LOG.info("Manifest written to %s", path)


def deterministic_fold(user: str, n_folds: int = config.N_FOLDS) -> int:
    """
    Hash-based user-to-fold assignment.

    Using a stable hash of the user id (rather than Python's randomised
    `hash()`) means fold membership is identical across runs and machines,
    which is what makes reported cross-validation metrics reproducible.
    """
    digest = hashlib.md5(user.encode("utf-8")).hexdigest()
    return int(digest, 16) % n_folds
