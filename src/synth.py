"""Generate synthetic logs matching the CERT r4.2 schema.

PURPOSE AND LIMITATION
----------------------
This module exists so the pipeline can be developed, unit-tested and
demonstrated end-to-end before the real CERT r4.2 archive is available. It is
a DEVELOPMENT HARNESS, not a data source.

Any metric produced from synthetic data is a statement about this generator,
not about insider threat detection. Such numbers must never appear in the
project report as findings. The pipeline stamps every artefact with the data
provenance so this cannot happen by accident.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def _rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(C.SEED if seed is None else seed)


def generate(n_users: int = 120, n_malicious: int = 12, n_days: int = 180,
             out_dir=None, seed: int | None = None, force: bool = False) -> dict:
    """Write CERT-schema CSVs to ``out_dir`` and return a summary dict.

    Refuses to overwrite a directory that already holds real CERT data. This
    guard exists because an earlier version silently destroyed a real r4.2
    extraction when the test suite was run: tests called generate() with no
    out_dir, which defaulted to data/raw. Losing hours of download to a unit
    test is a failure mode worth designing out permanently.
    """
    out_dir = Path(out_dir) if out_dir else C.RAW
    out_dir.mkdir(parents=True, exist_ok=True)

    marker = out_dir / "PROVENANCE.txt"
    existing_csv = list(out_dir.glob("*.csv"))
    looks_real = existing_csv and not (
        marker.exists() and marker.read_text().strip().startswith("SYNTHETIC")
    )
    if looks_real and not force:
        raise RuntimeError(
            f"{out_dir} already contains CSV files that are not marked synthetic. "
            "Refusing to overwrite what may be a real CERT extraction. "
            "Pass force=True, or generate into a different out_dir."
        )

    rng = _rng(seed)

    users = [f"AAA{1000 + i}" for i in range(n_users)]
    roles = rng.choice(["Salesman", "ITAdmin", "Engineer", "Director"], size=n_users)
    depts = rng.choice(["Sales", "IT", "Engineering", "Exec"], size=n_users)
    malicious = set(rng.choice(users, size=n_malicious, replace=False).tolist())

    # LDAP -------------------------------------------------------------
    ldap = pd.DataFrame({
        "user_id": users,
        "role": roles,
        "functional_unit": depts,
        "supervisor": rng.choice(users, size=n_users),
    })

    start = pd.Timestamp("2010-01-04")
    dates = [start + pd.Timedelta(days=d) for d in range(n_days)]

    logon, device, file_ev, email_ev, http_ev = [], [], [], [], []
    insiders = []

    for u, role in zip(users, roles):
        is_mal = u in malicious
        # Malicious window: a contiguous stretch late in the timeline.
        if is_mal:
            m_start = int(n_days * 0.6) + int(rng.integers(0, max(1, int(n_days * 0.2))))
            m_end = min(n_days - 1, m_start + int(rng.integers(10, 30)))
            insiders.append({
                "dataset": "synthetic", "scenario": int(rng.integers(1, 4)),
                "user": u,
                "start": dates[m_start].strftime("%m/%d/%Y %H:%M:%S"),
                "end": dates[m_end].strftime("%m/%d/%Y %H:%M:%S"),
            })
        else:
            m_start = m_end = -1

        # Per-user baseline behaviour.
        base_logons = rng.uniform(1.0, 3.0)
        base_files = rng.uniform(2.0, 12.0)
        base_emails = rng.uniform(3.0, 15.0)
        base_http = rng.uniform(10.0, 60.0)

        for di, day in enumerate(dates):
            if day.weekday() >= 5 and rng.random() > 0.12:
                continue  # most users idle at weekends

            active_attack = m_start <= di <= m_end

            # --- logon ---
            n_lg = max(1, int(rng.poisson(base_logons * (1.6 if active_attack else 1.0))))
            for _ in range(n_lg):
                hour = (int(rng.integers(19, 24)) if (active_attack and rng.random() < 0.55)
                        else int(np.clip(rng.normal(9, 1.6), 6, 19)))
                ts = day + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
                pc = f"PC-{int(rng.integers(1000, 1010))}"
                logon.append({"id": f"{{L{len(logon)}}}", "date": ts, "user": u,
                              "pc": pc, "activity": "Logon"})
                logon.append({"id": f"{{L{len(logon)}}}", "date": ts + pd.Timedelta(hours=int(rng.integers(1, 6))),
                              "user": u, "pc": pc, "activity": "Logoff"})

            # --- device ---
            p_dev = 0.65 if active_attack else 0.06
            if rng.random() < p_dev:
                for _ in range(int(rng.integers(1, 4)) if active_attack else 1):
                    ts = day + pd.Timedelta(hours=int(rng.integers(8, 23)))
                    device.append({"id": f"{{D{len(device)}}}", "date": ts, "user": u,
                                   "pc": f"PC-{int(rng.integers(1000, 1010))}",
                                   "activity": "Connect"})

            # --- file ---
            n_f = int(rng.poisson(base_files * (4.0 if active_attack else 1.0)))
            for _ in range(n_f):
                ts = day + pd.Timedelta(hours=int(rng.integers(7, 23)))
                to_rem = (rng.random() < 0.55) if active_attack else (rng.random() < 0.02)
                file_ev.append({"id": f"{{F{len(file_ev)}}}", "date": ts, "user": u,
                                "pc": f"PC-{int(rng.integers(1000, 1010))}",
                                "filename": f"doc_{int(rng.integers(0, 9999))}.{rng.choice(['doc','pdf','zip','jpg'])}",
                                "to_removable_media": bool(to_rem)})

            # --- email ---
            n_e = int(rng.poisson(base_emails * (1.5 if active_attack else 1.0)))
            for _ in range(n_e):
                ts = day + pd.Timedelta(hours=int(rng.integers(7, 22)))
                external = (rng.random() < 0.5) if active_attack else (rng.random() < 0.08)
                dom = "gmail.com" if external else "dtaa.com"
                email_ev.append({"id": f"{{E{len(email_ev)}}}", "date": ts, "user": u,
                                 "pc": f"PC-{int(rng.integers(1000, 1010))}",
                                 "to": f"user{int(rng.integers(0,500))}@{dom}",
                                 "cc": "", "bcc": "", "from": f"{u}@dtaa.com",
                                 "size": int(rng.integers(2_000, 4_000_000)),
                                 "attachments": int(rng.integers(0, 4)) if external else int(rng.integers(0, 2)),
                                 "content": ""})

            # --- http ---
            n_h = int(rng.poisson(base_http))
            for _ in range(n_h):
                ts = day + pd.Timedelta(hours=int(rng.integers(7, 22)))
                http_ev.append({"id": f"{{H{len(http_ev)}}}", "date": ts, "user": u,
                                "pc": f"PC-{int(rng.integers(1000, 1010))}",
                                "url": f"http://site{int(rng.integers(0,2000))}.com/p",
                                "content": ""})

    frames = {
        "logon.csv": pd.DataFrame(logon),
        "device.csv": pd.DataFrame(device),
        "file.csv": pd.DataFrame(file_ev),
        "email.csv": pd.DataFrame(email_ev),
        "http.csv": pd.DataFrame(http_ev),
        "LDAP.csv": ldap,
        "insiders.csv": pd.DataFrame(insiders),
    }
    for name, df in frames.items():
        if "date" in df.columns:
            df = df.sort_values("date")
        df.to_csv(out_dir / name, index=False)

    # Provenance marker — consumed by ingest and stamped onto every output.
    (out_dir / "PROVENANCE.txt").write_text(
        "SYNTHETIC\n"
        "Generated by src/synth.py as a development harness.\n"
        "Metrics derived from this data are NOT valid research findings.\n"
    )

    return {name: len(df) for name, df in frames.items()}


if __name__ == "__main__":
    summary = generate()
    for k, v in summary.items():
        print(f"{k:16s} {v:>10,} rows")
