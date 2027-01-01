"""Preflight validation of data/raw before running the pipeline.

    python -m src.check_data

Inspects whatever is in data/raw and reports what was found, what is missing,
and any schema surprises — in seconds, rather than after a multi-hour
ingestion run fails or, worse, silently produces an empty feature table.

Written after discovering three failure modes in real CERT releases, each of
which fails silently rather than raising:

  1. Activity streams may prefix users with a domain ("DTAA/KEE0997") while
     LDAP and the answer key use the bare ID. Unnormalised, every activity
     row is filtered out.
  2. Some streams ship with no header row, so the first data record is
     promoted to column names and the stream is skipped.
  3. Column sets differ between releases: r4.2 file.csv has no
     to_removable_media field, though r5.x and r6.x do.
"""
from __future__ import annotations

import sys

import pandas as pd

from . import config as C
from . import ingest

OK, WARN, FAIL = "  [ok]  ", "  [warn]", "  [FAIL]"


def _peek(path, n=3):
    has_header = ingest._has_header(path)
    kw = dict(header=0) if has_header else dict(header=None)
    df = pd.read_csv(path, nrows=n, on_bad_lines="skip", low_memory=False, **kw)
    return has_header, df


def main() -> int:
    print("=" * 68)
    print("  CERT data preflight check")
    print("=" * 68)
    print(f"  Looking in: {C.RAW}\n")

    problems, warnings = [], []

    # ---------------------------------------------------------- provenance
    prov = ingest.data_provenance()
    print(f"  Provenance : {prov}")
    if prov == "SYNTHETIC":
        print(f"{WARN} PROVENANCE.txt marks this as synthetic development data.")
        print("         Delete data/raw/PROVENANCE.txt before using real CERT files.")
        warnings.append("synthetic marker present")
    print()

    # ------------------------------------------------------------- streams
    print("  Activity streams")
    print("  " + "-" * 64)
    user_formats = {}
    for name, fname in ingest.STREAM_FILES.items():
        path = ingest._find(fname)
        if path is None:
            if name == "http" and C.HTTP_MODE == "skip":
                print(f"{OK} {name:8s} skipped by configuration")
            else:
                print(f"{WARN} {name:8s} not found")
                warnings.append(f"{name} missing")
            continue

        try:
            has_header, df = _peek(path)
        except Exception as exc:
            print(f"{FAIL} {name:8s} unreadable: {exc}")
            problems.append(f"{name} unreadable")
            continue

        size_mb = path.stat().st_size / 1e6
        cols = [str(c).strip().lower() for c in df.columns]
        expected = ingest.EXPECTED_COLUMNS.get(name, [])

        flag = OK
        notes = []
        if not has_header:
            notes.append("no header row (names will be supplied)")
            flag = WARN
        missing = [c for c in ("date", "user") if c not in cols and has_header]
        if missing:
            notes.append(f"missing {missing}")
            flag = FAIL
            problems.append(f"{name} missing {missing}")
        extra = [c for c in cols if expected and c not in expected] if has_header else []
        if extra:
            notes.append(f"unexpected columns {extra}")

        print(f"{flag} {name:8s} {size_mb:9.1f} MB  "
              f"{'header' if has_header else 'headerless'}"
              + (f"  — {'; '.join(notes)}" if notes else ""))

        if has_header and "user" in cols:
            sample = str(df[df.columns[cols.index("user")]].iloc[0])
        elif not has_header and df.shape[1] > 2:
            sample = str(df.iloc[0, 2])
        else:
            sample = ""
        if sample:
            user_formats[name] = sample

    # --------------------------------------------------------------- LDAP
    print("\n  Organisational metadata")
    print("  " + "-" * 64)
    try:
        ldap = ingest.load_ldap()
        print(f"{OK} LDAP     {len(ldap):,} users, columns {list(ldap.columns)}")
        if ldap["role"].nunique() <= 1:
            print(f"{WARN} only one distinct role — relational (peer z-score) "
                  "features will carry no signal")
            warnings.append("no role diversity")
        user_formats["LDAP"] = str(ldap["user_id"].iloc[0])
    except Exception as exc:
        print(f"{FAIL} LDAP     {exc}")
        problems.append("LDAP unreadable")
        ldap = None

    # ------------------------------------------------------- ground truth
    print("\n  Ground truth")
    print("  " + "-" * 64)
    try:
        ins = ingest.load_insiders()
        print(f"{OK} insiders {len(ins)} malicious users for this release")
        if len(ins) == 0:
            print(f"{FAIL} no malicious users matched — check the dataset filter "
                  "in ingest.load_insiders()")
            problems.append("no malicious users")
        else:
            print(f"         window {ins['start'].min().date()} "
                  f"to {ins['end'].max().date()}")
            user_formats["insiders"] = str(ins["user"].iloc[0])
    except Exception as exc:
        print(f"{FAIL} insiders {exc}")
        problems.append("ground truth missing")
        ins = None

    # -------------------------------------------------- user ID consistency
    print("\n  User ID format consistency")
    print("  " + "-" * 64)
    for k, v in user_formats.items():
        norm = ingest.normalise_user(pd.Series([v])).iloc[0]
        marker = "  ->  " + norm if norm != v else ""
        print(f"         {k:10s} {v}{marker}")
    normed = {ingest.normalise_user(pd.Series([v])).iloc[0] for v in user_formats.values()}
    raw_forms = set(user_formats.values())
    if len(raw_forms) > 1 and len(normed) <= len(raw_forms):
        print(f"{OK} differing raw formats will be normalised before matching")

    # ------------------------------------- do labels actually match users?
    if ldap is not None and ins is not None and len(ins):
        overlap = set(ins["user"]) & set(ldap["user_id"])
        if overlap:
            print(f"{OK} {len(overlap)} malicious users matched against LDAP")
        else:
            print(f"{FAIL} NO malicious users matched LDAP — labelling will "
                  "produce zero positives")
            problems.append("label/LDAP user mismatch")

    # ------------------------------------------------------------ verdict
    print("\n" + "=" * 68)
    if problems:
        print(f"  {len(problems)} blocking problem(s):")
        for p in problems:
            print(f"    - {p}")
        print("\n  Fix these before running the pipeline. See USER_GUIDE.md §12.")
    elif warnings:
        print(f"  Ready to run, with {len(warnings)} warning(s):")
        for w in warnings:
            print(f"    - {w}")
    else:
        print("  All checks passed. Run:  python run.py")
    print("=" * 68)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
