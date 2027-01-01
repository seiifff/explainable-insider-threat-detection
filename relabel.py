"""
Repair tool: re-apply labels to an existing feature table.

Use this if Phase 1 was run with an older `labels.py` that lacked the
release filter, so the Parquet contains labels drawn from every CERT
release rather than r4.2 alone.

The engineered features are unaffected -- only `is_malicious` and
`scenario` are rebuilt -- so this takes seconds instead of re-running the
full 45-minute ingest.

    python relabel.py            # show what would change
    python relabel.py --apply    # rewrite the Parquet

Requires the patched src/labels.py to be in place first.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src import config, labels
from src.io_utils import LOG, file_checksum, write_manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="write the corrected table (otherwise dry run)")
    args = ap.parse_args()

    if not config.FEATURE_TABLE.exists():
        raise SystemExit(f"No feature table at {config.FEATURE_TABLE}")

    df = pd.read_parquet(config.FEATURE_TABLE)
    LOG.info("Loaded %d rows from %s", len(df), config.FEATURE_TABLE.name)

    old_pos = int(df["is_malicious"].sum()) if "is_malicious" in df.columns else 0
    old_rate = old_pos / max(len(df), 1)

    features_only = df.drop(columns=[c for c in ("is_malicious", "scenario")
                                     if c in df.columns])
    fixed = labels.attach_labels(features_only)

    new_pos = int(fixed["is_malicious"].sum())
    new_rate = new_pos / max(len(fixed), 1)

    LOG.info("")
    LOG.info("=" * 58)
    LOG.info("  before : %6d positives  (%.4f%%)", old_pos, old_rate * 100)
    LOG.info("  after  : %6d positives  (%.4f%%)", new_pos, new_rate * 100)
    LOG.info("  delta  : %+6d", new_pos - old_pos)
    LOG.info("=" * 58)

    if new_pos == 0:
        LOG.error("Zero positives after relabelling -- check answers/insiders.csv "
                  "and config.DATASET_ID before proceeding.")

    users = fixed.loc[fixed["is_malicious"] == 1, "user"].nunique()
    LOG.info("  malicious users matched : %d", users)
    if new_pos:
        LOG.info("  positives per scenario  :\n%s",
                 fixed[fixed["is_malicious"] == 1].groupby("scenario").size().to_string())

    if not args.apply:
        LOG.info("")
        LOG.info("Dry run. Re-run with --apply to write the corrected table.")
        return

    backup = config.FEATURE_TABLE.with_suffix(".parquet.bak")
    if not backup.exists():
        backup.write_bytes(config.FEATURE_TABLE.read_bytes())
        LOG.info("Backup written to %s", backup.name)

    fixed.to_parquet(config.FEATURE_TABLE, index=False)
    checksum = file_checksum(config.FEATURE_TABLE)

    manifest = {}
    if config.FEATURE_MANIFEST.exists():
        manifest = json.loads(config.FEATURE_MANIFEST.read_text())
    manifest.update({
        "rows": int(len(fixed)),
        "n_malicious_user_days": new_pos,
        "positive_rate": float(new_rate),
        "sha256": checksum,
        "relabelled": True,
        "dataset_filter": config.DATASET_ID,
    })
    write_manifest(config.FEATURE_MANIFEST, manifest)

    LOG.info("Corrected table written. New sha256: %s", checksum[:32])


if __name__ == "__main__":
    main()
