"""
Phase 1 entry point: raw CERT v4.2 logs -> labelled per-user-per-day Parquet.

Usage:
    python run_phase1.py                 # build from data/raw
    python run_phase1.py --verify        # rebuild and compare checksums

The --verify flag is what evidences the idempotency claim in Section 4.5 of
the contextual report: the same raw input must produce a byte-identical
Parquet output on a second run.
"""
import argparse
import time

from src import config, features, labels
from src.io_utils import LOG, file_checksum, write_manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="rebuild and compare checksum against the manifest")
    args = ap.parse_args()

    prior = None
    if args.verify and config.FEATURE_TABLE.exists():
        prior = file_checksum(config.FEATURE_TABLE)
        LOG.info("Prior checksum: %s", prior[:16])

    t0 = time.time()
    df = features.build()
    df = labels.attach_labels(df)

    cols = features.feature_columns(df)
    df.to_parquet(config.FEATURE_TABLE, index=False)
    elapsed = time.time() - t0

    checksum = file_checksum(config.FEATURE_TABLE)
    write_manifest(config.FEATURE_MANIFEST, {
        "rows": int(len(df)),
        "users": int(df["user"].nunique()),
        "days": int(df["day"].nunique()),
        "n_model_features": len(cols),
        "model_features": cols,
        "positive_rate": float(df["is_malicious"].mean()),
        "n_malicious_user_days": int(df["is_malicious"].sum()),
        "build_seconds": round(elapsed, 1),
        "sha256": checksum,
        "random_seed": config.RANDOM_SEED,
    })

    LOG.info("=" * 62)
    LOG.info("Phase 1 complete in %.1fs", elapsed)
    LOG.info("  rows            : %d", len(df))
    LOG.info("  users           : %d", df["user"].nunique())
    LOG.info("  model features  : %d", len(cols))
    LOG.info("  positive rate   : %.4f%%", df["is_malicious"].mean() * 100)
    LOG.info("  output          : %s", config.FEATURE_TABLE)
    LOG.info("  sha256          : %s", checksum[:32])
    LOG.info("=" * 62)

    if args.verify and prior:
        if prior == checksum:
            LOG.info("IDEMPOTENCY CHECK PASSED -- output byte-identical")
        else:
            LOG.error("IDEMPOTENCY CHECK FAILED -- output changed between runs")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
