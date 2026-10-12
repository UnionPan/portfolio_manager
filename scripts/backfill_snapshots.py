"""Keep the versions S3 still holds of the tables rewritten in place as snapshots.

    python scripts/backfill_snapshots.py            # copy what is missing
    python scripts/backfill_snapshots.py --dry-run  # list it

Before snapshots existed (pm_pipeline.lake: snapshots/<table>/version=<UTC time>/), the
only history of bars_1d, universe and dividends was S3's object versions (kept 30 days,
now a year). This copies each one that differs from the version before it, server-side and
byte for byte, under the name of the time it was written. Safe to re-run: versions already
kept are skipped. Needs AWS credentials for the data stack's account (`aws login`).
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

import boto3
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from pm_pipeline import lake  # noqa: E402

LIVE_KEYS = {lake.DAILY: lake.DAILY_FILE, lake.UNIVERSE: f"{lake.UNIVERSE}/universe.parquet",
             lake.DIVIDENDS: lake.DIVIDENDS_FILE}


def bucket_name() -> str:
    if name := os.environ.get("PM_LAKE_BUCKET"):
        return name
    outputs = boto3.client("cloudformation").describe_stacks(StackName="PortfolioManagerData")["Stacks"][0]["Outputs"]
    return next(o["OutputValue"] for o in outputs if "ucket" in o["OutputKey"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    s3 = boto3.client("s3")
    bucket = bucket_name()
    lk = lake.Lake(bucket, s3)
    for table in lake.SNAPSHOT_TABLES:
        key = LIVE_KEYS[table]
        kept = set(lk.snapshot_versions(table))
        versions = sorted(s3.list_object_versions(Bucket=bucket, Prefix=key).get("Versions", []),
                          key=lambda v: v["LastModified"])
        previous = None
        for v in (v for v in versions if v["Key"] == key):
            name = lake.snapshot_version(v["LastModified"])
            body = s3.get_object(Bucket=bucket, Key=key, VersionId=v["VersionId"])["Body"].read()
            data = lake.stable(pq.read_table(io.BytesIO(body)))
            changed = previous is None or not data.equals(previous)
            previous = data
            if not changed or name in kept:
                print(f"  {table} {name}: {'kept already' if name in kept else 'unchanged, skipped'}")
                continue
            print(f"  {table} {name}: {'would keep' if args.dry_run else 'kept'} ({data.num_rows:,} rows)")
            if not args.dry_run:
                s3.copy_object(Bucket=bucket, Key=lake.snapshot_key(table, name),
                               CopySource={"Bucket": bucket, "Key": key, "VersionId": v["VersionId"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
