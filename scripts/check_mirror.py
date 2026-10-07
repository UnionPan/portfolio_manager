"""Check that the GCP mirror is identical to the AWS lake.

    python scripts/check_mirror.py              # files + query fingerprints
    python scripts/check_mirror.py --files-only

1. Files: per table, the number of objects and total bytes in S3 vs GCS.
2. Queries: the same SQL on Athena (AWS) and BigQuery (GCP), per table:
   row counts, distinct keys, date ranges, sums.

Needs `aws login` (AWS side) and gcloud credentials for the GCP project.
Exits non-zero on any mismatch. Note the mirror syncs daily at 12:30 UTC, so
right after an AWS job writes, the two sides differ until the next sync
(run it on demand: gcloud transfer jobs run <job> --project <project>).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GCP_PROJECT = "portfolio-manager-lake"
GCS_BUCKET = f"{GCP_PROJECT}-mirror"
BQ_DATASET = "pm_lake"
TABLES = ("bars_1m", "quotes", "bars_1d", "earnings", "macro_daily", "universe", "dividends")

# One fingerprint query per table, valid in both Athena (Trino) and BigQuery SQL.
FINGERPRINTS = {
    "bars_1m": "SELECT count(*) AS n_rows, count(DISTINCT symbol) AS symbols, count(DISTINCT dt) AS days, "
               "min(dt) AS first_dt, max(dt) AS last_dt, sum(volume) AS volume FROM {t}",
    "quotes": "SELECT count(*) AS n_rows, count(DISTINCT dt) AS days, count(DISTINCT snapshot_ts) AS snapshots, "
              "count(observed_at) AS with_observed_at FROM {t}",
    "bars_1d": "SELECT count(*) AS n_rows, count(DISTINCT symbol) AS symbols, min(date) AS first_day, "
               "max(date) AS last_day, sum(volume) AS volume FROM {t}",
    "earnings": "SELECT count(*) AS n_rows, count(DISTINCT dt) AS snapshots, count(DISTINCT symbol) AS symbols, "
                "max(report_date) AS last_report FROM {t}",
    "macro_daily": "SELECT count(*) AS n_rows, count(DISTINCT series_id) AS series, max(date) AS last_obs FROM {t}",
    "universe": "SELECT count(*) AS n_rows, count(DISTINCT sector) AS sectors FROM {t}",
    "dividends": "SELECT count(*) AS n_rows, count(DISTINCT symbol) AS symbols, max(ex_date) AS last_ex, "
                 "sum(amount) AS amount FROM {t}",
}


def s3_files(bucket: str) -> dict[str, tuple[int, int]]:
    from core import store

    s3 = store.config().session().client("s3")
    out: dict[str, list[int]] = {t: [0, 0] for t in TABLES}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents", []):
            t = o["Key"].split("/", 1)[0]
            if t in out:
                out[t][0] += 1
                out[t][1] += o["Size"]
    return {t: (n, b) for t, (n, b) in out.items()}


def gcs_files() -> dict[str, tuple[int, int]]:
    raw = subprocess.run(
        ["gcloud", "storage", "objects", "list", f"gs://{GCS_BUCKET}/**",
         f"--project={GCP_PROJECT}", "--format=json(name,size)"],
        check=True, capture_output=True, text=True).stdout
    out: dict[str, list[int]] = {t: [0, 0] for t in TABLES}
    for o in json.loads(raw or "[]"):
        t = o["name"].split("/", 1)[0]
        if t in out:
            out[t][0] += 1
            out[t][1] += int(o["size"])
    return {t: (n, b) for t, (n, b) in out.items()}


def athena(sql: str) -> dict[str, str]:
    from core import store

    row = store.sql(sql).iloc[0].to_dict()
    return {k: _norm(v) for k, v in row.items()}


def bigquery(sql: str) -> dict[str, str]:
    proc = subprocess.run(
        ["bq", f"--project_id={GCP_PROJECT}", f"--dataset_id={GCP_PROJECT}:{BQ_DATASET}", "query",
         "--nouse_legacy_sql", "--format=json", sql],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"BigQuery: {(proc.stdout or proc.stderr).strip()[:400]}")
    return {k: _norm(v) for k, v in json.loads(proc.stdout)[0].items()}


def _norm(v: object) -> str:
    """Compare values across engines: numbers as numbers, dates as YYYY-MM-DD."""
    s = str(v)
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else f"{f:.6g}"
    except ValueError:
        return s[:10] if len(s) >= 10 and s[4] == "-" and s[7] == "-" else s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--files-only", action="store_true")
    args = ap.parse_args()

    from core import store

    ok = True
    s3, gcs = s3_files(store.config().bucket), gcs_files()
    print(f"{'table':12s} {'S3 files':>9s} {'GCS files':>10s} {'S3 MB':>9s} {'GCS MB':>9s}")
    for t in TABLES:
        same = s3[t] == gcs[t]
        ok &= same
        print(f"{t:12s} {s3[t][0]:9d} {gcs[t][0]:10d} {s3[t][1] / 1e6:9.2f} {gcs[t][1] / 1e6:9.2f}"
              f"  {'ok' if same else 'MISMATCH'}")
    if not args.files_only:
        print()
        for t in TABLES:
            sql = FINGERPRINTS[t].format(t=t)
            a, b = athena(sql), bigquery(sql)
            same = a == b
            ok &= same
            print(f"{t:12s} {'ok' if same else 'MISMATCH'}  athena={a}" + ("" if same else f"\n{'':12s}           bigquery={b}"))
    print("\nmirror is identical" if ok else "\nmirror differs (if an AWS job ran after the last sync, re-run the sync)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
