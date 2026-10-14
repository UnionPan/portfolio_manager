"""One-off cleanup of the ML platform (2026-10-13). Dry run by default.

    python scripts/cleanup_ml.py            # list what would be deleted
    python scripts/cleanup_ml.py --apply    # delete it

What goes:
  1. MLflow, experiment vol-forecast: the 6 single-horizon training runs of 2026-10-05..06
     (and their candidate child runs), superseded by the per-horizon runs from 2026-10-07.
  2. MLflow registered model vol-har (6 versions): the pre-2026-10-07 model (H = 3, lag 0),
     replaced by vol-har-h1..h21. Its forecasts stay in BigQuery pm_ml.forecasts.
  3. gs://<project>-ml/archive/: risk scores from before the look-ahead fix (52b59b2).
  4. The per-day copies of bars_1d, universe and dividends under snapshots/ (S3, and the GCS
     mirror, which no longer copies that folder) and the one audit file written with them:
     replaced by history/, which keeps a table only when a rewrite changes past rows.

Then purge everything MLflow holds as deleted (experiments: Default, smoke tests, MLflow Demo,
the tutorial sandboxes, portfolio-agents; and the runs above) with `mlflow gc`, which also
removes their artifact files. That needs the tracking database: its URI is read from Secret
Manager (mlflow-db-uri) into the environment of the gc process only, never printed.

Needs the MLflow proxy (`gcloud run services proxy mlflow --port=5055`), .env's Google
credentials, and an AWS login (`aws login`) for the S3 part.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "portfolio-manager-lake"
TRACKING = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5055")
LEGACY_MODEL = "vol-har"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete (default: only list)")
    args = ap.parse_args()
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import mlflow
    from google.cloud import storage
    from mlflow.entities import ViewType

    mlflow.set_tracking_uri(TRACKING)
    client = mlflow.MlflowClient()
    verb = "deleting" if args.apply else "would delete"

    # 1. legacy training runs
    exp = client.get_experiment_by_name("vol-forecast")
    runs = client.search_runs([exp.experiment_id], max_results=5000)
    legacy = [r for r in runs if "mlflow.parentRunId" not in r.data.tags and not r.info.run_name.startswith("train-h")]
    ids = {r.info.run_id for r in legacy}
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") in ids]
    print(f"1. vol-forecast: {verb} {len(legacy)} legacy training runs and their {len(children)} child runs:")
    for r in legacy:
        print(f"     {r.info.run_name}  ({r.data.tags.get('runner', '?')}, commit {r.data.tags.get('mlflow.source.git.commit', '-')[:7]})")
    if args.apply:
        for r in legacy + children:
            client.delete_run(r.info.run_id)

    # 2. legacy registered model
    try:
        versions = client.search_model_versions(f"name='{LEGACY_MODEL}'")
        print(f"2. {verb} registered model {LEGACY_MODEL} ({len(versions)} versions)")
        if args.apply:
            client.delete_registered_model(LEGACY_MODEL)
    except mlflow.exceptions.MlflowException:
        print(f"2. registered model {LEGACY_MODEL}: already gone")

    # 3. archived risk scores
    bucket = storage.Client(project=PROJECT).bucket(f"{PROJECT}-ml")
    archived = list(bucket.list_blobs(prefix="archive/"))
    print(f"3. {verb} gs://{bucket.name}/archive/ ({len(archived)} files, {sum(b.size for b in archived) / 1e6:.1f} MB)")
    if args.apply and archived:
        for i in range(0, len(archived), 100):
            with storage.Client(project=PROJECT).batch():
                for b in archived[i:i + 100]:
                    b.delete()

    # 4. the old per-day snapshots, S3 and the GCS mirror
    import boto3

    s3 = boto3.client("s3", region_name="us-east-1")
    lake = f"pm-data-{boto3.client('sts').get_caller_identity()['Account']}-us-east-1"
    old_keys = [o["Key"] for prefix in ("snapshots/", "audit/bars_1d/")
                for page in s3.get_paginator("list_objects_v2").paginate(Bucket=lake, Prefix=prefix)
                for o in page.get("Contents", [])]
    mirrored = list(storage.Client(project=PROJECT).bucket(f"{PROJECT}-mirror").list_blobs(prefix="snapshots/"))
    print(f"4. {verb} {len(old_keys)} S3 objects under snapshots/ and audit/bars_1d/, "
          f"and {len(mirrored)} mirrored copies in gs://{PROJECT}-mirror/snapshots/")
    if args.apply:
        for i in range(0, len(old_keys), 1000):
            s3.delete_objects(Bucket=lake, Delete={"Objects": [{"Key": k} for k in old_keys[i:i + 1000]], "Quiet": True})
        for b in mirrored:
            b.delete()

    # 5. purge what MLflow holds as deleted
    gone_exps = [e for e in client.search_experiments(view_type=ViewType.DELETED_ONLY)]
    print(f"5. {'purging' if args.apply else 'would purge'} {len(gone_exps)} deleted experiments "
          f"({', '.join(e.name for e in gone_exps)}) and every deleted run, with their artifact files")
    if args.apply:
        uri = subprocess.run(["gcloud", "secrets", "versions", "access", "latest", "--secret=mlflow-db-uri",
                              f"--project={PROJECT}"], capture_output=True, text=True, check=True).stdout.strip()
        # the URI reaches `mlflow gc` through this child's environment only: not in argv, not printed
        env = {**os.environ, "PM_MLFLOW_DB_URI": uri}
        code = ("import os, sys; from mlflow.cli import gc; "
                "sys.argv = ['mlflow-gc', '--backend-store-uri', os.environ['PM_MLFLOW_DB_URI'], '--older-than', '0d']; gc()")
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        out = (result.stdout + result.stderr).replace(uri, "<mlflow-db-uri>")
        print("   " + out.strip().replace("\n", "\n   ")[-2000:])
        if result.returncode:
            return result.returncode
    if not args.apply:
        print("\nNothing deleted. Run with --apply to delete the above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
