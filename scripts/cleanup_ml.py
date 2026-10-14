"""One-off cleanup after moving to train-in-the-cloud, serve-in-the-dashboard (2026-10-14). Dry run by default.

    python scripts/cleanup_ml.py                    # list everything that would go
    python scripts/cleanup_ml.py --apply            # delete it all, in this order
    python scripts/cleanup_ml.py --apply --only gcs # one step: gcs, mlflow or snapshots

Steps:
  gcs        empty gs://<project>-ml (forecasts, scores, risk scores, backtest copies, the
             pre-fix archive), so `terraform apply` can remove the bucket and the pm_ml tables
  mlflow     delete the experiments of the removed jobs (vol-forecast-daily, vol-forecast-live,
             risk-model, risk-model-live, decision-backtest), the 6 single-horizon training runs
             of 2026-10-05..06 in vol-forecast and the registered model vol-har (pre-2026-10-07),
             then purge everything MLflow holds as deleted (`mlflow gc`, artifact files included).
             The database URI is read from Secret Manager into the gc process's environment only.
  snapshots  the per-day copies under snapshots/ (S3 and the GCS mirror) and the audit file
             written with them, replaced by history/ (pm_pipeline.lake)

Order for the deploy: gcs, then `terraform apply` in pipeline/gcp (removes the jobs, schedules,
tables, bucket and alerts), then mlflow and snapshots. Needs the MLflow proxy or a gcloud login,
.env's Google credentials, and `aws login` for the S3 part.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "portfolio-manager-lake"
TRACKING = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5055")
REMOVED_EXPERIMENTS = ("vol-forecast-daily", "vol-forecast-live", "risk-model", "risk-model-live", "decision-backtest")
LEGACY_MODEL = "vol-har"
STEPS = ("gcs", "mlflow", "snapshots")


def gcs(apply: bool) -> None:
    from google.cloud import storage

    client = storage.Client(project=PROJECT)
    bucket = client.bucket(f"{PROJECT}-ml")
    blobs = list(bucket.list_blobs())
    tops: dict[str, int] = {}
    for b in blobs:
        tops[b.name.split("/")[0]] = tops.get(b.name.split("/")[0], 0) + 1
    print(f"gcs: {'deleting' if apply else 'would delete'} {len(blobs)} files in gs://{bucket.name} "
          f"({', '.join(f'{k}/ {n}' for k, n in sorted(tops.items()))})")
    if apply:  # the blobs belong to this client, so their deletes join its batch
        for i in range(0, len(blobs), 100):
            with client.batch():
                for b in blobs[i:i + 100]:
                    b.delete()


def mlflow_step(apply: bool) -> int:
    import mlflow
    from mlflow.entities import ViewType

    mlflow.set_tracking_uri(TRACKING)
    client = mlflow.MlflowClient(tracking_uri=TRACKING, registry_uri=TRACKING)
    verb = "deleting" if apply else "would delete"
    for name in REMOVED_EXPERIMENTS:
        exp = client.get_experiment_by_name(name)
        if exp is None or exp.lifecycle_stage == "deleted":
            print(f"mlflow: experiment {name}: already gone")
            continue
        runs = client.search_runs([exp.experiment_id], max_results=5000)
        print(f"mlflow: {verb} experiment {name} ({len(runs)} runs)")
        if apply:
            client.delete_experiment(exp.experiment_id)

    exp = client.get_experiment_by_name("vol-forecast")
    runs = client.search_runs([exp.experiment_id], max_results=5000)
    legacy = [r for r in runs if "mlflow.parentRunId" not in r.data.tags and not r.info.run_name.startswith("train-h")]
    ids = {r.info.run_id for r in legacy}
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") in ids]
    print(f"mlflow: vol-forecast: {verb} {len(legacy)} single-horizon training runs and their {len(children)} child runs")
    if apply:
        for r in legacy + children:
            client.delete_run(r.info.run_id)
    try:
        versions = client.search_model_versions(f"name='{LEGACY_MODEL}'")
        print(f"mlflow: {verb} registered model {LEGACY_MODEL} ({len(versions)} versions)")
        if apply:
            client.delete_registered_model(LEGACY_MODEL)
    except mlflow.exceptions.MlflowException:
        print(f"mlflow: registered model {LEGACY_MODEL}: already gone")

    gone = client.search_experiments(view_type=ViewType.DELETED_ONLY)
    print(f"mlflow: {'purging' if apply else 'would purge'} {len(gone)} deleted experiments "
          f"({', '.join(e.name for e in gone)}) and every deleted run, with their artifact files")
    if not apply:
        return 0
    uri = subprocess.run(["gcloud", "secrets", "versions", "access", "latest", "--secret=mlflow-db-uri",
                          f"--project={PROJECT}"], capture_output=True, text=True, check=True).stdout.strip()
    # the URI reaches `mlflow gc` through this child's environment only: not in argv, not printed
    code = ("import os, sys; from mlflow.cli import gc; "
            "sys.argv = ['mlflow-gc', '--backend-store-uri', os.environ['PM_MLFLOW_DB_URI']]; gc()")
    # the Postgres driver the MLflow server image installs (pipeline/gcp/mlflow/Dockerfile), for this run only
    result = subprocess.run(["uv", "run", "--with", "psycopg[binary]>=3.2", "python", "-c", code],
                            cwd=ROOT, env={**os.environ, "PM_MLFLOW_DB_URI": uri}, capture_output=True, text=True)
    print("   " + (result.stdout + result.stderr).replace(uri, "<mlflow-db-uri>").strip()[-1500:].replace("\n", "\n   "))
    return result.returncode


def snapshots(apply: bool) -> None:
    import boto3
    from google.cloud import storage

    s3 = boto3.client("s3", region_name="us-east-1")
    lake = f"pm-data-{boto3.client('sts').get_caller_identity()['Account']}-us-east-1"
    keys = [o["Key"] for prefix in ("snapshots/", "audit/bars_1d/")
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=lake, Prefix=prefix)
            for o in page.get("Contents", [])]
    mirrored = list(storage.Client(project=PROJECT).bucket(f"{PROJECT}-mirror").list_blobs(prefix="snapshots/"))
    print(f"snapshots: {'deleting' if apply else 'would delete'} {len(keys)} S3 objects (snapshots/, audit/bars_1d/) "
          f"and {len(mirrored)} copies in gs://{PROJECT}-mirror/snapshots/")
    if apply:
        for i in range(0, len(keys), 1000):
            s3.delete_objects(Bucket=lake, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})
        for b in mirrored:
            b.delete()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete (default: only list)")
    ap.add_argument("--only", choices=STEPS, help="run one step")
    args = ap.parse_args()
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    status = 0
    for step in (args.only,) if args.only else STEPS:
        try:
            if step == "gcs":
                gcs(args.apply)
            elif step == "mlflow":
                status |= mlflow_step(args.apply)
            else:
                snapshots(args.apply)
        except Exception as exc:  # e.g. an expired AWS login: report it, go on with the other steps
            print(f"{step}: FAILED ({type(exc).__name__}: {str(exc)[:200]})")
            status = 1
    if not args.apply:
        print("\nNothing deleted. Run with --apply to delete the above.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
