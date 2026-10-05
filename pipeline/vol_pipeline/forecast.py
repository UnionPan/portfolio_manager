"""Daily forecast: the champion model's next-3-session variance for every symbol.

    python -m vol_pipeline.forecast                    # BigQuery bars -> gs://<project>-ml/forecasts
    python -m vol_pipeline.forecast --out ./forecasts  # write to a local folder instead

Resolves models:/vol-har@champion to a version number first, so the run
records exactly which version produced the numbers even if the alias moves.
Writes <out>/dt=<session>/forecasts.parquet (BigQuery: pm_ml.forecasts) and
logs a run in experiment "vol-forecast-daily". Re-running for the same
session overwrites that session's file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from vol_pipeline import data, settings, tracking

log = logging.getLogger("vol_pipeline.forecast")


def write_parquet(table: pa.Table, uri: str) -> None:
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    if uri.startswith("gs://"):
        from google.cloud import storage

        bucket, _, key = uri.removeprefix("gs://").partition("/")
        storage.Client(project=settings.PROJECT).bucket(bucket).blob(key).upload_from_string(
            buf.getvalue(), content_type="application/vnd.apache.parquet")
    else:
        path = Path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.getvalue())


def run(daily: pd.DataFrame, *, out: str = settings.FORECASTS_URI,
        alias: str = settings.CHAMPION) -> pd.DataFrame:
    import mlflow

    client = mlflow.MlflowClient()
    version = str(client.get_model_version_by_alias(settings.MODEL_NAME, alias).version)
    model = mlflow.pyfunc.load_model(f"models:/{settings.MODEL_NAME}/{version}")
    session = daily["date"].max().date()

    mlflow.set_experiment(settings.FORECAST_EXPERIMENT)
    with mlflow.start_run(run_name=f"forecast-{session}") as run:
        mlflow.set_tags(tracking.context_tags() | {"model_version": version})
        mlflow.log_params({"model": f"{settings.MODEL_NAME}/{version}", "alias": alias,
                           "session": session, "horizon": settings.HORIZON})
        preds = model.predict(daily)
        fresh = preds[(preds["date"].dt.date == session) & preds["forecast_var"].notna()]
        skipped = sorted(set(daily["symbol"]) - set(fresh["symbol"]))
        if skipped:  # no bar today, a halt or bad print in the last month, or not in the model yet
            log.warning("no forecast for %d symbols: %s", len(skipped), ", ".join(skipped))
            mlflow.log_text("\n".join(skipped) + "\n", "skipped_symbols.txt")

        frame = fresh.rename(columns={"date": "as_of"}).assign(
            as_of=lambda d: d["as_of"].dt.date, horizon=settings.HORIZON,
            model_name=settings.MODEL_NAME, model_version=version, run_id=run.info.run_id,
            created_at=pd.Timestamp.now(tz="UTC"))
        table = pa.Table.from_pandas(frame[settings.FORECASTS_SCHEMA.names], schema=settings.FORECASTS_SCHEMA,
                                     preserve_index=False)
        dest = f"{out.rstrip('/')}/dt={session}/forecasts.parquet"
        write_parquet(table, dest)
        mlflow.set_tag("output", dest)
        mlflow.log_metrics({"n_symbols": len(frame), "n_skipped": len(skipped),
                            "median_forecast_vol": float(frame["forecast_vol"].median()),
                            "max_forecast_vol": float(frame["forecast_vol"].max())})
        mlflow.log_text(frame.sort_values("forecast_vol", ascending=False)[
            ["symbol", "as_of", "forecast_vol", "forecast_var"]].to_csv(index=False, float_format="%.6g"),
            "forecasts.csv")
        log.info("%d forecasts for %s from %s/%s -> %s", len(frame), session, settings.MODEL_NAME, version, dest)
    return frame


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["bigquery", "local"], default="bigquery")
    ap.add_argument("--out", default=settings.FORECASTS_URI)
    ap.add_argument("--alias", default=settings.CHAMPION)
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    start = dt.date.today() - dt.timedelta(days=settings.FORECAST_LOOKBACK_DAYS)
    daily = data.daily_bars(start=start, source=args.source)
    run(daily, out=args.out, alias=args.alias)


if __name__ == "__main__":
    main()
