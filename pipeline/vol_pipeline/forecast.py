"""Daily forecast: the champion's next-3-session variance for every symbol, plus the EWMA baseline.

    python -m vol_pipeline.forecast                    # BigQuery bars -> gs://<project>-ml/forecasts
    python -m vol_pipeline.forecast --out ./forecasts  # write to a local folder instead

Resolves models:/vol-har@champion to a version number first, so the run
records exactly which version produced the numbers even if the alias moves.
The EWMA baseline is published next to it (variant "ewma"), computed exactly
as in the training backtest, so dashboards and live scoring compare the two
on the same days. Writes <out>/dt=<session>/forecasts.parquet (BigQuery:
pm_ml.forecasts) and logs a run in experiment "vol-forecast-daily".
Re-running for the same session overwrites that session's file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging

import pandas as pd
import pyarrow as pa

from vol_pipeline import data, settings, tracking

log = logging.getLogger("vol_pipeline.forecast")


def ewma_baseline(daily: pd.DataFrame, session: dt.date) -> pd.DataFrame:
    """RiskMetrics EWMA forecasts made at `session`'s close, as in the backtest."""
    from core import volmodels as vm

    ds = vm.har_features(vm.daily_variance(daily), settings.HORIZON)
    ds["forecast_var"] = vm.ewma_forecast(ds)
    last = ds[ds["date"].dt.date == session].dropna(subset=[*vm.FEATURES, "forecast_var"])
    out = last[["symbol", "date", *vm.FEATURES, "forecast_var"]].reset_index(drop=True)
    out["forecast_vol"] = vm.annualized_vol(out["forecast_var"], settings.HORIZON)
    return out.assign(model_name="ewma", model_version="", variant="ewma")


def run(daily: pd.DataFrame, *, out: str = settings.FORECASTS_URI,
        alias: str = settings.CHAMPION) -> pd.DataFrame:
    import mlflow

    mv = mlflow.MlflowClient().get_model_version_by_alias(settings.MODEL_NAME, alias)
    version = str(mv.version)
    variant = f"har_{mv.tags['pooling']}" if "pooling" in mv.tags else settings.MODEL_NAME
    model = mlflow.pyfunc.load_model(f"models:/{settings.MODEL_NAME}/{version}")
    session = daily["date"].max().date()

    mlflow.set_experiment(settings.FORECAST_EXPERIMENT)
    with mlflow.start_run(run_name=f"forecast-{session}") as run:
        mlflow.set_tags(tracking.context_tags() | {"model_version": version, "variant": variant})
        mlflow.log_params({"model": f"{settings.MODEL_NAME}/{version}", "alias": alias,
                           "session": session, "horizon": settings.HORIZON})
        preds = model.predict(daily)
        champion = preds[(preds["date"].dt.date == session) & preds["forecast_var"].notna()].assign(
            model_name=settings.MODEL_NAME, model_version=version, variant=variant)
        skipped = sorted(set(daily["symbol"]) - set(champion["symbol"]))
        if skipped:  # no bar today, a halt or bad print in the last month, or not in the model yet
            log.warning("no forecast for %d symbols: %s", len(skipped), ", ".join(skipped))
            mlflow.log_text("\n".join(skipped) + "\n", "skipped_symbols.txt")
        baseline = ewma_baseline(daily, session)

        frame = pd.concat([champion, baseline], ignore_index=True).rename(columns={"date": "as_of"}).assign(
            as_of=lambda d: d["as_of"].dt.date, horizon=settings.HORIZON, run_id=run.info.run_id,
            created_at=pd.Timestamp.now(tz="UTC"))
        table = pa.Table.from_pandas(frame[settings.FORECASTS_SCHEMA.names], schema=settings.FORECASTS_SCHEMA,
                                     preserve_index=False)
        dest = f"{out.rstrip('/')}/dt={session}/forecasts.parquet"
        data.write_parquet(table, dest)
        mlflow.set_tag("output", dest)
        mlflow.log_metrics({"n_symbols": len(champion), "n_skipped": len(skipped),
                            "median_forecast_vol": float(champion["forecast_vol"].median()),
                            "max_forecast_vol": float(champion["forecast_vol"].max()),
                            "median_ewma_vol": float(baseline["forecast_vol"].median())})
        side_by_side = champion.set_index("symbol")[["forecast_vol"]].join(
            baseline.set_index("symbol")["forecast_vol"].rename("ewma_vol"))
        mlflow.log_text(side_by_side.sort_values("forecast_vol", ascending=False).to_csv(float_format="%.4f"),
                        "forecasts.csv")
        log.info("%d forecasts for %s from %s/%s (+%d EWMA) -> %s",
                 len(champion), session, settings.MODEL_NAME, version, len(baseline), dest)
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
