"""Daily forecast: every horizon's champion and the EWMA baseline, for every symbol.

    python -m vol_pipeline.forecast                    # BigQuery bars -> gs://<project>-ml/forecasts
    python -m vol_pipeline.forecast --out ./forecasts  # write to a local folder instead

For each holding horizon H (settings.HORIZONS), resolves
models:/vol-har-h<H>@champion to a version number first, so the run records
exactly which version produced the numbers even if the alias moves. The EWMA
baseline is published next to it (variant "ewma"), computed exactly as in the
training backtest. A forecast made at session t covers sessions
t+1+lag .. t+lag+H (lag = 1: trade at the next close; docs/portfolio-engine.md).
Writes <out>/dt=<session>/forecasts.parquet (BigQuery: pm_ml.forecasts) and
logs a run in experiment "vol-forecast-daily". Re-running for the same
session overwrites that session's file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging

import pandas as pd
import pyarrow as pa

from vol_pipeline import data, settings, tracking

log = logging.getLogger("vol_pipeline.forecast")


def ewma_baseline(daily: pd.DataFrame, session: dt.date, horizon: int) -> pd.DataFrame:
    """RiskMetrics EWMA forecasts made at `session`'s close, as in the backtest."""
    from core import volmodels as vm

    ds = vm.har_features(vm.daily_variance(daily), horizon)
    ds["forecast_var"] = vm.ewma_forecast(ds)
    last = ds[ds["date"].dt.date == session].dropna(subset=[*vm.FEATURES, "forecast_var"])
    out = last[["symbol", "date", *vm.FEATURES, "forecast_var"]].reset_index(drop=True)
    out["forecast_vol"] = vm.annualized_vol(out["forecast_var"], horizon)
    return out.assign(model_name="ewma", model_version="", variant="ewma")


def _champion(horizon: int) -> tuple[str, str, object] | None:
    """(version, variant, loaded model) of vol-har-h<H>@champion, or None if there is none yet."""
    import mlflow

    name = settings.model_name(horizon)
    try:
        mv = mlflow.MlflowClient().get_model_version_by_alias(name, settings.CHAMPION)
    except mlflow.exceptions.MlflowException:
        return None
    variant = f"har_{mv.tags['pooling']}" if "pooling" in mv.tags else name
    return str(mv.version), variant, mlflow.pyfunc.load_model(f"models:/{name}/{mv.version}")


def run(daily: pd.DataFrame, *, out: str = settings.FORECASTS_URI,
        horizons: tuple[int, ...] = settings.HORIZONS) -> pd.DataFrame:
    import mlflow

    session = daily["date"].max().date()
    champions = {h: _champion(h) for h in horizons}
    missing = sorted(h for h, c in champions.items() if c is None)
    if missing:
        log.warning("no @champion yet for horizons %s: publishing only EWMA there", missing)

    mlflow.set_experiment(settings.FORECAST_EXPERIMENT)
    with mlflow.start_run(run_name=f"forecast-{session}") as run:
        mlflow.set_tags(tracking.context_tags() | {
            f"h{h}_model": f"{settings.model_name(h)}/{c[0]}" for h, c in champions.items() if c})
        mlflow.log_params({"session": session, "horizons": ",".join(map(str, horizons)), "lag": settings.LAG,
                           "missing_champions": ",".join(map(str, missing)) or "none"})
        frames, side_by_side = [], {}
        for h in horizons:
            parts = [ewma_baseline(daily, session, h)]
            c = champions[h]
            if c is not None:
                version, variant, model = c
                preds = model.predict(daily)
                champ = preds[(preds["date"].dt.date == session) & preds["forecast_var"].notna()]
                parts.append(champ.assign(model_name=settings.model_name(h), model_version=version,
                                          variant=variant))
                skipped = sorted(set(daily["symbol"]) - set(champ["symbol"]))
                if skipped:  # no bar today, a halt or bad print in the last month, or not in the model yet
                    mlflow.log_text("\n".join(skipped) + "\n", f"skipped_symbols_h{h}.txt")
                mlflow.log_metrics({f"h{h}/n_symbols": len(champ), f"h{h}/n_skipped": len(skipped),
                                    f"h{h}/median_forecast_vol": float(champ["forecast_vol"].median())})
                side_by_side[f"h{h}"] = champ.set_index("symbol")["forecast_vol"]
            frames.append(pd.concat(parts, ignore_index=True).assign(horizon=h))
        frame = pd.concat(frames, ignore_index=True).rename(columns={"date": "as_of"}).assign(
            as_of=lambda d: d["as_of"].dt.date, lag=settings.LAG, run_id=run.info.run_id,
            created_at=pd.Timestamp.now(tz="UTC"))
        table = pa.Table.from_pandas(frame[settings.FORECASTS_SCHEMA.names], schema=settings.FORECASTS_SCHEMA,
                                     preserve_index=False)
        dest = f"{out.rstrip('/')}/dt={session}/forecasts.parquet"
        data.write_parquet(table, dest)
        mlflow.set_tag("output", dest)
        if side_by_side:
            vols = pd.DataFrame(side_by_side).sort_values(next(iter(side_by_side)), ascending=False)
            mlflow.log_text(vols.to_csv(float_format="%.4f"), "forecast_vols_by_horizon.csv")
        log.info("%d rows for %s (horizons %s, lag %d) -> %s", len(frame), session, horizons, settings.LAG, dest)
    return frame


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["bigquery", "local"], default="bigquery")
    ap.add_argument("--out", default=settings.FORECASTS_URI)
    ap.add_argument("--horizons", default=",".join(map(str, settings.HORIZONS)))
    ap.add_argument("--data-as-of", default=None,
                    help="read the data as it was at this UTC time (a past run's data.read_at tag)")
    ap.add_argument("--data-end", default=None, help="the last bar date to read (a past run's data.end tag)")
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    start = dt.date.today() - dt.timedelta(days=settings.FORECAST_LOOKBACK_DAYS)
    daily = data.daily_bars(start=start, source=args.source, as_of=args.data_as_of, end=args.data_end)
    tracking.record_data(daily)
    run(daily, out=args.out, horizons=tuple(int(h) for h in args.horizons.split(",")))


if __name__ == "__main__":
    main()
