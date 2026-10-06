"""Weekly training: compare models out of sample, register the best HAR, maybe promote it.

    python -m vol_pipeline.train                    # BigQuery data (laptop or Cloud Run)
    python -m vol_pipeline.train --source local     # the local lake instead of BigQuery
    python -m vol_pipeline.train --no-register      # log the comparison only

MLflow experiment "vol-forecast" gets one parent run per training job and one
child run per candidate:

    ewma         RiskMetrics EWMA, lambda 0.94: the baseline to beat
    har_stock    HAR, one regression per stock
    har_shrunk   HAR per stock, shrunk toward its sector
    har_sector   HAR, one regression per sector

All candidates are scored on the same purged walk-forward rows (QLIKE overall,
per sector, per year), and their forecasts are published for the dashboard
(BigQuery pm_ml.backtest; also the run's artifact backtest/). The best HAR is
refit on all rows and registered as a new version of model "vol-har". The alias "champion" moves to it only if it
beats EWMA. The candidates cover every pooling the current champion could
have, on the same rows, so a new version is never worse than a refit of the
champion it replaces.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core import volmodels as vm
from vol_pipeline import data, settings, tracking

log = logging.getLogger("vol_pipeline.train")

STEP = 21  # sessions between refits in the walk-forward (about a month)
PLOT_SYMBOLS = ("SPY", "NVDA", "AAPL", "TSLA")


@dataclass(frozen=True)
class Candidate:
    name: str
    pooling: str | None  # None: the EWMA baseline
    description: str


CANDIDATES = (
    Candidate("ewma", None, "RiskMetrics EWMA, lambda 0.94: the baseline to beat"),
    Candidate("har_stock", "stock", "HAR, one regression per stock"),
    Candidate("har_shrunk", "shrunk", "HAR per stock, shrunk toward its sector"),
    Candidate("har_sector", "sector", "HAR, one regression per sector"),
)
BASELINE = CANDIDATES[0].name


@dataclass(frozen=True)
class Result:
    run_id: str
    scores: pd.DataFrame          # one row per candidate: qlike, bias, n, qlike_<sector>
    winner: str
    model_version: str | None     # None when not registered
    promoted: bool


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def evaluate(ds: pd.DataFrame, sectors: dict[str, str], eval_start: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Walk-forward forecasts of every candidate, kept only on rows where all
    of them have one: symbol, date, target and a column per candidate."""
    wide, seconds = None, {}
    for c in CANDIDATES:
        t0 = time.perf_counter()
        fit = None if c.pooling is None else (
            lambda train, p=c.pooling: vm.fit_har(train, sectors, pooling=p))
        preds = vm.walk_forward(ds, fit, eval_start, step=STEP).rename(columns={"forecast": c.name})
        seconds[c.name] = time.perf_counter() - t0
        log.info("walk-forward %-10s %5.1fs", c.name, seconds[c.name])
        wide = preds if wide is None else wide.merge(
            preds[["symbol", "date", c.name]], on=["symbol", "date"], how="inner")
    assert wide is not None
    return wide.dropna().reset_index(drop=True), seconds


def score_all(wide: pd.DataFrame, sectors: dict[str, str]) -> pd.DataFrame:
    rows = {c.name: vm.score(wide[["symbol", "date", "target", c.name]].rename(columns={c.name: "forecast"}),
                             sectors) for c in CANDIDATES}
    return pd.DataFrame(rows).T


def qlike_by_year(wide: pd.DataFrame, model: str) -> pd.Series:
    return wide.groupby(wide["date"].dt.year).apply(lambda g: vm.qlike(g["target"], g[model]))


def _sector_table(scores: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in scores.columns if c.startswith("qlike_")]
    return scores[cols].T.rename(index=lambda c: c.removeprefix("qlike_"))


def run(daily: pd.DataFrame, universe: pd.DataFrame, *, eval_start: str = settings.EVAL_START,
        register: bool = True, dataset_source: str | None = None,
        backtest_out: str | None = settings.BACKTEST_URI) -> Result:
    import mlflow

    from vol_pipeline import plots

    sectors = dict(zip(universe["symbol"], universe["sector"], strict=True))
    ds = vm.har_features(vm.daily_variance(daily), settings.HORIZON)
    data_end = ds["date"].max().date()

    mlflow.set_experiment(settings.TRAIN_EXPERIMENT)
    with mlflow.start_run(run_name=f"train-{data_end}",
                          description="Walk-forward comparison of EWMA and HAR poolings, "
                                      "then a refit of the best HAR on all data.") as parent:
        mlflow.set_tags(tracking.context_tags())
        _log_code()
        mlflow.log_params({
            "horizon": settings.HORIZON, "eval_start": eval_start, "refit_every": STEP,
            "data_start": ds["date"].min().date(), "data_end": data_end,
            "n_symbols": ds["symbol"].nunique(), "n_rows": len(ds),
            "min_obs": vm.MIN_OBS, "shrink_k": vm.SHRINK_K,
        })
        if dataset_source:
            mlflow.log_input(mlflow.data.from_pandas(daily, source=dataset_source, name="bars_1d"),
                             context="training")

        wide, seconds = evaluate(ds, sectors, eval_start)
        scores = score_all(wide, sectors)
        if backtest_out:
            _publish_backtest(wide, parent.info.run_id, backtest_out)
        for c in CANDIDATES:
            s = scores.loc[c.name]
            with mlflow.start_run(run_name=c.name, nested=True, description=c.description):
                mlflow.set_tags(tracking.context_tags())
                mlflow.log_params({"model": "har", "pooling": c.pooling} if c.pooling else
                                  {"model": "ewma", "ewma_lambda": 0.94})
                mlflow.log_metrics({"qlike": s["qlike"], "bias": s["bias"], "n_test": s["n"],
                                    "walk_forward_seconds": seconds[c.name]})
                mlflow.log_metrics({f"qlike_by_sector/{slug(k.removeprefix('qlike_'))}": v
                                    for k, v in s.items() if k.startswith("qlike_")})
                for year, q in qlike_by_year(wide, c.name).items():
                    mlflow.log_metric("qlike_by_year", q, step=int(year))

        har = scores.drop(index=BASELINE)
        winner = str(har["qlike"].idxmin())
        best, base = float(har.loc[winner, "qlike"]), float(scores.loc[BASELINE, "qlike"])
        beats_baseline = best < base
        log.info("winner %s: QLIKE %.4f vs EWMA %.4f (%+.1f%%)", winner, best, base, 100 * (best / base - 1))
        mlflow.set_tags({"winner": winner, "beats_ewma": str(beats_baseline).lower()})
        mlflow.log_metrics({"qlike_best": best, "qlike_ewma": base, "improvement_vs_ewma": 1 - best / base})
        mlflow.log_text(scores.to_csv(float_format="%.6g"), "scores.csv")
        sector_tab = _sector_table(scores)
        mlflow.log_figure(plots.qlike_by_sector(sector_tab), "plots/qlike_by_sector.png")
        symbols = [s for s in PLOT_SYMBOLS if s in set(wide["symbol"])] or list(wide["symbol"].unique()[:3])
        mlflow.log_figure(plots.forecast_vs_realized(wide, symbols, [winner, BASELINE], settings.HORIZON),
                          "plots/forecast_vs_realized.png")

        pooling = next(c.pooling for c in CANDIDATES if c.name == winner)
        final = vm.fit_har(ds, sectors, pooling=pooling)
        mlflow.log_text(final.coefs.to_csv(index=False, float_format="%.6g"), "coefficients.csv")
        version = None
        promoted = False
        if register:
            version = _log_and_register(final, pooling, daily, winner=winner, best=best, base=base,
                                        eval_start=eval_start, data_end=str(data_end))
            if beats_baseline:
                mlflow.MlflowClient().set_registered_model_alias(settings.MODEL_NAME, settings.CHAMPION, version)
                promoted = True
                log.info("%s version %s is now @%s", settings.MODEL_NAME, version, settings.CHAMPION)
            else:
                log.warning("version %s does not beat EWMA; @%s unchanged", version, settings.CHAMPION)
            mlflow.set_tags({"model_version": version, "promoted": str(promoted).lower()})
        return Result(parent.info.run_id, scores, winner, version, promoted)


def _publish_backtest(wide: pd.DataFrame, run_id: str, uri: str) -> None:
    """Every candidate's walk-forward forecasts, long format: to `uri` (BigQuery
    pm_ml.backtest reads the GCS file) and as this run's artifact backtest/."""
    import mlflow
    import pyarrow as pa

    from vol_pipeline import data

    long = wide.melt(id_vars=["symbol", "date", "target"], value_vars=[c.name for c in CANDIDATES],
                     var_name="model", value_name="forecast_var")
    long = long.rename(columns={"target": "target_var"}).assign(
        date=lambda d: d["date"].dt.date, run_id=run_id)
    table = pa.Table.from_pandas(long[settings.BACKTEST_SCHEMA.names], schema=settings.BACKTEST_SCHEMA,
                                 preserve_index=False)
    data.write_parquet(table, uri)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "predictions.parquet"
        data.write_parquet(table, str(local))
        mlflow.log_artifact(str(local), "backtest")
    mlflow.set_tag("backtest_uri", uri)
    log.info("published %d backtest rows -> %s", table.num_rows, uri)


def _log_code() -> None:
    """Snapshot this run's code under Artifacts -> code/ (the git tag alone misses
    uncommitted changes in laptop runs)."""
    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        for name, files in {"vol_pipeline": sorted(Path(__file__).parent.glob("*.py")),
                            "core": [Path(vm.__file__), Path(vm.__file__).with_name("bq.py")]}.items():
            (Path(tmp) / name).mkdir()
            for f in files:
                shutil.copy(f, Path(tmp) / name / f.name)
        mlflow.log_artifacts(tmp, "code")


def _log_and_register(fit: vm.HarFit, pooling: str, daily: pd.DataFrame, *, winner: str, best: float,
                      base: float, eval_start: str, data_end: str) -> str:
    import mlflow
    import pyarrow as pa
    from mlflow.models import infer_signature

    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        coefs = Path(tmp) / "coefs.parquet"
        fit.coefs.to_parquet(coefs, index=False)
        # code_paths: a minimal `core` package holding only the model math
        # code_paths: the model math under its own package name (see vol_model.py)
        volcore = Path(tmp) / "volcore"
        volcore.mkdir()
        (volcore / "__init__.py").write_text('"""core/volmodels.py as of this model version."""\n')
        shutil.copy(vm.__file__, volcore / "volmodels.py")

        symbol = "SPY" if "SPY" in set(daily["symbol"]) else daily["symbol"].value_counts().idxmax()
        example = daily[daily["symbol"] == symbol].tail(40).reset_index(drop=True)
        signature = infer_signature(example, vm.forecast_latest(fit, example, settings.HORIZON))
        if signature.inputs.input_names() != list(example.columns):  # MLflow falls back to "any" on errors
            raise RuntimeError(f"could not infer the model signature: {signature}")
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(here / "vol_model.py"),
            artifacts={"coefs": str(coefs)},
            code_paths=[str(volcore)],
            model_config={"horizon": settings.HORIZON, "pooling": pooling},
            signature=signature,
            input_example=example,
            pip_requirements=[f"mlflow-skinny=={mlflow.__version__}", f"numpy=={np.__version__}",
                              f"pandas=={pd.__version__}", f"pyarrow=={pa.__version__}"],
            registered_model_name=settings.MODEL_NAME,
        )
    version = str(info.registered_model_version)
    client = mlflow.MlflowClient()
    client.update_registered_model(
        settings.MODEL_NAME,
        description=f"{settings.HORIZON}-day total variance forecast per symbol from daily bars "
                    "(HAR on Garman-Klass + overnight variance). Input: daily bars; output: "
                    "forecast_var and annualized forecast_vol. @champion feeds the daily forecast job.")
    client.update_model_version(
        settings.MODEL_NAME, version,
        description=f"{winner}: QLIKE {best:.4f} vs EWMA {base:.4f} out of sample "
                    f"from {eval_start}; fit on data to {data_end}.")
    for key, value in {"pooling": pooling, "qlike": f"{best:.4f}", "qlike_ewma": f"{base:.4f}",
                       "eval_start": eval_start, "data_end": data_end}.items():
        client.set_model_version_tag(settings.MODEL_NAME, version, key, value)
    return version


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["bigquery", "local"], default="bigquery")
    ap.add_argument("--eval-start", default=settings.EVAL_START)
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--backtest-out", default=settings.BACKTEST_URI,
                    help="where to publish the walk-forward predictions ('' to skip)")
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    daily = data.daily_bars(source=args.source)
    universe = data.universe(source=args.source)
    log.info("loaded %d daily bars for %d symbols (%s)", len(daily), daily["symbol"].nunique(), args.source)
    source = f"gs://{settings.PROJECT}-mirror/bars_1d/" if args.source == "bigquery" else None
    result = run(daily, universe, eval_start=args.eval_start, register=not args.no_register,
                 dataset_source=source, backtest_out=args.backtest_out or None)
    log.info("run %s: winner %s, version %s, promoted %s",
             result.run_id, result.winner, result.model_version, result.promoted)


if __name__ == "__main__":
    main()
