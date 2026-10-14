"""Weekly training: compare models out of sample, register the best HAR, maybe promote it.

    python -m vol_pipeline.train                    # every horizon, BigQuery data
    python -m vol_pipeline.train --horizons 3,5     # train on some horizons only
    python -m vol_pipeline.train --source local     # the local lake instead of BigQuery
    python -m vol_pipeline.train --no-register      # log the comparison only

One model for every holding horizon H (settings.HORIZONS): the rows of all
horizons are stacked (core.volmodels.har_panel) and the registered model
"vol-har" takes the horizon at prediction time. Targets follow the engine's
convention (docs/portfolio-engine.md): total variance over sessions
t+2 .. t+1+H, because trades happen at the close of the session after the
decision.

MLflow experiment "vol-forecast" gets one parent run per training and one child
run per HAR candidate:

    har_shrunk   HAR per stock, shrunk toward its sector
    har_sector   HAR, one regression per sector

They are judged against EWMA (RiskMetrics, lambda 0.94), a moving average with no
fitting, so it gets no run of its own: its scores are metrics of the parent run
(qlike_ewma...). All are scored on the same purged walk-forward rows, kept as the
run's artifact backtest/predictions.parquet (the dashboard shows the champion's,
via app/backend/serving.py). The parent run logs its input tables as MLflow
datasets (bars_1d, universe, earnings, with their data versions); the registered
model's page (Models tab) carries its parameters, its scores linked to the
training data, and its files.
The evaluation (vol_pipeline/assess.py, logged per model and as the run's
evaluation.html) covers QLIKE overall, per sector, per year, per market regime,
for young listings and earnings windows; Diebold-Mariano tests against EWMA;
calibration; and how well the forecasts would size positions.

Promotion (vol_pipeline.assess.decide): the best HAR over the average of the horizons
replaces the champion's configuration only if it is significantly better (otherwise
the champion's configuration is refit); the refit is registered as a new version of
"vol-har" and becomes @champion only if it beats EWMA significantly over all horizons
(DM p < 0.05), is not significantly worse than EWMA at any horizon, and passes the
sanity checks at every horizon.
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
from typing import Any

import numpy as np
import pandas as pd

from core import voleval as ev
from core import volmodels as vm
from vol_pipeline import assess, data, settings, tracking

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
    Candidate("har_shrunk", "shrunk", "HAR per stock, shrunk toward its sector"),
    Candidate("har_sector", "sector", "HAR, one regression per sector"),
)
BASELINE = CANDIDATES[0].name


@dataclass(frozen=True)
class Result:
    run_id: str
    scores: pd.DataFrame          # one row per candidate: qlike, bias, n, qlike_<sector>
    winner: str                   # lowest QLIKE among the HAR candidates
    chosen: str                   # the configuration registered (see assess.decide)
    model_version: str | None     # None when not registered
    promoted: bool
    reasons: list[str]
    assessment: assess.Assessment


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def walk_forward_all(ds: pd.DataFrame, sectors: dict[str, str],
                     eval_start: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Walk-forward forecasts of every candidate, kept only on rows where all
    of them have one: symbol, date, horizon, target and a column per candidate."""
    wide, seconds = None, {}
    for c in CANDIDATES:
        t0 = time.perf_counter()
        fit = None if c.pooling is None else (
            lambda train, p=c.pooling: vm.fit_har(train, sectors, pooling=p))
        preds = vm.walk_forward(ds, fit, eval_start, step=STEP).rename(columns={"forecast": c.name})
        seconds[c.name] = time.perf_counter() - t0
        log.info("walk-forward %-10s %5.1fs", c.name, seconds[c.name])
        wide = preds if wide is None else wide.merge(
            preds[["symbol", "date", "horizon", c.name]], on=["symbol", "date", "horizon"], how="inner")
    assert wide is not None
    return wide.dropna().reset_index(drop=True), seconds


def score_all(wide: pd.DataFrame, sectors: dict[str, str]) -> pd.DataFrame:
    """Per candidate: QLIKE, bias and QLIKE per sector, each averaged over horizons
    (n is the total), plus qlike_h<H> per horizon."""
    rows = {}
    for c in CANDIDATES:
        per_h = {int(h): vm.score(g[["symbol", "date", "target", c.name]].rename(columns={c.name: "forecast"}), sectors)
                 for h, g in wide.groupby("horizon")}
        table = pd.DataFrame(per_h).T
        row = table.mean()
        row["n"] = table["n"].sum()
        row = pd.concat([row, pd.Series({f"qlike_h{h}": table.loc[h, "qlike"] for h in table.index})])
        rows[c.name] = row
    return pd.DataFrame(rows).T


def qlike_by_year(wide: pd.DataFrame, model: str) -> pd.Series:
    return wide.groupby(wide["date"].dt.year).apply(lambda g: vm.qlike(g["target"], g[model]))


def _sector_table(scores: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in scores.columns if c.startswith("qlike_") and not re.fullmatch(r"qlike_h\d+", c)]
    return scores[cols].T.rename(index=lambda c: c.removeprefix("qlike_"))


def _incumbent(name: str) -> str | None:
    """The candidate name of the current champion's configuration, if any."""
    import mlflow

    try:
        mv = mlflow.MlflowClient().get_model_version_by_alias(name, settings.CHAMPION)
    except mlflow.exceptions.MlflowException:  # no registered model or no champion yet
        return None
    return f"har_{mv.tags['pooling']}" if "pooling" in mv.tags else None


def _model_metrics(row: pd.Series) -> dict[str, float]:
    """A model's assessment row as grouped MLflow metric names."""
    groups = {"calibration_": "calibration/", "sizing_": "sizing/", "qlike_": "qlike_slice/"}
    out = {}
    for k, v in row.items():
        if not isinstance(v, int | float | np.floating) or pd.isna(v) or k in ("qlike", "n"):
            continue
        if k == "dm_p_vs_ewma":
            out["dm/p_vs_ewma"] = float(v)
        elif k == "earnings_loss_share":
            out["qlike_slice/earnings_loss_share"] = float(v)
        else:
            prefix = next((g for g in groups if k.startswith(g)), None)
            if prefix:
                out[groups[prefix] + k.removeprefix(prefix)] = float(v)
    return out


def run(daily: pd.DataFrame, universe: pd.DataFrame, *, horizons: tuple[int, ...] = settings.HORIZONS,
        lag: int = settings.LAG, eval_start: str = settings.EVAL_START, register: bool = True,
        sources: dict[str, tuple[str, str]] | None = None,
        events: pd.DataFrame | None = None) -> Result:
    """Train, evaluate and maybe promote the one model for every holding horizon.

    `sources` maps a table (bars_1d, universe, earnings) to (data version, uri): what to log
    as the run's MLflow datasets."""
    import mlflow

    from vol_pipeline import plots

    horizons = tuple(sorted(set(horizons)))
    sectors = dict(zip(universe["symbol"], universe["sector"], strict=True))
    ds = vm.har_panel(vm.daily_variance(daily), horizons, lag=lag)
    name = settings.MODEL_NAME
    data_end = ds["date"].max().date()
    names = [c.name for c in CANDIDATES]
    shown = settings.DEFAULT_HORIZON if settings.DEFAULT_HORIZON in horizons else horizons[0]

    mlflow.set_experiment(settings.TRAIN_EXPERIMENT)
    with mlflow.start_run(run_name=f"train-{data_end}",
                          description="Walk-forward comparison of EWMA and HAR poolings over every horizon, "
                                      "then a refit of the chosen HAR on all data.") as parent:
        mlflow.set_tags(tracking.context_tags())
        _log_code()
        mlflow.log_params({
            "horizons": list(horizons), "lag": lag, "model_name": name, "eval_start": eval_start,
            "refit_every": STEP,
            "data_start": ds["date"].min().date(), "data_end": data_end,
            "n_symbols": ds["symbol"].nunique(), "n_rows": len(ds),
            "min_obs": vm.MIN_OBS, "shrink_k": vm.SHRINK_K, "dm_alpha": ev.DM_ALPHA,
            "earnings_events": 0 if events is None else len(events),
        })
        training = _log_datasets(sources or {}, {"bars_1d": daily, "universe": universe, "earnings": events})

        wide, seconds = walk_forward_all(ds, sectors, eval_start)
        scores = score_all(wide, sectors)
        _log_backtest(wide, parent.info.run_id, lag)
        a = assess.assess(wide, ds, names, lag=lag, events=events)
        for c in CANDIDATES:
            if c.pooling is None:  # the EWMA baseline: scores on the parent run (below)
                continue
            s = scores.loc[c.name]
            with mlflow.start_run(run_name=c.name, nested=True, description=c.description):
                mlflow.set_tags(tracking.context_tags())
                mlflow.log_params({"model": "har", "pooling": c.pooling})
                mlflow.log_metrics({"qlike": s["qlike"], "bias": s["bias"], "n_test": s["n"],
                                    "walk_forward_seconds": seconds[c.name]})
                mlflow.log_metrics({f"qlike_by_horizon/h{h}": s[f"qlike_h{h}"] for h in horizons})
                mlflow.log_metrics({f"qlike_by_sector/{slug(k.removeprefix('qlike_'))}": v
                                    for k, v in s.items()
                                    if k.startswith("qlike_") and not re.fullmatch(r"qlike_h\d+", k)})
                mlflow.log_metrics(_model_metrics(a.table.loc[c.name]))
                for year, q in qlike_by_year(wide, c.name).items():
                    mlflow.log_metric("qlike_by_year", q, step=int(year))

        winner = str(a.table.drop(index=BASELINE)["qlike"].astype(float).idxmin())
        incumbent = _incumbent(name) if register else None
        chosen = assess.decide(a, winner=winner, incumbent=incumbent, sanity=[]).chosen
        pooling = next(c.pooling for c in CANDIDATES if c.name == chosen)
        final = vm.fit_har(ds, sectors, pooling=pooling)
        sanity = []
        recent = _recent(daily)
        for h in horizons:
            latest = vm.forecast_latest(final, recent, h)
            latest = latest[latest["date"] == latest["date"].max()].set_index("symbol")["forecast_var"]
            sanity += [f"H = {h}: {p}" for p in ev.sanity_failures(final.at(h), latest, h)]
        decision = assess.decide(a, winner=winner, incumbent=incumbent, sanity=sanity)
        best, base = float(a.table.loc[chosen, "qlike"]), float(a.table.loc[BASELINE, "qlike"])
        log.info("winner %s, chosen %s: QLIKE %.4f vs EWMA %.4f (%+.1f%%); %s",
                 winner, chosen, best, base, 100 * (best / base - 1), "; ".join(decision.reasons))

        mlflow.set_tags({"winner": winner, "chosen": chosen, "incumbent": incumbent or "none",
                         "decision": "promote" if decision.promote else "hold",
                         "decision_reasons": " | ".join(decision.reasons)[:4900]})
        q = a.by_horizon["qlike"]
        headline = {"qlike": best, "qlike_ewma": base, "improvement_vs_ewma": 1 - best / base,
                    "dm_p_vs_ewma": float(a.table.loc[chosen, "dm_p_vs_ewma"]),
                    **{f"qlike_by_horizon/h{h}": float(q.loc[(h, chosen)]) for h in horizons},
                    **{f"qlike_ewma_by_horizon/h{h}": float(q.loc[(h, BASELINE)]) for h in horizons}}
        mlflow.log_text(scores.to_csv(float_format="%.6g"), "scores.csv")
        mlflow.log_text(a.table.to_csv(float_format="%.6g"), "evaluation.csv")
        mlflow.log_text(assess.report_html(a, decision, {
            "data": f"{ds['date'].min().date()} .. {data_end}, {ds['symbol'].nunique()} symbols",
            "test period": f"{wide['date'].min().date()} .. {wide['date'].max().date()}, {len(wide):,} forecasts per model",
            "data_end": data_end, "horizons": ", ".join(map(str, horizons)),
            "target window": f"sessions t+{1 + lag} .. t+{lag}+H after the forecast date",
            "winner (lowest QLIKE)": winner, "incumbent": incumbent or "none",
        }), "evaluation.html")
        sector_tab = _sector_table(scores)
        mlflow.log_figure(plots.qlike_by_sector(sector_tab), "plots/qlike_by_sector.png")
        symbols = [s for s in PLOT_SYMBOLS if s in set(wide["symbol"])] or list(wide["symbol"].unique()[:3])
        at = wide[wide["horizon"] == shown]
        mlflow.log_figure(plots.forecast_vs_realized(at, symbols, [chosen, BASELINE], shown),
                          f"plots/forecast_vs_realized_h{shown}.png")
        mlflow.log_figure(plots.calibration(at, [chosen, BASELINE], shown), f"plots/calibration_h{shown}.png")
        mlflow.log_text(final.coefs.to_csv(index=False, float_format="%.6g"), "coefficients.csv")

        version = None
        promoted = False
        if register:
            version = _log_and_register(final, pooling, recent, name=name, horizons=horizons, lag=lag,
                                        chosen=chosen, a=a, decision=decision, eval_start=eval_start,
                                        data_end=str(data_end), metrics=headline, training=training)
            if decision.promote:
                mlflow.MlflowClient().set_registered_model_alias(name, settings.CHAMPION, version)
                promoted = True
                log.info("%s version %s is now @%s", name, version, settings.CHAMPION)
            else:
                log.warning("version %s not promoted; @%s unchanged", version, settings.CHAMPION)
            mlflow.set_tags({"model_version": version, "promoted": str(promoted).lower()})
        else:
            mlflow.log_metrics(headline)
        return Result(parent.info.run_id, scores, winner, chosen, version, promoted, decision.reasons, a)


def _recent(daily: pd.DataFrame, sessions: int = 60) -> pd.DataFrame:
    """The last `sessions` sessions of bars: enough for the latest features (a month plus the
    previous close), and what the served model gets as input."""
    days = np.sort(daily["date"].unique())[-sessions:]
    return daily[daily["date"].isin(days)].reset_index(drop=True)


def _log_datasets(sources: dict[str, tuple[str, str]], frames: dict[str, pd.DataFrame | None]) -> Any:
    """Log each table read as an MLflow dataset of the active run, named <table>@<data version>
    (core.bq versions); returns the bars' dataset, which the model's metrics link to."""
    import mlflow

    training = None
    for table, (version, uri) in sources.items():
        frame = frames.get(table)
        if frame is None:
            continue
        dataset = mlflow.data.from_pandas(frame, source=uri, name=f"{table}@{version}")
        mlflow.log_input(dataset, context="evaluation" if table == "earnings" else "training")
        if table == "bars_1d":
            training = dataset
    return training


def _log_backtest(wide: pd.DataFrame, run_id: str, lag: int) -> None:
    """Every candidate's walk-forward forecasts, long format, as this run's artifact backtest/."""
    import mlflow
    import pyarrow as pa
    import pyarrow.parquet as pq

    long = wide.melt(id_vars=["symbol", "date", "horizon", "target"], value_vars=[c.name for c in CANDIDATES],
                     var_name="model", value_name="forecast_var")
    long = long.rename(columns={"target": "target_var"}).assign(
        date=lambda d: d["date"].dt.date, run_id=run_id, horizon=lambda d: d["horizon"].astype("int64"), lag=lag)
    table = pa.Table.from_pandas(long[settings.BACKTEST_SCHEMA.names], schema=settings.BACKTEST_SCHEMA,
                                 preserve_index=False)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "predictions.parquet"
        pq.write_table(table, local, compression="snappy")
        mlflow.log_artifact(str(local), "backtest")


def _log_code() -> None:
    """Snapshot this run's code under Artifacts -> code/ (the git tag alone misses
    uncommitted changes in laptop runs)."""
    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        for name, files in {"vol_pipeline": sorted(Path(__file__).parent.glob("*.py")),
                            "core": [Path(vm.__file__).with_name(f)
                                     for f in ("bq.py", "conventions.py", "voleval.py", "volmodels.py")]}.items():
            (Path(tmp) / name).mkdir()
            for f in files:
                shutil.copy(f, Path(tmp) / name / f.name)
        mlflow.log_artifacts(tmp, "code")


def _log_and_register(fit: vm.HarFit, pooling: str, daily: pd.DataFrame, *, name: str,
                      horizons: tuple[int, ...], lag: int, chosen: str,
                      a: assess.Assessment, decision: assess.Decision, eval_start: str, data_end: str,
                      metrics: dict[str, float], training: Any = None) -> str:
    """Log the model (files, parameters, and the headline metrics linked to the training data,
    all on its page in the Models tab), register it as a new version of `name` and describe it."""
    import mlflow
    import pyarrow as pa
    from mlflow.models import infer_signature

    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        coefs = Path(tmp) / "coefs.parquet"
        fit.coefs.to_parquet(coefs, index=False)
        # code_paths: the model math under its own package name (see vol_model.py)
        volcore = Path(tmp) / "volcore"
        volcore.mkdir()
        (volcore / "__init__.py").write_text('"""core/volmodels.py as of this model version."""\n')
        shutil.copy(vm.__file__, volcore / "volmodels.py")

        symbol = "SPY" if "SPY" in set(daily["symbol"]) else daily["symbol"].value_counts().idxmax()
        example = daily[daily["symbol"] == symbol].tail(40).reset_index(drop=True)
        default = settings.DEFAULT_HORIZON if settings.DEFAULT_HORIZON in horizons else horizons[0]
        signature = infer_signature(example, vm.forecast_latest(fit, example, default).assign(horizon=default),
                                    params={"horizon": default})
        if signature.inputs.input_names() != list(example.columns):  # MLflow falls back to "any" on errors
            raise RuntimeError(f"could not infer the model signature: {signature}")
        info = mlflow.pyfunc.log_model(
            name=name,
            python_model=str(here / "vol_model.py"),
            artifacts={"coefs": str(coefs)},
            code_paths=[str(volcore)],
            model_config={"horizons": list(horizons), "default_horizon": default, "lag": lag, "pooling": pooling},
            signature=signature,
            input_example=example,
            pip_requirements=[f"mlflow-skinny=={mlflow.__version__}", f"numpy=={np.__version__}",
                              f"pandas=={pd.__version__}", f"pyarrow=={pa.__version__}"],
            # on top of the run's params, which the logged model inherits
            params={"candidate": chosen, "pooling": pooling, "default_horizon": str(default)},
            registered_model_name=name,
        )
    # also the run's metrics; linked to the model and to the data it was trained on
    mlflow.log_metrics(metrics, model_id=info.model_id, dataset=training)
    version = str(info.registered_model_version)
    client = mlflow.MlflowClient()
    client.update_registered_model(
        name,
        description=f"Total variance over an H-session holding window per symbol, from daily bars "
                    f"(HAR on Garman-Klass + overnight variance), one model for every H in {horizons[0]}..{horizons[-1]} "
                    f"(trained on {', '.join(map(str, horizons))}, interpolated between). The window is sessions "
                    f"t+{1 + lag} .. t+{lag}+H after the last bar (docs/portfolio-engine.md). Input: daily bars, "
                    "params {horizon: H}; output: forecast_var and annualized forecast_vol. "
                    "The dashboard serves @champion (app/backend/serving.py).")
    best, base = float(a.table.loc[chosen, "qlike"]), float(a.table.loc[BASELINE, "qlike"])
    p = float(a.table.loc[chosen, "dm_p_vs_ewma"])
    client.update_model_version(
        name, version,
        description=f"{chosen}: QLIKE {best:.4f} vs EWMA {base:.4f} out of sample from {eval_start} "
                    f"(DM p {assess.fmt_p(p)}); fit on data to {data_end}. "
                    f"{'Promoted' if decision.promote else 'Not promoted'}: {'; '.join(decision.reasons)}"[:4900])
    for key, value in {"pooling": pooling, "qlike": f"{best:.4f}", "qlike_ewma": f"{base:.4f}",
                       "dm_p_vs_ewma": assess.fmt_p(p), "decision": "promote" if decision.promote else "hold",
                       "horizons": ",".join(map(str, horizons)), "lag": str(lag),
                       "eval_start": eval_start, "data_end": data_end}.items():
        client.set_model_version_tag(name, version, key, value)
    return version


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["bigquery", "local"], default="bigquery")
    ap.add_argument("--horizons", default=",".join(map(str, settings.HORIZONS)),
                    help="comma-separated holding horizons in sessions to train the one model on")
    ap.add_argument("--eval-start", default=settings.EVAL_START)
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--data-as-of", default=None,
                    help="read the data as it was at this UTC time (a past run's data.read_at tag)")
    ap.add_argument("--data-end", default=None, help="the last bar date to read (a past run's data.end tag)")
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    daily = data.daily_bars(source=args.source, as_of=args.data_as_of, end=args.data_end)
    universe = data.universe(source=args.source, as_of=args.data_as_of)
    log.info("loaded %d daily bars for %d symbols (%s)", len(daily), daily["symbol"].nunique(), args.source)
    try:
        events = data.earnings_events(source=args.source, as_of=args.data_as_of)
    except Exception as exc:  # the evaluation still runs, just without earnings slices
        log.warning("no earnings calendar (%s); skipping earnings slices", exc)
        events = None
    tracking.record_data(daily, universe, *([events] if events is not None else []))
    sources = ({t: (v.version, v.uri) for t, v in tracking.data_versions().items()}
               if args.source == "bigquery" else {})
    result = run(daily, universe, horizons=tuple(int(h) for h in args.horizons.split(",")),
                 eval_start=args.eval_start, register=not args.no_register, sources=sources, events=events)
    log.info("run %s: winner %s, chosen %s, version %s, promoted %s",
             result.run_id, result.winner, result.chosen, result.model_version, result.promoted)


if __name__ == "__main__":
    main()
