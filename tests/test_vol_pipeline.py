"""The vol pipeline end to end against a throwaway MLflow (SQLite), no cloud.

Synthetic daily bars -> train (walk-forward, child runs, registry, alias)
-> forecast (load @champion, write the Parquet the BigQuery table reads).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from vol_pipeline import evaluate, forecast, settings, train  # noqa: E402

SECTORS = {"AAA": "Semis", "BBB": "Semis", "CCC": "Software", "DDD": "Software"}


def _bars(symbol: str, n: int, seed: int) -> pd.DataFrame:
    """OHLC bars whose daily variance follows a persistent, mean-reverting log process."""
    rng = np.random.default_rng(seed)
    lv = np.empty(n)
    lv[0] = np.log(4e-4)
    for t in range(1, n):
        lv[t] = np.log(4e-4) + 0.97 * (lv[t - 1] - np.log(4e-4)) + rng.normal(0, 0.3)
    sd = np.sqrt(np.exp(lv))
    close = 100 * np.exp(np.cumsum(rng.normal(0, sd)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.3 * sd))
    wick = np.abs(rng.normal(0, 0.5 * sd, (2, n)))
    return pd.DataFrame({
        "symbol": symbol, "date": pd.bdate_range("2019-01-02", periods=n), "open": open_,
        "high": np.maximum(open_, close) * np.exp(wick[0]), "low": np.minimum(open_, close) * np.exp(-wick[1]),
        "close": close, "volume": 1_000_000})


@pytest.fixture
def lake() -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = pd.concat([_bars(s, 900, i) for i, s in enumerate(SECTORS)], ignore_index=True)
    universe = pd.DataFrame({"symbol": list(SECTORS), "sector": list(SECTORS.values())})
    return daily, universe


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> mlflow.MlflowClient:
    monkeypatch.chdir(tmp_path)  # new experiments keep artifacts under ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    for var in ("CLOUD_RUN_JOB", "CLOUD_RUN_EXECUTION", "GIT_COMMIT"):
        monkeypatch.delenv(var, raising=False)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield mlflow.MlflowClient()
    mlflow.set_tracking_uri(None)


def test_train_then_forecast(lake: tuple[pd.DataFrame, pd.DataFrame], tracking: mlflow.MlflowClient,
                             tmp_path: Path) -> None:
    daily, universe = lake
    backtest_dir = tmp_path / "backtest"
    events = pd.DataFrame({"symbol": ["AAA", "CCC"], "report_date": pd.to_datetime(["2021-04-28", "2022-01-26"]),
                           "timing": ["pm", "am"]})
    result = train.run(daily, universe, horizon=3, eval_start="2020-06-01", backtest_dir=str(backtest_dir),
                       events=events)
    short = train.run(daily, universe, horizon=1, eval_start="2020-06-01", backtest_dir=None)
    assert short.promoted and short.model_version == "1"      # its own registered model and version line

    # one parent run, one child per candidate, all scored on the same rows
    assert result.model_version == "1" and result.promoted
    assert result.winner in {"har_stock", "har_shrunk", "har_sector"}
    assert result.scores["n"].nunique() == 1
    children = mlflow.search_runs(experiment_names=[settings.TRAIN_EXPERIMENT],
                                  filter_string=f"tags.mlflow.parentRunId = '{result.run_id}'")
    assert set(children["tags.mlflow.runName"]) == {c.name for c in train.CANDIDATES}
    assert {"metrics.qlike", "metrics.qlike_by_sector/semis", "metrics.dm/p_vs_ewma",
            "metrics.calibration/slope", "metrics.sizing/breach_rate", "metrics.qlike_slice/stressed",
            "metrics.qlike_slice/earnings"} <= set(children.columns)
    parent = tracking.get_run(result.run_id)
    assert parent.data.tags["decision"] == "promote" and parent.data.tags["chosen"] == result.chosen
    top = {a.path for a in tracking.list_artifacts(result.run_id)}
    assert {"evaluation.html", "evaluation.csv"} <= top
    history = tracking.get_metric_history(children["run_id"].iloc[0], "qlike_by_year")
    assert sorted(m.step for m in history) == list(range(2020, 2023))
    artifacts = {a.path for a in tracking.list_artifacts(result.run_id, "plots")}
    assert artifacts == {"plots/qlike_by_sector.png", "plots/forecast_vs_realized.png", "plots/calibration.png"}
    code = {a.path for a in tracking.list_artifacts(result.run_id, "code/vol_pipeline")}
    assert "code/vol_pipeline/train.py" in code
    assert [a.path for a in tracking.list_artifacts(result.run_id, "code/core")] == [
        "code/core/bq.py", "code/core/conventions.py", "code/core/voleval.py", "code/core/volmodels.py"]

    # the backtest: every candidate on the same rows, published and kept with the run
    bt = pq.ParquetFile(backtest_dir / "h3.parquet").read()
    assert bt.schema.remove_metadata() == settings.BACKTEST_SCHEMA
    assert set(bt.column("horizon").to_pylist()) == {3} and set(bt.column("lag").to_pylist()) == {settings.LAG}
    counts = bt.group_by("model").aggregate([("symbol", "count")]).to_pydict()
    assert set(counts["model"]) == {c.name for c in train.CANDIDATES}
    assert len(set(counts["symbol_count"])) == 1 and counts["symbol_count"][0] == result.scores["n"].iloc[0]
    assert [a.path for a in tracking.list_artifacts(result.run_id, "backtest")] == ["backtest/predictions.parquet"]

    # the registry: one model per horizon, a version with its scores, and the alias on it
    name = settings.model_name(3)
    mv = tracking.get_model_version_by_alias(name, settings.CHAMPION)
    assert str(mv.version) == "1" and mv.tags["pooling"] in {"stock", "shrunk", "sector"}
    assert mv.tags["horizon"] == "3" and mv.tags["lag"] == str(settings.LAG)
    signature = mlflow.models.get_model_info(f"models:/{name}/1").signature
    assert signature.inputs.input_names() == ["symbol", "date", "open", "high", "low", "close", "volume"]

    out = tmp_path / "forecasts"
    frame = forecast.run(daily, out=str(out), horizons=(1, 3, 5))     # no champion for 5 yet
    last = daily["date"].max().date()
    table = pq.ParquetFile(out / f"dt={last}" / "forecasts.parquet").read()  # the file, not the dataset
    assert table.schema.remove_metadata() == settings.FORECASTS_SCHEMA
    assert set(frame["lag"]) == {settings.LAG}
    # per horizon: one champion row and one EWMA row per symbol; only EWMA where there is no champion
    pooling = mv.tags["pooling"]
    by = frame.groupby(["horizon", "variant"])["symbol"].apply(sorted).to_dict()
    assert by[(3, f"har_{pooling}")] == by[(3, "ewma")] == by[(5, "ewma")] == sorted(SECTORS)
    assert not any(h == 5 and v != "ewma" for h, v in by)
    champion = frame[(frame["variant"] != "ewma") & (frame["horizon"] == 3)].set_index("symbol")
    assert set(champion["model_version"]) == {"1"} and set(champion["model_name"]) == {name}
    assert frame["forecast_vol"].between(0.05, 2.0).all()
    # the forecast equals the registered model's own prediction...
    model = mlflow.pyfunc.load_model(f"models:/{name}@{settings.CHAMPION}")
    direct = model.predict(daily).set_index("symbol")["forecast_var"]
    assert champion["forecast_var"].to_dict() == pytest.approx(direct.to_dict())
    # ...and the published EWMA equals the backtest's EWMA on the same day, for each horizon
    from core import volmodels as vm
    for h in (1, 5):
        ewma = frame[(frame["variant"] == "ewma") & (frame["horizon"] == h)].set_index("symbol")["forecast_var"]
        ds = vm.har_features(vm.daily_variance(daily), h)
        ref = ds.assign(f=vm.ewma_forecast(ds))[lambda d: d["date"] == daily["date"].max()].set_index("symbol")["f"]
        assert ewma.to_dict() == pytest.approx(ref.to_dict())
    runs = mlflow.search_runs(experiment_names=[settings.FORECAST_EXPERIMENT])
    assert runs["tags.h3_model"].tolist() == [f"{name}/1"] and runs["metrics.h3/n_symbols"].tolist() == [4]
    assert runs["params.missing_champions"].tolist() == ["5"]


def test_failed_sanity_blocks_promotion(lake: tuple[pd.DataFrame, pd.DataFrame],
                                         tracking: mlflow.MlflowClient,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    daily, universe = lake
    assert train.run(daily, universe, eval_start="2021-06-01", backtest_dir=None).promoted

    monkeypatch.setattr(train.ev, "sanity_failures", lambda *a, **k: ["implausible forecast vol for AAA"])
    second = train.run(daily, universe, eval_start="2021-06-01", backtest_dir=None)
    assert second.model_version == "2" and not second.promoted
    assert "sanity: implausible forecast vol for AAA" in second.reasons
    name = settings.model_name(settings.DEFAULT_HORIZON)
    assert str(tracking.get_model_version_by_alias(name, settings.CHAMPION).version) == "1"
    assert tracking.get_model_version(name, "2").tags["decision"] == "hold"


def _published(daily: pd.DataFrame, sessions: int, champion_scale: float, seed: int = 0) -> pd.DataFrame:
    """Forecasts as the forecast job publishes them, for the last `sessions` sessions with a known
    target: a champion (true target times noise times `champion_scale`) and an EWMA-like baseline."""
    from core import volmodels as vm

    rng = np.random.default_rng(seed)
    ds = vm.har_features(vm.daily_variance(daily), 3, lag=settings.LAG).dropna(subset=["target", "var_m"])
    days = np.sort(ds["date"].unique())[-sessions:]
    d = ds[ds["date"].isin(days)]
    champ = d["target"] * np.exp(rng.normal(0, 0.3, len(d))) * champion_scale
    base = 3 * d["var_m"]
    common = {"symbol": d["symbol"].to_numpy(), "as_of": d["date"].to_numpy(), "horizon": 3, "lag": settings.LAG}
    return pd.concat([
        pd.DataFrame({**common, "forecast_var": champ.to_numpy(), "variant": "har_shrunk",
                      "model_name": "vol-har", "model_version": "1"}),
        pd.DataFrame({**common, "forecast_var": base.to_numpy(), "variant": "ewma",
                      "model_name": "ewma", "model_version": ""}),
    ], ignore_index=True)


def test_live_scoring_writes_once_and_stays_quiet_when_healthy(
        lake: tuple[pd.DataFrame, pd.DataFrame], tracking: mlflow.MlflowClient, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    daily, _ = lake
    out = tmp_path / "scores"
    pub = _published(daily, sessions=25, champion_scale=1.0)
    # the newest sessions have no complete window yet: published, but not scorable
    unscored = pub[pub["as_of"] == pub["as_of"].max()].assign(as_of=daily["date"].max())
    scores, healths = evaluate.run(pd.concat([pub, unscored]), daily, out=str(out))
    h = healths.get(3)
    files = sorted(out.glob("dt=*/scores.parquet"))
    assert len(files) == 25 and scores["as_of"].max() < daily["date"].max()
    table = pq.ParquetFile(files[0]).read()
    assert table.schema.remove_metadata() == settings.SCORES_SCHEMA
    assert h is not None and h.sessions == evaluate.WINDOW and not h.degraded
    assert h.champion < h.ewma
    assert evaluate.DEGRADED_EVENT not in capsys.readouterr().out

    first = {f: f.stat().st_mtime_ns for f in files}
    evaluate.run(pub, daily, out=str(out))
    rewritten = [f for f in files if f.stat().st_mtime_ns != first[f]]
    assert len(rewritten) == evaluate.REWRITE                # older sessions are written once
    runs = mlflow.search_runs(experiment_names=[settings.LIVE_EXPERIMENT])
    assert len(runs) == 2 and set(runs["tags.degraded"]) == {"none"}


def test_live_scoring_alerts_when_the_champion_degrades(
        lake: tuple[pd.DataFrame, pd.DataFrame], tracking: mlflow.MlflowClient, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    daily, _ = lake
    pub = _published(daily, sessions=25, champion_scale=4.0)  # badly over-forecasting champion
    _, healths = evaluate.run(pub, daily, out=str(tmp_path / "scores"))
    h = healths.get(3)
    assert h is not None and h.degraded and h.p_ewma_better < evaluate.DEGRADED_P
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    alert = next(line for line in lines if line.get("event") == evaluate.DEGRADED_EVENT)
    assert alert["severity"] == "WARNING" and alert["champion"] == "har_shrunk" and alert["horizon"] == 3


def test_live_scoring_with_nothing_to_score(lake: tuple[pd.DataFrame, pd.DataFrame],
                                            tracking: mlflow.MlflowClient, tmp_path: Path) -> None:
    daily, _ = lake
    pub = _published(daily, sessions=1, champion_scale=1.0).assign(as_of=daily["date"].max())
    scores, healths = evaluate.run(pub, daily, out=str(tmp_path / "scores"))
    h = healths.get(3)
    assert scores.empty and h is None
    assert mlflow.search_runs(experiment_names=[settings.LIVE_EXPERIMENT])["tags.mlflow.runName"].tolist() == [
        "evaluate-nothing-yet"]


def test_metric_names_are_mlflow_safe() -> None:
    assert train.slug("Memory & Storage") == "memory_storage"
    assert train.slug("Mega-cap Tech") == "mega_cap_tech"


def test_live_scoring_uses_each_rows_own_window(lake: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Rows published before the lag column (lag null = 0) and current rows (lag 1)
    are scored against different realized windows."""
    from core import volmodels as vm

    daily, _ = lake
    v = vm.daily_variance(daily)
    day = np.sort(v["date"].unique())[-30]
    base = {"symbol": "AAA", "as_of": day, "horizon": 3, "forecast_var": 1e-3, "variant": "ewma",
            "model_name": "ewma", "model_version": ""}
    pub = pd.DataFrame([{**base, "lag": None}, {**base, "lag": 1}])
    scores = evaluate.score(pub, daily)
    t0 = vm.har_features(v, 3, lag=0).set_index(["symbol", "date"]).loc[("AAA", day), "target"]
    t1 = vm.har_features(v, 3, lag=1).set_index(["symbol", "date"]).loc[("AAA", day), "target"]
    assert scores.set_index("lag")["target_var"].to_dict() == {0: pytest.approx(t0), 1: pytest.approx(t1)}
