"""The vol pipeline end to end against a throwaway MLflow (SQLite), no cloud.

Synthetic daily bars -> train one model for every horizon (walk-forward, child runs,
registry, alias) -> load @champion the way the dashboard serves it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from vol_pipeline import settings, train  # noqa: E402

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


def test_train_registers_a_servable_model(lake: tuple[pd.DataFrame, pd.DataFrame],
                                          tracking: mlflow.MlflowClient) -> None:
    daily, universe = lake
    events = pd.DataFrame({"symbol": ["AAA", "CCC"], "report_date": pd.to_datetime(["2021-04-28", "2022-01-26"]),
                           "timing": ["pm", "am"]})
    lake = "gs://portfolio-manager-lake-mirror"
    sources = {"bars_1d": ("live", f"{lake}/bars_1d/"), "universe": ("live", f"{lake}/universe/"),
               "earnings": ("dt<=2026-10-14", f"{lake}/earnings/")}
    result = train.run(daily, universe, horizons=(1, 3), eval_start="2020-06-01", events=events, sources=sources)

    # one parent run, one child per HAR candidate (EWMA is the parent's baseline), all scored on the same rows
    assert result.model_version == "1" and result.promoted
    assert result.winner in {"har_shrunk", "har_sector"}
    assert list(result.assessment.by_horizon.index.get_level_values("horizon").unique()) == [1, 3]
    assert result.scores["n"].nunique() == 1
    children = mlflow.search_runs(experiment_names=[settings.TRAIN_EXPERIMENT],
                                  filter_string=f"tags.mlflow.parentRunId = '{result.run_id}'")
    assert set(children["tags.mlflow.runName"]) == {"har_shrunk", "har_sector"}
    assert {"metrics.qlike", "metrics.qlike_by_sector/semis", "metrics.dm/p_vs_ewma",
            "metrics.calibration/slope", "metrics.sizing/breach_rate", "metrics.qlike_slice/stressed",
            "metrics.qlike_slice/earnings", "metrics.qlike_by_horizon/h1",
            "metrics.qlike_by_horizon/h3"} <= set(children.columns)
    assert not any(c.startswith("metrics.qlike_by_sector/h") for c in children.columns)
    parent = tracking.get_run(result.run_id)
    assert {(d.dataset.name, d.tags[0].value) for d in parent.inputs.dataset_inputs} == {
        ("bars_1d@live", "training"), ("universe@live", "training"), ("earnings@dt<=2026-10-14", "evaluation")}
    assert {"qlike", "qlike_ewma", "dm_p_vs_ewma", "qlike_by_horizon/h1", "qlike_ewma_by_horizon/h3"} <= set(parent.data.metrics)
    assert parent.data.tags["decision"] == "promote" and parent.data.tags["chosen"] == result.chosen
    top = {a.path for a in tracking.list_artifacts(result.run_id)}
    assert {"evaluation.html", "evaluation.csv"} <= top
    history = tracking.get_metric_history(children["run_id"].iloc[0], "qlike_by_year")
    assert sorted(m.step for m in history) == list(range(2020, 2023))
    artifacts = {a.path for a in tracking.list_artifacts(result.run_id, "plots")}
    assert artifacts == {"plots/qlike_by_sector.png", "plots/forecast_vs_realized_h3.png", "plots/calibration_h3.png"}
    code = {a.path for a in tracking.list_artifacts(result.run_id, "code/vol_pipeline")}
    assert "code/vol_pipeline/train.py" in code
    assert [a.path for a in tracking.list_artifacts(result.run_id, "code/core")] == [
        "code/core/bq.py", "code/core/conventions.py", "code/core/voleval.py", "code/core/volmodels.py"]

    # the backtest: every candidate on the same rows, kept with the run (the dashboard reads it from there)
    assert [a.path for a in tracking.list_artifacts(result.run_id, "backtest")] == ["backtest/predictions.parquet"]
    bt = pq.ParquetFile(mlflow.artifacts.download_artifacts(run_id=result.run_id,
                                                            artifact_path="backtest/predictions.parquet")).read()
    assert bt.schema.remove_metadata() == settings.BACKTEST_SCHEMA
    assert set(bt.column("horizon").to_pylist()) == {1, 3} and set(bt.column("lag").to_pylist()) == {settings.LAG}
    counts = bt.group_by("model").aggregate([("symbol", "count")]).to_pydict()
    assert set(counts["model"]) == {c.name for c in train.CANDIDATES}
    assert len(set(counts["symbol_count"])) == 1 and counts["symbol_count"][0] == result.scores["n"].iloc[0]

    # the registry: one model for every horizon, a version with its scores, and the alias on it
    name = settings.MODEL_NAME
    assert [m.name for m in tracking.search_registered_models()] == [name]
    mv = tracking.get_model_version_by_alias(name, settings.CHAMPION)
    assert str(mv.version) == "1" and mv.tags["pooling"] in {"shrunk", "sector"}
    assert mv.tags["horizons"] == "1,3" and mv.tags["lag"] == str(settings.LAG)
    # the model's page: parameters, and metrics linked to the training data
    logged = mlflow.get_logged_model(mv.source.removeprefix("models:/"))
    assert logged.name == name and logged.params["pooling"] == mv.tags["pooling"] and logged.params["horizons"] == "[1, 3]"
    assert logged.params["candidate"] == result.chosen
    linked = {m.key: m.dataset_name for m in logged.metrics}
    assert linked["qlike"] == "bars_1d@live" and "qlike_by_horizon/h3" in linked
    signature = mlflow.models.get_model_info(f"models:/{name}/1").signature
    assert signature.inputs.input_names() == ["symbol", "date", "open", "high", "low", "close", "volume"]
    assert [p.name for p in signature.params.params] == ["horizon"]

    # what serving loads: the champion predicts the latest session for every symbol, at any horizon
    model = mlflow.pyfunc.load_model(f"models:/{name}@{settings.CHAMPION}")
    recent = daily[daily["date"] >= daily["date"].unique()[-60]]
    by_h = {h: model.predict(recent, params={"horizon": h}).set_index("symbol") for h in (1, 2, 3)}
    for h, pred in by_h.items():
        assert set(pred.index) == set(SECTORS) and (pred["date"] == daily["date"].max()).all()
        assert (pred["horizon"] == h).all() and pred["forecast_vol"].between(0.05, 2.0).all()
    assert (by_h[1]["forecast_var"] < by_h[2]["forecast_var"]).all()   # 2 sessions: between the trained 1 and 3
    assert (by_h[2]["forecast_var"] < by_h[3]["forecast_var"]).all()
    pd.testing.assert_frame_equal(model.predict(recent), by_h[3].reset_index())   # the default horizon


def test_failed_sanity_blocks_promotion(lake: tuple[pd.DataFrame, pd.DataFrame],
                                         tracking: mlflow.MlflowClient,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    daily, universe = lake
    assert train.run(daily, universe, horizons=(1, 3), eval_start="2021-06-01").promoted

    monkeypatch.setattr(train.ev, "sanity_failures",
                        lambda fit, latest, horizon: ["implausible forecast vol for AAA"] if horizon == 3 else [])
    second = train.run(daily, universe, horizons=(1, 3), eval_start="2021-06-01")
    assert second.model_version == "2" and not second.promoted
    assert "sanity: H = 3: implausible forecast vol for AAA" in second.reasons
    name = settings.MODEL_NAME
    assert str(tracking.get_model_version_by_alias(name, settings.CHAMPION).version) == "1"
    assert tracking.get_model_version(name, "2").tags["decision"] == "hold"


def test_metric_names_are_mlflow_safe() -> None:
    assert train.slug("Memory & Storage") == "memory_storage"
    assert train.slug("Mega-cap Tech") == "mega_cap_tech"
