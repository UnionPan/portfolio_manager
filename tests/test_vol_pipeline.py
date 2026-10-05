"""The vol pipeline end to end against a throwaway MLflow (SQLite), no cloud.

Synthetic daily bars -> train (walk-forward, child runs, registry, alias)
-> forecast (load @champion, write the Parquet the BigQuery table reads).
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

from vol_pipeline import forecast, settings, train  # noqa: E402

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
    result = train.run(daily, universe, eval_start="2020-06-01")

    # one parent run, one child per candidate, all scored on the same rows
    assert result.model_version == "1" and result.promoted
    assert result.winner in {"har_stock", "har_shrunk", "har_sector"}
    assert result.scores["n"].nunique() == 1
    children = mlflow.search_runs(experiment_names=[settings.TRAIN_EXPERIMENT],
                                  filter_string=f"tags.mlflow.parentRunId = '{result.run_id}'")
    assert set(children["tags.mlflow.runName"]) == {c.name for c in train.CANDIDATES}
    assert {"metrics.qlike", "metrics.qlike_by_sector/semis"} <= set(children.columns)
    history = tracking.get_metric_history(children["run_id"].iloc[0], "qlike_by_year")
    assert sorted(m.step for m in history) == list(range(2020, 2023))
    artifacts = {a.path for a in tracking.list_artifacts(result.run_id, "plots")}
    assert artifacts == {"plots/qlike_by_sector.png", "plots/forecast_vs_realized.png"}
    code = {a.path for a in tracking.list_artifacts(result.run_id, "code/vol_pipeline")}
    assert "code/vol_pipeline/train.py" in code
    assert [a.path for a in tracking.list_artifacts(result.run_id, "code/core")] == ["code/core/volmodels.py"]

    # the registry: a version with its scores, and the alias on it
    mv = tracking.get_model_version_by_alias(settings.MODEL_NAME, settings.CHAMPION)
    assert str(mv.version) == "1" and mv.tags["pooling"] in {"stock", "shrunk", "sector"}
    signature = mlflow.models.get_model_info(f"models:/{settings.MODEL_NAME}/1").signature
    assert signature.inputs.input_names() == ["symbol", "date", "open", "high", "low", "close", "volume"]

    out = tmp_path / "forecasts"
    frame = forecast.run(daily, out=str(out))
    last = daily["date"].max().date()
    table = pq.ParquetFile(out / f"dt={last}" / "forecasts.parquet").read()  # the file, not the dataset
    assert table.schema.remove_metadata() == settings.FORECASTS_SCHEMA
    assert sorted(table.column("symbol").to_pylist()) == sorted(SECTORS)
    assert set(frame["model_version"]) == {"1"}
    assert frame["forecast_vol"].between(0.05, 2.0).all()
    # the forecast equals the registered model's own prediction
    model = mlflow.pyfunc.load_model(f"models:/{settings.MODEL_NAME}@{settings.CHAMPION}")
    direct = model.predict(daily).set_index("symbol")["forecast_var"]
    assert frame.set_index("symbol")["forecast_var"].to_dict() == pytest.approx(direct.to_dict())
    runs = mlflow.search_runs(experiment_names=[settings.FORECAST_EXPERIMENT])
    assert runs["tags.model_version"].tolist() == ["1"] and runs["metrics.n_symbols"].tolist() == [4]


def test_champion_stays_when_ewma_wins(lake: tuple[pd.DataFrame, pd.DataFrame],
                                       tracking: mlflow.MlflowClient,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    daily, universe = lake
    assert train.run(daily, universe, eval_start="2021-06-01").promoted

    score_all = train.score_all

    def har_loses(wide: pd.DataFrame, sectors: dict[str, str]) -> pd.DataFrame:
        scores = score_all(wide, sectors)
        scores.loc[scores.index != train.BASELINE, "qlike"] += 1.0
        return scores

    monkeypatch.setattr(train, "score_all", har_loses)
    second = train.run(daily, universe, eval_start="2021-06-01")
    assert second.model_version == "2" and not second.promoted
    assert str(tracking.get_model_version_by_alias(settings.MODEL_NAME, settings.CHAMPION).version) == "1"


def test_metric_names_are_mlflow_safe() -> None:
    assert train.slug("Memory & Storage") == "memory_storage"
    assert train.slug("Mega-cap Tech") == "mega_cap_tech"
