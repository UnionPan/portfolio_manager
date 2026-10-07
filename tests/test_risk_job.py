"""The risk-scoring job (vol_pipeline.risk) against a throwaway MLflow (SQLite), no cloud."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")
pq = pytest.importorskip("pyarrow.parquet")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from vol_pipeline import risk, settings  # noqa: E402

from core.costs import CostModel  # noqa: E402
from core.engine import Engine, MarketData  # noqa: E402
from core.engine.backtest import RiskCandidate  # noqa: E402

# Return variance, not the range-based proxy: on synthetic bars this is the model that is calibrated.
TRAILING = RiskCandidate("trailing_sample", "trailing", "sample")


def _engine(n_days: int = 600, shock_from: int | None = None, seed: int = 0) -> Engine:
    """16 names on one market factor; from `shock_from` on, every return is 3x larger."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    scale = np.where(np.arange(n_days) >= (shock_from if shock_from is not None else n_days), 3.0, 1.0)
    mkt = rng.normal(0, 0.008, n_days)
    frames, rows = [], []
    for i in range(16):
        sym = f"S{i:02d}"
        r = scale * ((0.5 + 0.1 * (i % 4)) * mkt + rng.normal(0, 0.008 + 0.001 * i, n_days))
        close = 40 * np.cumprod(1 + r)
        open_ = np.r_[40.0, close[:-1]]
        frames.append(pd.DataFrame({"symbol": sym, "date": dates, "open": open_,
                                    "high": np.maximum(open_, close) * 1.002,
                                    "low": np.minimum(open_, close) * 0.998, "close": close, "volume": 1e6}))
        rows.append({"symbol": sym, "name": sym, "sector": "AB"[i % 2], "asset_class": "stock"})
    return Engine(MarketData(pd.concat(frames, ignore_index=True), pd.DataFrame(rows), None, CostModel()))


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> mlflow.MlflowClient:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    for var in ("CLOUD_RUN_JOB", "CLOUD_RUN_EXECUTION", "GIT_COMMIT"):
        monkeypatch.delenv(var, raising=False)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield mlflow.MlflowClient()
    mlflow.set_tracking_uri(None)


def _start(engine: Engine, sessions: int) -> str:
    return str(pd.Timestamp(engine.market.sessions[-sessions]).date())


def test_scores_each_session_once_and_stays_quiet_when_calibrated(
        tracking: mlflow.MlflowClient, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eng = _engine()
    out = tmp_path / "risk_scores"
    kw = {"out": str(out), "horizons": [1, 5], "start": _start(eng, 130), "candidate": TRAILING}
    scores, checks = risk.run_score(eng, **kw)
    files = sorted(out.glob("dt=*/h*.parquet"))
    # windows end at t+1+H: the last 1+H sessions are not scorable yet
    assert len(files) == (130 - 2) + (130 - 6)
    assert risk.written(str(out)) == {(f.parent.name.removeprefix("dt="), int(f.stem[1:])) for f in files}
    table = pq.ParquetFile(files[0]).read()
    assert table.schema.remove_metadata() == settings.RISK_SCORES_SCHEMA
    assert (scores["reported"] >= scores["predicted"]).all() and set(scores["horizon"]) == {1, 5}
    c = checks[5][risk.WATCH]
    assert c.sessions == 124 and risk.verdict(c) == "ok" and 0.7 < c.bias < 1.4
    assert risk.MISCALIBRATED_EVENT not in capsys.readouterr().out

    first = {f: f.stat().st_mtime_ns for f in files}
    again, _ = risk.run_score(eng, **kw)
    rewritten = [f for f in files if f.stat().st_mtime_ns != first[f]]
    assert len(rewritten) == 2 * risk.REWRITE                  # older sessions are written once
    assert again["as_of"].nunique() == risk.REWRITE + 4        # H=1 and H=5 end on different sessions
    runs = mlflow.search_runs(experiment_names=[settings.RISK_LIVE_EXPERIMENT])
    assert len(runs) == 2 and set(runs["tags.miscalibrated"]) == {"none"}
    assert "metrics.h5/book/bias" in runs


def test_alerts_when_reported_risk_is_understated(tracking: mlflow.MlflowClient, tmp_path: Path,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    eng = _engine(shock_from=450)        # vol triples; a year of trailing data is slow to notice
    _, checks = risk.run_score(eng, out=str(tmp_path / "s"), horizons=[3], start=_start(eng, 140),
                               candidate=TRAILING)
    c = checks[3][risk.WATCH]
    assert risk.verdict(c) == "understated" and c.lo > risk.HIGH
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    alert = next(x for x in lines if x.get("event") == risk.MISCALIBRATED_EVENT)
    assert alert["severity"] == "WARNING" and alert["horizon"] == 3 and alert["verdict"] == "understated"
    run = mlflow.search_runs(experiment_names=[settings.RISK_LIVE_EXPERIMENT]).iloc[0]
    assert run["tags.miscalibrated"] == "h3:understated"


def test_too_early_to_judge(tracking: mlflow.MlflowClient, tmp_path: Path) -> None:
    eng = _engine(shock_from=450)
    _, checks = risk.run_score(eng, out=str(tmp_path / "s"), horizons=[3], start=_start(eng, 30),
                               candidate=TRAILING)
    assert risk.verdict(checks[3][risk.WATCH]) == "too early"


def test_backtest_logs_every_horizon(tracking: mlflow.MlflowClient) -> None:
    eng = _engine(n_days=420)
    cands = (TRAILING, RiskCandidate("trailing_lw", "trailing", "ledoit_wolf"), risk.LIVE)
    results = risk.run_backtest(eng, horizons=[3, 10], start=_start(eng, 120), candidates=cands)
    assert set(results) == {3, 10} and set(results[3].rows["candidate"]) == {c.name for c in cands}
    with pytest.raises(ValueError, match="default risk model"):
        risk.run_backtest(eng, horizons=[3], candidates=cands[:2])
    run = mlflow.search_runs(experiment_names=[settings.RISK_EXPERIMENT]).iloc[0]
    assert run["tags.default"] == "har_qis" and "tags.challengers" in run
    assert np.isfinite(run["metrics.h3/gmv_long_only/trailing_lw/bias"])
    arts = {a.path for a in tracking.list_artifacts(run["run_id"], "h3")}
    assert arts == {"h3/summary.csv", "h3/comparisons.csv"}
