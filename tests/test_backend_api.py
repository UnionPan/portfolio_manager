"""Tests for the FastAPI dashboard backend (app.backend).

Uses fastapi.testclient.TestClient with the data layer + Portfolio.from_csv
monkeypatched against a synthetic book (same pattern as test_portfolio_tools).
The agent endpoints are driven by a scripted fake completion_fn so they run
offline. We also assert no order/execution route exists.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import agents.tools.portfolio_tools as pt
from app.backend.main import create_app
from app.backend.vol import VolData
from core.portfolio import Portfolio, Position

TICKERS = ["AAPL", "MSFT", "NVDA"]


@pytest.fixture
def synthetic_market(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-05-01", periods=260, freq="B")
    eq = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0006, 0.012, (260, 3)), axis=0),
        index=idx, columns=TICKERS,
    )
    spy = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0004, 0.010, (260, 1)), axis=0),
        index=idx, columns=["SPY"],
    )
    frame = pd.concat([eq, spy], axis=1)

    def fake_get_prices(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return frame[[c for c in cols if c in frame.columns]]

    def fake_get_returns(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return frame[[c for c in cols if c in frame.columns]].pct_change().dropna()

    monkeypatch.setattr(pt.data, "get_prices", fake_get_prices)
    monkeypatch.setattr(pt.data, "get_returns", fake_get_returns)

    port = Portfolio(
        positions=[
            Position("AAPL", 100, 150.0, dt.date(2024, 1, 1)),
            Position("MSFT", 50, 300.0, dt.date(2024, 1, 1)),
            Position("NVDA", 30, 400.0, dt.date(2024, 1, 1)),
        ],
        cash=5000.0, as_of=dt.date(2026, 5, 1),
    )
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))


class FakeVolLoader:
    """Stands in for core.bq: synthetic bars, universe, published forecasts, backtest."""

    def __init__(self, fail: bool = False) -> None:
        from core import volmonitor as mon

        self.calls = 0
        self.fail = fail
        rng = np.random.default_rng(3)
        frames = []
        for i, sym in enumerate(["AAPL", "NVDA"]):
            close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01 * (i + 1), 80)))
            open_ = np.r_[100.0, close[:-1]]
            frames.append(pd.DataFrame({"symbol": sym, "date": pd.bdate_range("2026-06-01", periods=80),
                                        "open": open_, "high": np.maximum(open_, close) * 1.003,
                                        "low": np.minimum(open_, close) * 0.997, "close": close,
                                        "volume": 1000}))
        self._bars = pd.concat(frames, ignore_index=True)
        real = mon.realized(self._bars, 3, lag=1).dropna(subset=["realized_1m"])
        last = real["date"].max()
        today = real[real["date"] == last]
        var = (today["realized_1m"] / 100) ** 2 * 3 / 252
        self._forecasts = pd.concat([
            pd.DataFrame({"symbol": today["symbol"], "as_of": last, "forecast_var": var * k,
                          "variant": v, "model_name": n, "model_version": ver, "horizon": 3, "lag": lag,
                          "created_at": pd.Timestamp("2026-09-30", tz="UTC")})
            for v, n, ver, k, lag in (("har_shrunk", "vol-har-h3", "3", 1.0, 1), ("ewma", "ewma", "", 1.1, 1),
                                      # published under the old convention: must not show up
                                      ("har_shrunk", "vol-har", "1", 9.0, None))])
        bt = real.dropna(subset=["realized_next"])
        target = (bt["realized_next"] / 100) ** 2 * 3 / 252
        self._backtest = pd.concat([pd.DataFrame({"symbol": bt["symbol"], "date": bt["date"], "model": m,
                                                  "forecast_var": target * k, "target_var": target,
                                                  "horizon": 3, "lag": 1, "run_id": "run-1"})
                                    for m, k in (("ewma", 1.3), ("har_shrunk", 1.05))])

    def daily_bars(self) -> pd.DataFrame:
        self.calls += 1
        if self.fail:
            raise RuntimeError("no usable Google credentials")
        return self._bars

    def universe(self) -> pd.DataFrame:
        return pd.DataFrame({"symbol": ["AAPL", "NVDA", "SHOP"], "name": ["Apple", "NVIDIA", "Shopify"],
                             "sector": ["Mega-cap Tech", "Semiconductors", "Software"],
                             "asset_class": "stock"})

    def forecasts(self) -> pd.DataFrame:
        return self._forecasts

    def backtest(self) -> pd.DataFrame:
        return self._backtest

    def forecast_scores(self) -> pd.DataFrame:
        f = self._forecasts[self._forecasts["lag"].notna()]
        f = f.assign(as_of=f["as_of"] - pd.Timedelta(days=7))
        return f.assign(target_var=f["forecast_var"], qlike=np.where(f["variant"] == "ewma", 0.4, 0.3))


def _client(tmp_path: Path, completion_fn=None, vol_loader=None) -> TestClient:
    memo_dir = tmp_path / "memos"
    proposal_dir = tmp_path / "proposals"
    memo_dir.mkdir()
    proposal_dir.mkdir()
    (memo_dir / "nvda-weekly.md").write_text("# NVDA weekly\nUp 5%.")
    (proposal_dir / "2026-05-01-rebalance.md").write_text("# Rebalance\nBuy AAPL.")
    app = create_app(
        positions_path=tmp_path / "positions.csv",
        memo_dir=memo_dir, proposal_dir=proposal_dir,
        completion_fn=completion_fn,
        vol_data=VolData(vol_loader or FakeVolLoader()),
    )
    return TestClient(app)


# ---- data endpoints ------------------------------------------------- #


def test_health(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_holdings(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/holdings")
    assert r.status_code == 200
    body = r.json()
    assert body["n_positions"] == 3
    assert "CASH" in body["weights"]


def test_risk(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/risk?lookback_days=365")
    assert r.status_code == 200
    assert "sharpe" in r.json() and "beta_to_spy" in r.json()


def test_frontier_has_markers_and_current(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/frontier?n_points=6")
    assert r.status_code == 200
    body = r.json()
    assert len(body["frontier"]) == 6
    assert "max_sharpe" in body["markers"] and "min_variance" in body["markers"]
    assert body["current"] is not None and "vol_pct" in body["current"]


# ---- volatility tab ------------------------------------------------- #


def test_vol_overview(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/vol/overview")
    assert r.status_code == 200
    body = r.json()
    assert body["champion"] == {"variant": "har_shrunk", "model_name": "vol-har-h3", "model_version": "3"}
    assert body["horizon"] == 3 and body["lag"] == 1 and body["horizons"] == [3]
    assert body["data_date"] == body["forecast_date"]
    models = {m["name"]: m for m in body["models"]}
    assert models["har_shrunk"]["is_champion"] and models["ewma"]["is_baseline"]
    assert models["har_shrunk"]["qlike_backtest"] < models["ewma"]["qlike_backtest"]
    assert models["har_shrunk"]["live"]["qlike"] == pytest.approx(0.3) and models["ewma"]["live"]["sessions"] == 1
    assert body["live_window"] == 20 and len(body["live_daily"]) == 1
    assert body["live_daily"][0]["ewma"] == pytest.approx(0.4)
    rows = {row["symbol"]: row for row in body["rows"]}
    assert set(rows) == {"AAPL", "NVDA", "SHOP"}
    assert rows["AAPL"]["weight"] > 0 and rows["SHOP"]["weight"] is None
    assert rows["NVDA"]["forecast"] > rows["AAPL"]["forecast"] > 0
    assert rows["SHOP"]["forecast"] is None          # in the universe, no data yet
    assert body["held_outside_universe"] == ["MSFT"]  # held, but not collected


def test_vol_ticker(tmp_path: Path, synthetic_market: None) -> None:
    client = _client(tmp_path)
    body = client.get("/api/vol/ticker/nvda").json()
    assert body["symbol"] == "NVDA" and body["champion"] == "har_shrunk"
    assert set(body["qlike"]) == {"ewma", "har_shrunk"}
    last = body["points"][-1]
    assert last["published:har_shrunk"] is not None and last["realized_next"] is None
    assert any(p["backtest:ewma"] is not None for p in body["points"])
    assert client.get("/api/vol/ticker/ZZZZ").status_code == 404


def test_vol_horizons(tmp_path: Path, synthetic_market: None) -> None:
    client = _client(tmp_path)
    five = client.get("/api/vol/overview?horizon=5").json()
    assert five["horizon"] == 5 and five["models"] == [] and five["champion"] is None
    assert all(r["forecast"] is None for r in five["rows"])          # nothing published for H=5 yet
    assert client.get("/api/vol/overview?horizon=7").status_code == 400
    assert client.get("/api/vol/ticker/NVDA?horizon=5").json()["horizon"] == 5


def test_vol_data_is_cached_until_refresh(tmp_path: Path, synthetic_market: None) -> None:
    loader = FakeVolLoader()
    client = _client(tmp_path, vol_loader=loader)
    client.get("/api/vol/overview")
    client.get("/api/vol/ticker/AAPL")
    assert loader.calls == 1
    assert client.post("/api/vol/refresh").json() == {"ok": True}
    client.get("/api/vol/overview")
    assert loader.calls == 2


def test_vol_unavailable_is_a_clear_503(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path, vol_loader=FakeVolLoader(fail=True)).get("/api/vol/overview")
    assert r.status_code == 503
    assert "credentials" in r.json()["detail"]


# ---- memos / proposals --------------------------------------------- #


def test_list_and_read_memos(tmp_path: Path, synthetic_market: None) -> None:
    client = _client(tmp_path)
    listing = client.get("/api/memos").json()
    assert any(m["name"] == "nvda-weekly.md" for m in listing)
    content = client.get("/api/memos/nvda-weekly.md").json()
    assert content["content"].startswith("# NVDA weekly")


def test_read_proposal(tmp_path: Path, synthetic_market: None) -> None:
    body = _client(tmp_path).get("/api/proposals/2026-05-01-rebalance.md").json()
    assert "Rebalance" in body["content"]


def test_path_traversal_blocked(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/memos/..%2f..%2fsecrets.md")
    assert r.status_code in (400, 404)


def test_missing_memo_404(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/memos/nope.md")
    assert r.status_code == 404


# ---- agent endpoints (scripted fake) -------------------------------- #


def _scripted_completion(responses):
    it = iter(responses)
    return lambda **_: next(it)


class _Obj(dict):
    __getattr__ = dict.get


def _resp(content=None, tool_calls=None) -> _Obj:
    return _Obj(choices=[_Obj(message=_Obj(content=content, tool_calls=tool_calls))])


def test_research_endpoint_runs_with_fake_model(tmp_path: Path, synthetic_market: None) -> None:
    fake = _scripted_completion([_resp(content="NVDA looks strong. (no tools)")])
    r = _client(tmp_path, completion_fn=fake).post("/api/research", json={"query": "nvda?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("NVDA looks strong")
    assert body["file"] is not None  # autosaved memo


def test_rebalance_endpoint_runs_with_fake_model(tmp_path: Path, synthetic_market: None) -> None:
    fake = _scripted_completion([_resp(content="Proposed tilt to AAPL.")])
    r = _client(tmp_path, completion_fn=fake).post("/api/rebalance", json={"query": "rebalance"})
    assert r.status_code == 200
    assert r.json()["file"] is not None


def test_no_order_or_money_routes(tmp_path: Path, synthetic_market: None) -> None:
    app = create_app(positions_path=tmp_path / "positions.csv",
                     memo_dir=tmp_path, proposal_dir=tmp_path)
    paths = " ".join(r.path for r in app.routes).lower()
    for banned in ("order", "buy", "sell", "trade", "transfer", "withdraw", "deposit", "execute"):
        assert banned not in paths, f"forbidden route fragment: {banned}"
