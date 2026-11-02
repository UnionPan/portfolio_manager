"""Tests for the FastAPI dashboard backend (app.backend).

Uses fastapi.testclient.TestClient with the data layer + Portfolio.from_csv
monkeypatched against a synthetic book (same pattern as test_portfolio_tools).
The agent endpoints are driven by a scripted fake completion_fn so they run
offline. We also assert no order/execution route exists.
"""

from __future__ import annotations

import datetime as dt
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

import agents.tools.portfolio_tools as pt
from app.backend.engine import EngineData
from app.backend.main import create_app
from app.backend.positions_sync import PositionsSync
from app.backend.vol import VolData
from core.costs import CostModel
from core.engine import MarketData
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
    """Stands in for vol.ServedSource: synthetic bars, universe, the champion's forecasts and backtest."""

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

    def forecasts(self, daily: pd.DataFrame) -> pd.DataFrame:
        return self._forecasts

    def backtest(self) -> pd.DataFrame:
        return self._backtest


ENGINE_SECTORS = {"AAPL": "Mega-cap Tech", "MSFT": "Mega-cap Tech", "GOOG": "Mega-cap Tech",
                  "NVDA": "Semiconductors", "AMD": "Semiconductors", "AVGO": "Semiconductors"}


class FakeEngineMarket:
    """Stands in for MarketData.from_bigquery: a year and a half of bars on a two-sector market."""

    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def __call__(self) -> MarketData:
        self.calls += 1
        if self.fail:
            raise RuntimeError("no usable Google credentials")
        rng = np.random.default_rng(5)
        n = 400
        dates = pd.bdate_range("2025-03-03", periods=n)
        mkt, semis = rng.normal(0, 0.009, n), rng.normal(0, 0.007, n)
        frames = []
        for i, (sym, sec) in enumerate(ENGINE_SECTORS.items()):
            sd = 0.01 + 0.003 * i
            r = mkt + (semis if sec == "Semiconductors" else 0) + rng.normal(0, sd, n)
            close = 100 * np.exp(np.cumsum(r))
            open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.3 * sd, n))
            frames.append(pd.DataFrame({"symbol": sym, "date": dates, "open": open_,
                                        "high": np.maximum(open_, close) * (1 + abs(rng.normal(0, sd / 2, n))),
                                        "low": np.minimum(open_, close) * (1 - abs(rng.normal(0, sd / 2, n))),
                                        "close": close, "volume": 1_000_000}))
        universe = pd.DataFrame({"symbol": list(ENGINE_SECTORS), "name": list(ENGINE_SECTORS),
                                 "sector": list(ENGINE_SECTORS.values()), "asset_class": "stock"})
        universe["theme"] = universe["sector"].map({"Mega-cap Tech": "Mega-cap Platforms",
                                                    "Semiconductors": "Compute & Data-center Chips"})
        return MarketData(pd.concat(frames, ignore_index=True), universe, None,
                          CostModel(pd.Series(5e-4, index=list(ENGINE_SECTORS))))


def _client(tmp_path: Path, completion_fn=None, vol_loader=None, engine_data=None) -> TestClient:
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
        engine_data=engine_data or EngineData(FakeEngineMarket()),
        # never Robinhood from a test, whatever PM_POSITIONS_AUTO_SYNC says in .env
        positions_sync=PositionsSync(tmp_path / "positions.csv", auto=False, client_factory=_no_broker),
    )
    return TestClient(app)


def _no_broker():
    raise AssertionError("a test reached Robinhood")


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


def test_frontier_from_the_engine(tmp_path: Path, synthetic_market: None) -> None:
    api = _client(tmp_path)
    body = api.get("/api/frontier?returns=historical&points=8&rf=0.03").json()
    curve = body["frontier"]
    assert len(curve) == 8 and all(b["ret"] >= a["ret"] - 1e-9 for a, b in itertools.pairwise(curve))
    assert body["min_variance"]["vol"] <= min(p["vol"] for p in curve) + 1e-9
    t, cml = body["max_sharpe"], body["cml"]
    (x0, y0), (x1, y1) = cml["line"]
    assert y1 == pytest.approx(y0 + cml["sharpe"] * x1)                                 # a straight line
    assert (x0, y0) == (0.0, 0.03) and x1 > t["vol"]
    assert cml["sharpe"] == pytest.approx((t["ret"] - 0.03) / t["vol"])
    assert y0 + cml["sharpe"] * t["vol"] == pytest.approx(t["ret"])                   # it touches max-Sharpe
    # the account as it is (the fixture holds some cash, no margin) vs its positions scaled to 1x
    acct, mix = body["account"], body["mix"]
    assert acct["leverage"] < 1 and acct["vol"] == pytest.approx(acct["leverage"] * mix["vol"], rel=1e-6)
    assert body["rf_source"] == "set by you" and body["not_modeled"] == {}


def test_frontier_choices_and_limits(tmp_path: Path, synthetic_market: None) -> None:
    api = _client(tmp_path)
    zero = api.get("/api/frontier?returns=zero&rf=0.03").json()
    assert zero["max_sharpe"] is None and zero["cml"] is None              # no view: only minimum variance
    assert {round(p["ret"], 9) for p in zero["frontier"]} == {0.03}
    assert api.get("/api/frontier?risk=historical&returns=implied").status_code == 200
    r = api.get("/api/frontier?returns=historical&max_weight=0.2")
    assert r.status_code == 422 and "raise it to at least 34%" in r.json()["detail"]
    assert api.get("/api/frontier?returns=nonsense").status_code == 422
    assert api.get("/api/frontier").json()["rf_source"] == "the engine's default cash rate"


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


# ---- optimizer (portfolio engine) ----------------------------------- #


def test_engine_options(tmp_path: Path, synthetic_market: None) -> None:
    body = _client(tmp_path).get("/api/engine/options").json()
    assert {"har_shrunk", "ewma"} <= set(body["models"]["vol"]) and "qis" in body["models"]["corr"]
    assert "implied_book" in body["models"]["returns"] and body["horizons"] == [1, 3, 5, 10, 21]
    assert body["sectors"] == ["Mega-cap Tech", "Semiconductors"]
    assert body["default"]["universe"]["mode"] == "held" and body["default"]["horizon"] == 3
    assert "nothing is sent to a broker" in body["note"]


def test_engine_proposal_explains_every_name(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).post("/api/engine/decide", json={})
    assert r.status_code == 200
    body = r.json()
    s = body["summary"]
    rows = {row["symbol"]: row for row in body["rows"]}
    assert set(rows) == {"AAPL", "MSFT", "NVDA"}                       # held names only (the default)
    assert all(row["reason"] for row in rows.values())
    assert s["vol_ann"] == pytest.approx(max(s["vol_ann_model"], s["vol_ann_flat"]))
    assert s["gross"] <= 1.5 + 1e-6 and s["gross_before"] > 0 and s["horizon"] == 3
    assert {x["sector"] for x in body["risk_by_sector"]} == {"Mega-cap Tech", "Semiconductors"}
    assert "vol" in body["provenance"] and body["risk_check"]["backtest"]["book"] == pytest.approx(0.92)
    assert "nothing is sent to a broker" in body["note"]


def test_engine_book_risk_by_name_and_sector(tmp_path: Path, synthetic_market: None) -> None:
    api = _client(tmp_path)
    body = api.get("/api/engine/book?horizon=3").json()
    names = body["names"]
    assert set(names) == {"AAPL", "MSFT", "NVDA"} and body["not_modeled"] == {}
    assert sum(n["risk_share"] for n in names.values()) == pytest.approx(1.0)
    assert all(n["vol_ann"] > 0 for n in names.values())
    tech = body["by_sector"]["Mega-cap Tech"]
    assert tech["weight"] == pytest.approx(names["AAPL"]["weight"] + names["MSFT"]["weight"], rel=1e-5)
    assert tech["risk_share"] == pytest.approx(names["AAPL"]["risk_share"] + names["MSFT"]["risk_share"], rel=1e-5)
    assert body["sigma_ann"] == pytest.approx(body["sigma"] * (252 / 3) ** 0.5, rel=1e-4)   # sigma is rounded to 6 places
    assert api.get("/api/engine/book?horizon=4").status_code == 422


def test_engine_spec_choices(tmp_path: Path, synthetic_market: None) -> None:
    client = _client(tmp_path)
    spec = {"universe": {"mode": "sectors", "sectors": ["Semiconductors"], "include_held": False},
            "horizon": 10, "vol_model": "ewma", "corr_model": "sector_factor", "return_model": "zero",
            "constraints": {"kind": "long_only", "max_weight": 0.5}}
    body = client.post("/api/engine/decide", json=spec).json()
    rows = {row["symbol"]: row for row in body["rows"]}
    # held names outside the chosen universe are left as they are; the rest goes to semis
    assert {s for s, row in rows.items() if not row["frozen"]} <= {"NVDA", "AMD", "AVGO"}
    assert rows["AAPL"]["frozen"] and rows["AAPL"]["trade"] == 0
    assert rows["AAPL"]["reason"] == "kept as is: outside the chosen universe"
    assert sum(row["target"] for row in rows.values()) == pytest.approx(1.0, abs=1e-4)
    assert body["summary"]["horizon"] == 10 and "fully invested" in body["summary"]["binding"]
    assert "ewma" in body["provenance"]["vol"].lower()
    # mistakes come back as a 400 with the reason
    bad = client.post("/api/engine/decide", json={"constraints": {"kind": "long_only", "max_weight": 0.1}})
    assert bad.status_code == 400 and "fully invested needs 100%" in bad.json()["detail"]
    assert client.post("/api/engine/decide", json={"vol_model": "nope"}).status_code == 400
    assert client.post("/api/engine/decide", json={"horizon": 7}).status_code == 400
    assert client.post("/api/engine/decide", json={"gamma": -1}).status_code == 422


def test_engine_data_is_cached_until_refresh(tmp_path: Path, synthetic_market: None) -> None:
    market = FakeEngineMarket()
    client = _client(tmp_path, engine_data=EngineData(market))
    client.get("/api/engine/options")
    client.post("/api/engine/decide", json={})
    assert market.calls == 1
    assert client.post("/api/engine/refresh").json() == {"ok": True}
    client.get("/api/engine/options")
    assert market.calls == 2


def test_engine_unavailable_is_a_clear_503(tmp_path: Path, synthetic_market: None) -> None:
    client = _client(tmp_path, engine_data=EngineData(FakeEngineMarket(fail=True)))
    r = client.post("/api/engine/decide", json={})
    assert r.status_code == 503 and "credentials" in r.json()["detail"]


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


def test_engine_limits_check_the_live_book(tmp_path: Path, synthetic_market: None) -> None:
    from core.engine import limits

    asked = []

    def ratios(symbols: list[str]) -> dict[str, float]:
        asked.append(list(symbols))
        return {s: 0.30 for s in symbols if s != "NVDA"}          # Robinhood doesn't list NVDA here

    api = _client(tmp_path, engine_data=EngineData(FakeEngineMarket(), maintenance=ratios))
    body = api.get("/api/engine/limits").json()
    rows = {r["name"]: r for r in body["limits"]}
    assert list(rows) == list(limits.MEASURES) and body["horizon"] == 21    # the repo's file, in order
    gross = rows["gross"]
    assert 0 < gross["value"] < 1 and gross["status"] == "ok" and gross["room"] == pytest.approx(1.5 - gross["value"])
    cushion = rows["margin_cushion"]                                          # cash left over: no loan
    assert cushion["value"] == 1.0 and cushion["floor"] and "NVDA" in cushion["detail"]
    assert rows["largest_theme"]["detail"] in {"Mega-cap Platforms", "Compute & Data-center Chips"}
    assert rows["forecast_vol"]["value"] > 0 and rows["market_beta"]["status"] != "unmeasured"
    assert rows["drawdown"]["status"] == rows["expected_shortfall"]["status"] == "unmeasured"
    api.get("/api/engine/limits")                                             # ratios are kept for the day
    assert asked == [["AAPL", "MSFT", "NVDA"], ["NVDA"]]

    (tmp_path / "plain").mkdir()
    plain = _client(tmp_path / "plain")                                       # test data: no ratios at all
    row = next(r for r in plain.get("/api/engine/limits").json()["limits"] if r["name"] == "margin_cushion")
    assert row["status"] == "unmeasured" and "could not be read" in row["detail"]


def test_maintenance_ratios_read_robinhood_instruments() -> None:
    from core.broker import maintenance_ratios

    class Resp:
        def __init__(self, rows: list[dict]) -> None:
            self.rows = rows

        def raise_for_status(self) -> None: ...

        def json(self) -> dict:
            return {"results": self.rows}

    def get(url: str, params: dict, timeout: float) -> Resp:
        if params["symbol"] == "DOWN":
            raise requests.ConnectionError("offline")
        return Resp([{"symbol": params["symbol"], "maintenance_ratio": "0.4500"}] if params["symbol"] == "SNDK" else [])

    assert maintenance_ratios(["sndk", "GONE", "DOWN"], get=get) == {"SNDK": 0.45}


def test_book_risk_betas_and_earnings_window() -> None:
    from app.backend import engine as eng
    from core.engine import limits

    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2025-01-01", periods=300)
    spy = rng.normal(0, 0.01, len(idx))
    rets = pd.DataFrame({"SPY": spy, "HI": 2 * spy + rng.normal(0, 0.001, len(idx)), "NEW": np.nan}, index=idx)
    rets.loc[idx[-30:], "NEW"] = rng.normal(0, 0.01, 30)
    betas = limits.betas(rets, ["HI", "NEW", "GONE"])
    assert betas["HI"] == pytest.approx(2.0, abs=0.02) and set(betas) == {"HI"}   # NEW: under 60 days

    t = pd.Timestamp("2026-10-09")                     # a Friday; 3 sessions: Mon 12 .. Wed 14
    events = pd.DataFrame({"symbol": ["A", "B", "C", "D", "E"],
                           "report_date": ["2026-10-09", "2026-10-09", "2026-10-14", "2026-10-14", "2026-10-15"],
                           "timing": ["pm", "am", "am", "pm", "am"]})
    w = pd.Series({"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.1, "E": 0.1})
    hits = eng._earnings_in_window(events, list(w.index), t, 3, w)
    assert [h["symbol"] for h in hits] == ["A", "C"]  # after Friday's close, and before Wednesday's close
