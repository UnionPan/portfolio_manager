"""The Options tab endpoints (app.backend.options) on a bare FastAPI app with an injected Source:
synthetic bars and chains, no Robinhood, BigQuery or positions file."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.backend import options as options_tab
from core.options import chain as ch
from core.options import pricing as px
from core.options import smile as sm
from core.options import strategies as st

EXPIRIES = ("2020-01-24", "2020-01-31", "2020-03-20")      # quoted 2019-12-31: 24, 31 and 80 days out
LISTED = [*EXPIRIES, "2020-06-19"]                         # listed, with no quotes in the strike band
UNIVERSE = pd.DataFrame({"symbol": ["ABC", "QQQ", "SPY"], "name": ["Abc Corp", "Invesco QQQ", "SPDR S&P 500"],
                         "theme": ["Widgets", None, None]})

RESEARCH = {"symbols": ["SPY", "QQQ"], "strategies": [
    {"name": n, "static": {"sharpe": 0.1, "dd_vol": -2.0}, "gated": {"sharpe": 0.3, "dd_vol": -1.0},
     "win_rate": 0.7, "gated_by_shock": s.collects_premium} for n, s in st.LIBRARY.items()]}


class FakeSource(options_tab.Source):
    def __init__(self, market: tuple[pd.DataFrame, pd.DataFrame], chain_on: Any, *, live: bool = True,
                 research: dict[str, Any] | None = RESEARCH, held: pd.DataFrame | None = None) -> None:
        daily, self._implied = market
        young = daily[daily["symbol"] == "ABC"].tail(100).assign(symbol="NEW")       # too little history
        self._daily = pd.concat([daily, young], ignore_index=True)
        last = self._daily.groupby("symbol")["close"].last()
        self.chains = {s: chain_on(s, float(last[s]), sm.Smile(0.25, -0.3, 0.03), step=float(last[s]) / 200,
                                   expirations=EXPIRIES)
                       for s in ("SPY", "QQQ", "ABC", "NEW")}
        self.live, self.live_calls, self.listings, self._research = live, 0, 0, research
        self.fetched: list[list[str] | None] = []
        self.held = held if held is not None else pd.DataFrame()
        self.universe_frame: pd.DataFrame | Exception = UNIVERSE

    def daily(self, symbol: str) -> pd.DataFrame:
        return self._daily[self._daily["symbol"] == symbol]

    def implied(self) -> pd.DataFrame:
        return self._implied

    def client(self) -> Any:
        raise AssertionError("a test reached Robinhood")

    def listing(self, symbol: str) -> dict[str, Any]:
        self.listings += 1
        if not self.live:
            raise RuntimeError("no AWS login")
        if symbol not in self.chains:
            raise ch.NoChainError(f"Robinhood lists no options on {symbol}")
        return {"id": symbol, "expiration_dates": LISTED}

    def live_chain(self, symbol: str, listed: dict[str, Any], expiries: list[str] | None) -> pd.DataFrame:
        self.live_calls += 1
        self.fetched.append(expiries)
        chain = self.chains[symbol]
        wanted = expiries or ["2020-01-24", "2020-01-31"]              # the default: the two nearest a month
        return chain[chain["expiration"].isin(wanted)].reset_index(drop=True)

    def saved_chain(self, symbol: str) -> pd.DataFrame | None:
        return self.chains.get(symbol)

    def saved_symbols(self) -> list[str]:
        return sorted(self.chains)

    def universe(self) -> pd.DataFrame:
        if isinstance(self.universe_frame, Exception):
            raise self.universe_frame
        return self.universe_frame

    def positions(self) -> pd.DataFrame:
        return self.held

    def research(self) -> dict[str, Any] | None:
        return self._research


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _api(source: FakeSource, **kw: Any) -> TestClient:
    app = FastAPI()
    options_tab.register(app, options_tab.OptionsData(source, **kw))
    return TestClient(app)


@pytest.fixture
def make(options_market, chain_on):
    """make(**kw): a FakeSource on the synthetic market."""
    return lambda **kw: FakeSource(options_market, chain_on, **kw)


@pytest.fixture
def source(make) -> FakeSource:
    return make()


def test_symbols_are_the_defaults_the_saved_chains_and_the_universe(source) -> None:
    body = _api(source).get("/api/options/symbols").json()
    assert body["symbols"] == ["SPY", "QQQ", "ABC", "NEW"] and body["indexed"] == ["SPY", "QQQ"]
    assert body["universe"][0] == {"symbol": "ABC", "name": "Abc Corp", "theme": "Widgets"}
    assert body["universe"][1]["theme"] is None


def test_without_the_universe_the_symbols_still_load(source) -> None:
    source.universe_frame = RuntimeError("BigQuery down")
    body = _api(source).get("/api/options/symbols").json()
    assert body["universe"] == [] and body["symbols"][:2] == ["SPY", "QQQ"]


def test_screen_on_live_quotes_with_the_backtest_evidence(source) -> None:
    r = _api(source).get("/api/options/screen/spy")
    assert r.status_code == 200
    body = r.json()
    assert (body["symbol"], body["source"], body["live_error"], body["model"]) == ("SPY", "live", None, "har_iv")
    assert body["backtested"] is True and body["untested"] is None and body["backtest_days"] == [14, 45]
    assert body["expiration"] == "2020-01-31"                       # nearest a month out
    assert body["expirations"] == [{"date": "2020-01-24", "days": 24}, {"date": "2020-01-31", "days": 31},
                                   {"date": "2020-03-20", "days": 80}, {"date": "2020-06-19", "days": 171}]
    assert body["gate"] == {"symbols": ["SPY", "QQQ"], "strategies": 7, "sharpe_gain": pytest.approx([0.2, 0.2]),
                            "drawdown_cut": pytest.approx([0.5, 0.5])}
    ic = next(s for s in body["strategies"] if s["name"] == "iron_condor")
    assert ic["backtest"] == {"sharpe": 0.1, "sharpe_gated": 0.3, "dd_vol": -2.0, "dd_vol_gated": -1.0,
                              "win_rate": 0.7, "gated": True}
    assert ic["outlook"] == "range" and len(ic["profit_zones"]) == 1
    straddle = next(s for s in body["strategies"] if s["name"] == "long_straddle")
    assert straddle["max_profit"] is None                         # unbounded, as JSON allows
    assert straddle["profit_zones"][0][0] == 0 and straddle["profit_zones"][1][1] is None   # below, or above


def test_a_chosen_expiry_fetches_only_it_and_has_no_backtest_beyond_six_weeks(source) -> None:
    api = _api(source)
    body = api.get("/api/options/screen/SPY?expiration=2020-03-20").json()
    assert (body["expiration"], body["days"], body["source"]) == ("2020-03-20", 80, "live")
    assert body["backtested"] is False and body["untested"] == "expiry"
    assert all(s["backtest"] is None for s in body["strategies"])
    assert source.fetched == [["2020-03-20"]]


def test_picking_an_expiry_the_default_view_fetched_costs_nothing(source) -> None:
    api = _api(source)
    api.get("/api/options/screen/SPY")
    body = api.get("/api/options/screen/SPY?expiration=2020-01-24").json()
    assert (body["expiration"], body["backtested"]) == ("2020-01-24", True)
    assert source.fetched == [None] and source.listings == 1


def test_an_unlisted_or_malformed_expiry_or_ticker_is_a_422(source) -> None:
    api = _api(source)
    r = api.get("/api/options/screen/SPY?expiration=2020-02-07")
    assert r.status_code == 422 and "lists no 2020-02-07 expiry" in r.json()["detail"]
    r = api.get("/api/options/screen/SPY?expiration=soon")
    assert r.status_code == 422 and "not a date" in r.json()["detail"]
    r = api.get("/api/options/screen/A$B")
    assert r.status_code == 422 and "not a ticker" in r.json()["detail"]
    assert source.live_calls == 0


def test_the_lake_is_asked_before_robinhood(source) -> None:
    r = _api(source).get("/api/options/screen/XYZ")
    assert r.status_code == 422 and "no daily bars" in r.json()["detail"]
    assert source.listings == 0 and source.live_calls == 0


def test_a_symbol_without_listed_options_is_a_422(source) -> None:
    source.chains.pop("ABC")
    r = _api(source).get("/api/options/screen/ABC")
    assert r.status_code == 422 and "no options on ABC" in r.json()["detail"]


def test_a_single_stock_gets_no_index_evidence(source) -> None:
    asked: list[str] = []

    def champion(symbol: str) -> float:
        asked.append(symbol)
        return 0.3 ** 2 * 21 / 252

    api = _api(source, champion=champion)
    abc = api.get("/api/options/screen/ABC").json()
    assert abc["backtested"] is False and abc["untested"] == "symbol"
    assert all(s["backtest"] is None for s in abc["strategies"])
    assert abc["gate"]["symbols"] == ["SPY", "QQQ"]                          # index evidence, said to be
    assert abc["model"] == "champion"
    assert api.get("/api/options/screen/SPY").json()["model"] == "har_iv"     # its own HAR-IV, not the champion
    assert asked == ["ABC"]


def test_chains_are_cached_until_they_go_stale_or_are_dropped(source) -> None:
    clock = Clock()
    api = _api(source, clock=clock)
    api.get("/api/options/screen/SPY")
    clock.t = options_tab.CHAIN_SECONDS - 1
    api.get("/api/options/screen/SPY")
    assert source.live_calls == 1
    clock.t = options_tab.CHAIN_SECONDS + 1
    api.get("/api/options/screen/SPY")
    assert source.live_calls == 2
    assert api.post("/api/options/refresh").json() == {"ok": True}
    api.get("/api/options/screen/SPY")
    assert source.live_calls == 3 and source.listings == 3


def test_without_live_quotes_the_saved_snapshot_is_used_and_said_so(make) -> None:
    source = make(live=False)
    api = _api(source)
    body = api.get("/api/options/screen/QQQ").json()
    assert body["source"] == "snapshot 2019-12-31" and body["live_error"] == "RuntimeError: no AWS login"
    assert [e["date"] for e in body["expirations"]] == list(EXPIRIES)          # only what the snapshot holds
    assert api.get("/api/options/screen/QQQ?expiration=2020-03-20").json()["expiration"] == "2020-03-20"
    r = api.get("/api/options/screen/QQQ?expiration=2020-06-19")
    assert r.status_code == 503 and "holds only 2020-01-24, 2020-01-31, 2020-03-20" in r.json()["detail"]
    assert source.listings == 1                                   # the failure is cached like a listing


def test_no_quotes_at_all_is_a_503(make) -> None:
    source = make(live=False)
    source.chains.pop("ABC")
    r = _api(source).get("/api/options/screen/ABC")
    assert r.status_code == 503 and "no live chain for ABC and no saved snapshot" in r.json()["detail"]


def test_too_little_history_is_a_422(source) -> None:
    r = _api(source).get("/api/options/screen/NEW")
    assert r.status_code == 422 and "NEW" in r.json()["detail"]


def test_screen_without_research_has_no_evidence(make) -> None:
    body = _api(make(research=None)).get("/api/options/screen/SPY").json()
    assert body["backtested"] is False and all(s["backtest"] is None for s in body["strategies"])
    assert body["gate"] is None


def test_positions(make) -> None:
    held = pd.DataFrame([{"symbol": "QQQ", "expiration": "2027-03-19", "strike": 150.0, "kind": px.PUT,
                          "quantity": -1.0, "multiplier": 100.0, "average_price": 4.0, "mark": 3.0, "iv": 0.3,
                          "delta": -0.25},
                         {"symbol": "NEW", "expiration": "2027-03-19", "strike": 60.0, "kind": px.CALL,
                          "quantity": 1.0, "multiplier": 100.0, "average_price": 2.0, "mark": 2.5, "iv": 0.5,
                          "delta": 0.4}])
    body = _api(make(held=held)).get("/api/options/positions").json()
    put, call = body["positions"]
    assert put["pnl"] == 100.0 and put["assignment"] == 15000.0 and 0 <= put["p_itm"] <= 1
    assert call["p_itm"] is None and call["alarm"] is None        # NEW has too little history: listed anyway
    assert _api(make()).get("/api/options/positions").json()["positions"] == []


def test_research_is_served_or_404(make) -> None:
    assert _api(make()).get("/api/options/research").json() == RESEARCH
    r = _api(make(research=None)).get("/api/options/research")
    assert r.status_code == 404 and "just options-research" in r.json()["detail"]


def test_no_order_or_money_routes(source) -> None:
    app = FastAPI()
    options_tab.register(app, options_tab.OptionsData(source))
    paths = " ".join(r.path for r in app.routes).lower()
    for banned in ("order", "buy", "sell", "trade", "transfer", "withdraw", "deposit", "execute"):
        assert banned not in paths
