"""Tests for core.engine.decisions: walk-forward accounting, costs, point-in-time, signal use."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from core import conventions as cv
from core.costs import CostModel
from core.engine import Engine, LongOnly, LongShort, MarketData, PortfolioSpec, Universe
from core.engine.backtest import realized_returns
from core.engine.decisions import compare, decision_backtest

N = 12


def _market(n_days: int = 700, edge: float = 0.0, spread: float = 5e-4, seed: int = 0, n: int = N) -> MarketData:
    """n names on one market factor; with edge > 0 each name's drift persists for ~300 sessions,
    so 12-1 momentum predicts the next weeks."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    mkt = rng.normal(0.0003, 0.008, n_days)
    drift = np.repeat(rng.normal(0, 1, (n_days // 300 + 1, n)), 300, axis=0)[:n_days] * edge
    frames, rows = [], []
    for i in range(n):
        sym, sd = f"S{i:02d}", 0.01 + 0.001 * i
        r = mkt + drift[:, i] + rng.normal(0, sd, n_days)
        close = 50 * np.cumprod(1 + r)
        open_ = np.r_[50.0, close[:-1]] * np.exp(rng.normal(0, 0.3 * sd, n_days))
        frames.append(pd.DataFrame({"symbol": sym, "date": dates, "open": open_,
                                    "high": np.maximum(open_, close) * (1 + abs(rng.normal(0, sd / 2, n_days))),
                                    "low": np.minimum(open_, close) * (1 - abs(rng.normal(0, sd / 2, n_days))),
                                    "close": close, "volume": 1_000_000}))
        rows.append({"symbol": sym, "name": sym, "sector": "AB"[i % 2], "asset_class": "stock"})
    costs = CostModel(pd.Series(spread, index=[f"S{i:02d}" for i in range(n)]), default_borrow=0.02)
    return MarketData(pd.concat(frames, ignore_index=True), pd.DataFrame(rows), None, costs)


UNIVERSE = Universe(asset_classes=("stock",), min_history=252)


@pytest.fixture(scope="module")
def market() -> MarketData:
    return _market()


def test_accounting_matches_a_hand_walk(market: MarketData) -> None:
    eng = Engine(market)
    spec = PortfolioSpec(universe=UNIVERSE, horizon=5, return_model="zero", constraints=LongOnly(max_weight=0.3))
    res = decision_backtest(eng, spec, baseline="equal_weight", start="2022-03-01")
    r = res.rows
    assert (r["names"] == N).all() and np.allclose(r["gross"], 1.0)
    # first window: from cash into 1/N of every name, paying the half-spread on the whole book
    t0 = r["t"].iloc[0]
    realized = realized_returns(eng, t0, 5)
    w = pd.Series(1 / N, index=realized.index)
    assert r["cost"].iloc[0] == pytest.approx(5e-4)
    assert r["net_return"].iloc[0] == pytest.approx(float(w @ realized) - 5e-4)
    # second window: only the drift is traded back to equal weight
    drifted = w * (1 + realized) / (1 + r["net_return"].iloc[0])
    assert r["turnover"].iloc[1] == pytest.approx(float((w - drifted).abs().sum()))
    assert r["cost"].iloc[1] == pytest.approx(5e-4 * r["turnover"].iloc[1])
    # consecutive decisions are H sessions apart, so the holding windows tile
    gaps = np.diff(np.searchsorted(market.sessions, r["t"].to_numpy()))
    assert (gaps == 5).all()
    s = res.summary()
    assert s["windows"] == len(r) and s["avg_gross"] == pytest.approx(1.0) and np.isfinite(s["sharpe"])


def test_shorts_pay_borrow_and_cash_earns(market: MarketData) -> None:
    spec = PortfolioSpec(universe=UNIVERSE, horizon=10, return_model="reversal",
                         constraints=LongShort(gross=1.5, net=(0.0, 0.0), max_weight=0.2), gamma=2.0)
    res = decision_backtest(Engine(market), spec, start="2022-03-01")
    r = res.rows
    assert np.allclose(r["net"], 0.0, atol=1e-6)
    assert np.allclose(r["cash_return"], 0.04 * 10 / cv.TRADING_DAYS)
    # every window pays the spread on what it trades plus borrow on 75% short at 2% a year
    assert np.allclose(r["cost"], 5e-4 * r["turnover"] + 0.02 * 10 / cv.TRADING_DAYS * (r["gross"] - r["net"]) / 2)
    assert compare(res, res)["diff_ann"] == 0.0
    better = decision_backtest(Engine(market), spec, start="2022-03-01")
    better.rows["net_return"] += 0.002 + np.random.default_rng(0).normal(0, 1e-4, len(better.rows))
    c = compare(better, res)
    assert c["diff_ann"] > 0 and c["p_a_better"] < 0.01 and compare(res, better)["p_a_better"] > 0.99


def test_never_peeks(market: MarketData) -> None:
    sessions = pd.DatetimeIndex(market.sessions)
    cut = sessions[560]
    later = market.bars.copy()
    future = later["date"] > cut
    rng = np.random.default_rng(4)
    for col in ("open", "high", "low", "close"):
        later.loc[future, col] = later.loc[future, col] * np.exp(rng.normal(0, 0.2, future.sum()))
    scrambled = MarketData(later, market.universe, None, market.costs)
    spec = PortfolioSpec(universe=UNIVERSE, horizon=5, return_model="momentum",
                         constraints=LongShort(gross=1.5, net=(0.0, 1.0), max_weight=0.3))
    a = decision_backtest(Engine(market), spec, start="2022-03-01").rows
    b = decision_backtest(Engine(scrambled), spec, start="2022-03-01").rows
    done = [sessions.get_loc(t) + cv.LAG + 5 <= 560 for t in a["t"]]
    pd.testing.assert_frame_equal(a[done].reset_index(drop=True), b[:sum(done)].reset_index(drop=True))


def test_momentum_earns_where_it_has_an_edge() -> None:
    m = _market(n_days=1100, edge=0.0015, seed=2, n=30)          # an IC needs 20+ names a day
    eng = Engine(m)
    spec = PortfolioSpec(universe=UNIVERSE, horizon=10, return_model="momentum",
                         constraints=LongShort(gross=1.5, net=(0.0, 0.0), max_weight=0.3))
    res = decision_backtest(eng, spec, start="2023-01-02")
    late = eng.decide(spec, as_of=m.sessions[-30])
    used = float(re.search(r"IC (-?[0-9.]+)", late.inputs.provenance["returns"]).group(1))
    assert used > 0.02                                             # the measured IC switched the signal on
    assert res.summary()["sharpe"] > 0.5


def test_a_decision_knows_the_book_only_up_to_its_own_close(market: MarketData) -> None:
    """Review finding: the book carried into a decision had drifted through the trade day,
    a session the decision cannot see. Its target must not move with that day's close."""
    m = _market(n_days=700, n=24, spread=2e-3)
    sessions = pd.DatetimeIndex(m.sessions)
    spec = PortfolioSpec(universe=UNIVERSE, horizon=5, return_model="momentum", return_params={"ic": 0.05},
                         constraints=LongShort(gross=1.5, net=(0.0, 1.0), max_weight=0.3))
    a = decision_backtest(Engine(m), spec, start="2022-03-01")
    k = 3
    t = a.rows["t"].iloc[k]
    trade_day = sessions[sessions.get_loc(t) + 1]
    bars = m.bars.copy()
    bars.loc[bars["date"] == trade_day, ["close", "high"]] *= 1.3
    b = decision_backtest(Engine(MarketData(bars, m.universe, None, m.costs)), spec, start="2022-03-01")
    decided = ["predicted", "gross", "net", "names"]           # functions of the target alone
    pd.testing.assert_series_equal(a.rows.loc[k, decided], b.rows.loc[k, decided], check_names=False)
    cols = a.weights.columns.union(b.weights.columns)
    np.testing.assert_allclose(a.weights.reindex(columns=cols, fill_value=0.0).loc[t],
                               b.weights.reindex(columns=cols, fill_value=0.0).loc[t], atol=1e-9)
    # the trade itself happens at that close, so what it costs does change
    assert a.rows.loc[k, "cost"] != pytest.approx(b.rows.loc[k, "cost"])


def test_borrow_overrides_are_charged(market: MarketData) -> None:
    """Review finding: the optimizer saw the spec's borrow rates, the backtest charged the defaults."""
    spec = PortfolioSpec(universe=UNIVERSE, horizon=10, return_model="zero",
                         constraints=LongShort(gross=1.0, net=(-1.0, -1.0), max_weight=0.2),
                         borrow={f"S{i:02d}": 0.40 for i in range(N)})
    r = decision_backtest(Engine(market), spec, start="2023-01-02").rows
    borrow = r["cost"] - 5e-4 * r["turnover"]
    np.testing.assert_allclose(borrow, 0.40 * 10 / cv.TRADING_DAYS * (r["gross"] - r["net"]) / 2)
