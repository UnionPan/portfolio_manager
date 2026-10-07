"""Tests for core.engine.backtest (risk accuracy) and the flat-correlation risk check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import conventions as cv
from core.costs import CostModel
from core.engine import Engine, LongShort, MarketData, PortfolioSpec, Universe
from core.engine.backtest import (
    ROW_COLUMNS,
    RiskBacktest,
    RiskCandidate,
    bias_interval,
    discretionary_books,
    random_books,
    realized_returns,
    risk_backtest,
    score_session,
)
from core.engine.optimize import flat_covariance

N_NAMES = 16
TRAILING = (RiskCandidate("trailing_sample", "trailing", "sample"),)


def _market(n_days: int = 700, seed: int = 0) -> MarketData:
    """Stationary returns from one market factor: a calibrated model should score bias ~ 1."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    mkt = rng.normal(0, 0.008, n_days)
    frames, rows = [], []
    for i in range(N_NAMES):
        sym, sd = f"S{i:02d}", 0.008 + 0.001 * i
        r = (0.5 + 0.1 * (i % 4)) * mkt + rng.normal(0, sd, n_days)
        close = 40 * np.cumprod(1 + r)
        open_ = np.r_[40.0, close[:-1]]
        frames.append(pd.DataFrame({"symbol": sym, "date": dates, "open": open_,
                                    "high": np.maximum(open_, close) * 1.002,
                                    "low": np.minimum(open_, close) * 0.998,
                                    "close": close, "volume": 1_000_000}))
        rows.append({"symbol": sym, "name": sym, "sector": "AB"[i % 2], "asset_class": "stock"})
    return MarketData(pd.concat(frames, ignore_index=True), pd.DataFrame(rows), None, CostModel())


@pytest.fixture(scope="module")
def market() -> MarketData:
    return _market()


def test_realized_returns_cover_the_holding_window(market: MarketData) -> None:
    eng = Engine(market)
    tr = market.total_returns
    k, h = 300, 3
    got = realized_returns(eng, market.sessions[k], h)
    # decided after the close of t, traded at the close of t+1, held to the close of t+1+H
    want = (1 + tr.iloc[k + 1 + cv.LAG: k + 1 + cv.LAG + h]).prod() - 1
    pd.testing.assert_series_equal(got, want)
    assert realized_returns(eng, market.sessions[-2], h).empty      # the window has not ended


def test_flat_covariance_keeps_vols_and_averages_correlations() -> None:
    sd = np.array([0.1, 0.2, 0.3])
    corr = np.array([[1, 0.8, 0.2], [0.8, 1, 0.5], [0.2, 0.5, 1]])
    cov = pd.DataFrame(corr * np.outer(sd, sd), index=list("abc"), columns=list("abc"))
    flat = flat_covariance(cov).to_numpy()
    assert np.allclose(np.diag(flat), sd ** 2)
    assert np.allclose(flat[0, 1] / (sd[0] * sd[1]), 0.5) and np.allclose(flat[1, 2] / (sd[1] * sd[2]), 0.5)
    # a hedge the model loves (long a, short b at 0.8 correlation) gets no such credit
    w = np.array([1.0, -0.5, 0.0])
    assert w @ flat @ w > w @ cov.to_numpy() @ w
    # negative average correlation is floored at zero
    neg = pd.DataFrame([[1.0, -0.6], [-0.6, 1.0]])
    assert flat_covariance(neg).to_numpy()[0, 1] == 0.0


def test_decision_reports_the_larger_of_model_and_flat_risk(market: MarketData) -> None:
    d = Engine(market).decide(PortfolioSpec(return_model="zero", universe=Universe(min_history=252),
                                            constraints=LongShort(gross=2.0, net=(1.0, 1.0), max_weight=0.3)))
    s = d.summary()
    assert d.variance_reported == max(d.variance, d.variance_flat)
    assert s["vol_ann"] == pytest.approx(max(s["vol_ann_model"], s["vol_ann_flat"]))
    assert s["vol_ann_flat"] > s["vol_ann_model"]      # minimum variance leans on hedges


def test_books_have_the_promised_shape() -> None:
    rng = np.random.default_rng(0)
    r = random_books(40, rng, 5)
    assert np.allclose(r.sum(1), 0) and np.allclose(np.abs(r).sum(1), 1)
    b = discretionary_books(40, rng, 5)
    assert ((b > 0).sum(1) == 20).all() and ((b < 0).sum(1) == 10).all()
    assert np.allclose(b.sum(1), 0.5) and np.allclose(np.abs(b).sum(1), 1.5)


def test_risk_backtest_is_calibrated_on_stationary_data(market: MarketData) -> None:
    res = risk_backtest(Engine(market), TRAILING, horizon=3, start="2022-01-03", step=3)
    rows = res.rows
    assert set(rows["portfolio"]) == {"gmv_long_only", "gmv_long_short", "equal_weight", "book", "random"}
    assert rows.groupby("t").size().eq(3 + 2 * 20).all()
    assert (rows["reported"] >= rows["predicted"]).all()
    s = res.summary().loc[(slice(None), "trailing_sample"), :].droplevel("candidate")
    # diversified books on a stationary market: realized matches predicted
    for p in ("equal_weight", "book", "random"):
        assert 0.7 < s.loc[p, "bias"] < 1.4, (p, s.loc[p, "bias"])
        assert s.loc[p, "bias_lo"] <= s.loc[p, "bias"] <= s.loc[p, "bias_hi"]


def test_risk_backtest_never_peeks(market: MarketData) -> None:
    sessions = pd.DatetimeIndex(market.sessions)
    cut = sessions[560]
    later = market.bars.copy()
    future = later["date"] > cut
    rng = np.random.default_rng(3)
    for col in ("open", "high", "low", "close"):
        later.loc[future, col] = later.loc[future, col] * np.exp(rng.normal(0, 0.2, future.sum()))
    scrambled = MarketData(later, market.universe, None, CostModel())
    kw = {"horizon": 5, "start": "2022-06-01", "step": 10}
    a = risk_backtest(Engine(market), TRAILING, **kw).rows
    b = risk_backtest(Engine(scrambled), TRAILING, **kw).rows
    a, b = a[a["t"] <= cut].reset_index(drop=True), b[b["t"] <= cut].reset_index(drop=True)
    # what was predicted at t uses nothing after t
    cols = ["t", "portfolio", "k", "predicted", "flat"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    # realized returns change only for windows that end after the cut
    ends = {t: sessions[sessions.get_loc(t) + cv.LAG + 5] for t in a["t"].unique()}
    done = a["t"].map(ends) <= cut
    assert done.any() and (~done).any()
    pd.testing.assert_series_equal(a.loc[done, "realized"], b.loc[done, "realized"])
    assert not np.allclose(a.loc[~done, "realized"], b.loc[~done, "realized"])


def test_compare_and_interval() -> None:
    dates = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(0)
    rows = []
    for t in dates:
        r = rng.normal(0, 0.01)
        rows += [(t, "low", "gmv_long_only", 0, 1e-4, 1e-4, r * 0.5), (t, "high", "gmv_long_only", 0, 1e-4, 1e-4, r)]
    res = RiskBacktest(3, pd.DataFrame(rows, columns=["t", "candidate", "portfolio", "k", "predicted", "flat",
                                                       "realized"]))
    assert res.compare("low", "high")["p_a_better"] < 0.01
    lo, hi = bias_interval(res.rows[res.rows["candidate"] == "high"])
    assert lo < 1 < hi


def test_a_later_halt_does_not_change_the_books_built_at_t(market: MarketData) -> None:
    """Review finding: names without a realized return were dropped before the books were built,
    so a halt after t changed them. A halted day now counts as flat."""
    sessions = pd.DatetimeIndex(market.sessions)
    t = sessions[450]
    kw = {"horizon": 5, "universe": Universe(asset_classes=("stock",), include_held=False, min_history=252)}
    a = pd.DataFrame(score_session(Engine(market), t, TRAILING, **kw), columns=ROW_COLUMNS)
    bars = market.bars.copy()
    halted = (bars["symbol"] == "S05") & bars["date"].isin(sessions[452:455])   # inside t's window
    bars.loc[halted, "volume"] = 0
    later = Engine(MarketData(bars, market.universe, None, CostModel()))
    b = pd.DataFrame(score_session(later, t, TRAILING, **kw), columns=ROW_COLUMNS)
    pd.testing.assert_frame_equal(a[["portfolio", "k", "names", "predicted", "flat"]],
                                  b[["portfolio", "k", "names", "predicted", "flat"]])
    # the halted days count as flat, and the first day after the halt carries the move since the
    # last trade, so a halt that ends inside the window loses nothing
    assert realized_returns(later, t, 5)["S05"] == pytest.approx(realized_returns(Engine(market), t, 5)["S05"])
