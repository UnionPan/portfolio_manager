"""Tests for core.black_litterman.

Closed-form properties we can assert without any market data:
- With no views, the posterior equals the equilibrium prior.
- Reverse optimization round-trips: the implied returns make the market
  weights mean-variance optimal, so optimizing on Π recovers w_mkt.
- A bullish view raises the posterior mean of its asset above equilibrium.
- Higher confidence pulls the posterior closer to the stated view.
- A relative view tilts the long leg up and the short leg down.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.black_litterman import (
    View,
    black_litterman,
    build_pq,
    implied_equilibrium_returns,
    implied_risk_aversion,
)

TICKERS = ["A", "B", "C"]


@pytest.fixture
def cov() -> pd.DataFrame:
    m = np.array([[0.040, 0.010, 0.000],
                  [0.010, 0.050, 0.010],
                  [0.000, 0.010, 0.060]])
    return pd.DataFrame(m, index=TICKERS, columns=TICKERS)


@pytest.fixture
def w_mkt() -> pd.Series:
    return pd.Series([0.5, 0.3, 0.2], index=TICKERS)


def test_no_views_returns_equilibrium(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    res = black_litterman(cov, w_mkt, views=[])
    assert np.allclose(res.posterior_mean.values, res.pi.values)
    assert np.allclose(res.posterior_cov.values, cov.values)


def test_equilibrium_recovers_market_weights(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    """Optimizing on Π must return w_mkt: w* = (1/δ) Σ⁻¹ Π = w_mkt."""
    delta = 2.5
    pi = implied_equilibrium_returns(cov, w_mkt, risk_aversion=delta)
    w_star = np.linalg.solve(cov.values, pi.values) / delta
    assert np.allclose(w_star, w_mkt.values, atol=1e-10)


def test_implied_risk_aversion() -> None:
    assert implied_risk_aversion(0.08, 0.16**2) == pytest.approx(0.08 / 0.0256)
    with pytest.raises(ValueError):
        implied_risk_aversion(0.08, 0.0)


def test_build_pq_absolute_and_relative() -> None:
    views = [
        View(assets=("A",), weights=(1.0,), view_return=0.12),
        View(assets=("A", "C"), weights=(1.0, -1.0), view_return=0.03),
    ]
    P, Q = build_pq(views, TICKERS)
    assert P.shape == (2, 3)
    assert list(P.iloc[0]) == [1.0, 0.0, 0.0]
    assert list(P.iloc[1]) == [1.0, 0.0, -1.0]
    assert list(Q) == [0.12, 0.03]


def test_bullish_view_raises_posterior(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    pi = implied_equilibrium_returns(cov, w_mkt)
    res = black_litterman(cov, w_mkt, [View(("A",), (1.0,), 0.20)])
    assert res.posterior_mean["A"] > pi["A"]


def test_confidence_monotonicity(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    view_ret = 0.20
    low = black_litterman(cov, w_mkt, [View(("A",), (1.0,), view_ret, confidence=0.1)])
    high = black_litterman(cov, w_mkt, [View(("A",), (1.0,), view_ret, confidence=0.9)])
    # Higher confidence ⇒ posterior closer to the stated view return.
    assert abs(high.posterior_mean["A"] - view_ret) < abs(low.posterior_mean["A"] - view_ret)


def test_relative_view_tilts_both_legs(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    pi = implied_equilibrium_returns(cov, w_mkt)
    # "A outperforms C by 8%" — A should rise vs equilibrium, C should fall.
    res = black_litterman(cov, w_mkt, [View(("A", "C"), (1.0, -1.0), 0.08)])
    assert res.posterior_mean["A"] > pi["A"]
    assert res.posterior_mean["C"] < pi["C"]


def test_rf_shifts_levels(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    base = black_litterman(cov, w_mkt, [], rf=0.0).posterior_mean
    shifted = black_litterman(cov, w_mkt, [], rf=0.03).posterior_mean
    assert np.allclose(shifted.values - base.values, 0.03)


def test_view_validation() -> None:
    with pytest.raises(ValueError):
        View(assets=("A", "B"), weights=(1.0,), view_return=0.1)  # length mismatch
    with pytest.raises(ValueError):
        View(assets=("A",), weights=(1.0,), view_return=0.1, confidence=1.5)  # bad conf


def test_unknown_ticker_in_view_raises(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    with pytest.raises(ValueError, match="not in universe"):
        black_litterman(cov, w_mkt, [View(("ZZZ",), (1.0,), 0.1)])


def test_posterior_feeds_optimizer(cov: pd.DataFrame, w_mkt: pd.Series) -> None:
    """End-to-end: BL posterior → PortfolioOptimizer.from_moments → weights."""
    from core.optimizer import PortfolioOptimizer

    res = black_litterman(cov, w_mkt, [View(("A",), (1.0,), 0.20)], rf=0.02)
    opt = PortfolioOptimizer.from_moments(res.posterior_mean, res.posterior_cov)
    w = opt.max_sharpe(rf=0.02)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    # The bullish-A view should give A a meaningful weight.
    assert w["A"] > 0
