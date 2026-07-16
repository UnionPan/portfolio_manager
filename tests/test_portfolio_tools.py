"""Tests for the portfolio agent tools (agents.tools.portfolio_tools).

The price/return data layer and `Portfolio.from_csv` are monkeypatched, so
these run offline against a synthetic 3-asset book. We check the compact output
shapes, that weights are well-formed, that the rebalance is analysis-only, and
that Black-Litterman views tilt the optimizer.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import agents.tools.portfolio_tools as pt
from core.portfolio import Portfolio, Position

TICKERS = ["AAPL", "MSFT", "NVDA"]


@pytest.fixture
def synthetic_market(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the data layer + Portfolio.from_csv with a deterministic book."""
    rng = np.random.default_rng(7)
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
        cash=5000.0,
        as_of=dt.date(2026, 5, 1),
    )
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))


@pytest.fixture
def toolbox(tmp_path: Path, synthetic_market: None):
    return pt.build_portfolio_toolbox("ignored.csv", tmp_path)


def _call(toolbox, name, args=None):
    return json.loads(toolbox.call(name, args or {}))


def test_toolbox_names(toolbox) -> None:
    assert set(toolbox.names) == {
        "load_portfolio", "risk_summary", "compute_efficient_frontier",
        "optimize_portfolio", "propose_rebalance", "stress_test",
        "factor_decomposition", "apply_views", "write_proposal_to_file",
    }


def test_load_portfolio(toolbox) -> None:
    out = _call(toolbox, "load_portfolio")
    assert out["n_positions"] == 3
    assert "CASH" in out["weights"]
    assert out["market_value"] > 0


def test_risk_summary(toolbox) -> None:
    out = _call(toolbox, "risk_summary", {"lookback_days": 365})
    for key in ("annualized_vol_pct", "sharpe", "max_drawdown_pct", "beta_to_spy"):
        assert key in out
    assert out["n_obs"] > 100


def test_optimize_weights_sum_to_one(toolbox) -> None:
    out = _call(toolbox, "optimize_portfolio", {"objective": "max_sharpe"})
    assert abs(sum(out["weights"].values()) - 1.0) < 1e-6
    assert "expected_return_pct" in out and "sharpe" in out


def test_optimize_respects_max_weight(toolbox) -> None:
    out = _call(toolbox, "optimize_portfolio",
                {"objective": "min_variance", "max_weight": 0.5})
    assert all(w <= 0.5 + 1e-6 for w in out["weights"].values())


def test_propose_rebalance_is_analysis_only(toolbox) -> None:
    out = _call(toolbox, "propose_rebalance", {"objective": "min_variance"})
    assert len(out["trades"]) == 3
    assert "turnover_pct" in out
    assert "No order" in out["note"]
    for tr in out["trades"]:
        assert tr["action"] in {"BUY", "SELL", "HOLD"}
        assert {"ticker", "current_weight", "target_weight", "delta_weight"} <= tr.keys()


def test_stress_test(toolbox) -> None:
    out = _call(toolbox, "stress_test", {"market_shock_pct": -10.0})
    assert "portfolio_beta" in out
    assert "estimated_dollar_impact" in out
    assert "-10" in out["scenario"]


def test_apply_views_tilts_toward_bullish_name(toolbox) -> None:
    out = _call(toolbox, "apply_views", {
        "views": [{"assets": ["NVDA"], "weights": [1.0], "view_return": 0.30, "confidence": 0.7}],
    })
    assert abs(sum(out["optimal_weights"].values()) - 1.0) < 1e-6
    # A strongly bullish absolute view on NVDA should tilt toward it.
    assert out["tilt_vs_current"]["NVDA"] > 0


def test_write_proposal(toolbox, tmp_path: Path) -> None:
    out = _call(toolbox, "write_proposal_to_file",
                {"filename": "rebalance May!!", "content": "# Plan\n"})
    assert out["status"] == "written"
    written = Path(out["path"])
    assert written.exists() and written.name == "rebalance-May.md"


def test_compute_efficient_frontier(toolbox) -> None:
    out = _call(toolbox, "compute_efficient_frontier", {"n_points": 4})
    assert out["n_points"] == 4
    assert len(out["frontier"]) == 4
    assert all("achieved_vol_pct" in p for p in out["frontier"])


@pytest.fixture
def short_history_market(monkeypatch: pytest.MonkeyPatch) -> None:
    """A book where one holding is a 10-day-old IPO and one has no data at all.

    Without column filtering, the row-wise dropna() alignment reduces the
    common sample to zero rows and the covariance estimator blows up.
    """
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-05-01", periods=260, freq="B")
    cols = ["AAPL", "MSFT", "NVDA", "SPY"]
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0006, 0.012, (260, 4)), axis=0),
        index=idx, columns=cols,
    )
    prices["NEWIPO"] = np.nan
    prices.loc[prices.index[-11:], "NEWIPO"] = 100 * np.cumprod(
        1 + rng.normal(0.0, 0.02, 11)
    )
    prices["NODATA"] = np.nan
    rets = prices.pct_change(fill_method=None).iloc[1:]

    def fake_get_prices(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return prices[[c for c in cols if c in prices.columns]]

    def fake_get_returns(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return rets[[c for c in cols if c in rets.columns]]

    monkeypatch.setattr(pt.data, "get_prices", fake_get_prices)
    monkeypatch.setattr(pt.data, "get_returns", fake_get_returns)

    port = Portfolio(
        positions=[
            Position("AAPL", 100, 150.0),
            Position("MSFT", 50, 300.0),
            Position("NVDA", 30, 400.0),
            Position("NEWIPO", 10, 100.0),
            Position("NODATA", 19, 15.0),
        ],
        cash=5000.0,
        as_of=dt.date(2026, 5, 1),
    )
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))


@pytest.fixture
def short_history_toolbox(tmp_path: Path, short_history_market: None):
    return pt.build_portfolio_toolbox("ignored.csv", tmp_path)


def test_frontier_survives_short_history_holdings(short_history_toolbox) -> None:
    out = _call(short_history_toolbox, "compute_efficient_frontier", {"n_points": 4})
    assert "error" not in out
    assert len(out["frontier"]) == 4
    tickers_in_weights = set(out["frontier"][0]["weights"])
    assert tickers_in_weights == {"AAPL", "MSFT", "NVDA"}
    assert set(out["excluded_tickers"]) == {"NEWIPO", "NODATA"}


def test_risk_summary_survives_short_history_holdings(short_history_toolbox) -> None:
    out = _call(short_history_toolbox, "risk_summary", {"lookback_days": 365})
    assert "error" not in out
    assert out["n_obs"] > 100
