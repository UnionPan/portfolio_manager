"""Tests for core.backtest.

Covers the shared cost core (evaluate_weight_schedule), the cost model, and the
walk-forward harness — including a cross-module check that a constant zero-cost
schedule reproduces core.online's CRP wealth exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import online
from core.backtest import (
    BacktestResult,
    TransactionCostModel,
    evaluate_weight_schedule,
    markowitz_strategy,
    uniform_strategy,
    walk_forward,
)


@pytest.fixture
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    data = rng.multivariate_normal(
        mean=[0.0006, 0.0004, 0.0008],
        cov=np.diag([0.0001, 0.0002, 0.0003]),
        size=n,
    )
    return pd.DataFrame(data, columns=["A", "B", "C"],
                        index=pd.date_range("2023-01-02", periods=n, freq="B"))


# ---- Cost model ---- #


def test_trade_cost_scales_with_turnover() -> None:
    cm = TransactionCostModel(commission_bps=0, slippage_bps=10)
    w_old = np.array([0.5, 0.5, 0.0])
    w_new = np.array([0.0, 0.5, 0.5])
    # turnover = |0-0.5| + 0 + |0.5-0| = 1.0 → cost = 1.0 * 10bps = 0.001
    assert cm.trade_cost(w_old, w_new) == pytest.approx(0.001)


def test_borrow_cost_only_on_excess_gross() -> None:
    cm = TransactionCostModel(borrow_rate_annual=0.05)
    # gross 1.0 → no borrow
    assert cm.borrow_cost(np.array([0.6, 0.4]), 252) == pytest.approx(0.0)
    # gross 1.2 → 0.2 excess * 5%/252
    assert cm.borrow_cost(np.array([0.8, 0.4]), 252) == pytest.approx(0.2 * 0.05 / 252)


# ---- evaluate_weight_schedule ---- #


def test_constant_schedule_matches_crp_wealth(panel: pd.DataFrame) -> None:
    """A constant weight schedule with ZERO costs must reproduce online.run_crp
    wealth exactly. This is the cross-module sanity check tying the two together."""
    w = np.array([0.3, 0.3, 0.4])
    schedule = pd.DataFrame(
        np.tile(w, (len(panel), 1)), index=panel.index, columns=panel.columns
    )
    res = evaluate_weight_schedule(
        schedule, panel, cost_model=TransactionCostModel(0, 0)
    )
    crp = online.run_crp(panel, w)
    np.testing.assert_allclose(res.wealth.values, crp.wealth.values, rtol=1e-10)


def test_costs_reduce_wealth(panel: pd.DataFrame) -> None:
    """A schedule that churns every period must end poorer with costs than
    without."""
    rng = np.random.default_rng(0)
    raw = rng.dirichlet([1, 1, 1], size=len(panel))
    schedule = pd.DataFrame(raw, index=panel.index, columns=panel.columns)
    free = evaluate_weight_schedule(schedule, panel, TransactionCostModel(0, 0))
    costly = evaluate_weight_schedule(schedule, panel, TransactionCostModel(0, 20))
    assert costly.terminal_wealth < free.terminal_wealth
    assert costly.costs.sum() > 0


def test_zero_turnover_after_first_period_when_constant(panel: pd.DataFrame) -> None:
    """If we hold a constant target and the model drifts holdings, turnover after
    the first rebalance should be small (only drift-correction), not full churn."""
    w = np.array([1 / 3, 1 / 3, 1 / 3])
    schedule = pd.DataFrame(np.tile(w, (len(panel), 1)), index=panel.index, columns=panel.columns)
    res = evaluate_weight_schedule(schedule, panel, TransactionCostModel(0, 5))
    # First period turnover is 1.0 (from flat to target); later periods are just
    # the small drift correction back to equal-weight.
    assert res.turnover.iloc[0] == pytest.approx(1.0, abs=1e-9)
    assert res.turnover.iloc[1:].mean() < 0.05


def test_evaluate_returns_backtest_result(panel: pd.DataFrame) -> None:
    w = np.array([0.3, 0.3, 0.4])
    schedule = pd.DataFrame(np.tile(w, (len(panel), 1)), index=panel.index, columns=panel.columns)
    res = evaluate_weight_schedule(schedule, panel)
    assert isinstance(res, BacktestResult)
    summary = res.summary()
    assert "sharpe" in summary.index
    assert "avg_turnover" in summary.index


# ---- Walk-forward ---- #


def test_walk_forward_uniform_runs(panel: pd.DataFrame) -> None:
    res = walk_forward(panel, uniform_strategy(), lookback=100, rebalance_every=20)
    assert isinstance(res, BacktestResult)
    assert len(res.wealth) == len(panel) - 100
    # Uniform weights → each row sums to 1
    np.testing.assert_allclose(res.weights.sum(axis=1).values, 1.0, atol=1e-9)


def test_walk_forward_rejects_too_long_lookback(panel: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="lookback"):
        walk_forward(panel, uniform_strategy(), lookback=len(panel) + 10)


def test_walk_forward_no_lookahead(panel: pd.DataFrame) -> None:
    """The strategy must only ever see data strictly before the rebalance index.
    We assert this by having the strategy record the max index it observed and
    checking it never reaches into the held period."""
    seen_last_index = []

    def spy_strategy(window: pd.DataFrame) -> pd.Series:
        seen_last_index.append(window.index.max())
        n = window.shape[1]
        return pd.Series(1.0 / n, index=window.columns)

    lookback, rebalance = 100, 20
    walk_forward(panel, spy_strategy, lookback=lookback, rebalance_every=rebalance)
    # The first rebalance is at index `lookback`; the window it saw must end at
    # index lookback-1 (strictly before).
    first_rebalance_date = panel.index[lookback]
    assert seen_last_index[0] < first_rebalance_date


def test_walk_forward_markowitz_runs(panel: pd.DataFrame) -> None:
    strat = markowitz_strategy(method="max_sharpe", rf=0.0)
    res = walk_forward(panel, strat, lookback=120, rebalance_every=21,
                       cost_model=TransactionCostModel(0, 5))
    assert isinstance(res, BacktestResult)
    assert res.terminal_wealth > 0


def test_walk_forward_costs_hurt_high_turnover_more(panel: pd.DataFrame) -> None:
    """Daily rebalancing (rebalance_every=1) should be punished by costs more
    than monthly — the key real-world lesson about online/high-freq strategies."""
    strat = uniform_strategy()
    daily = walk_forward(panel, strat, lookback=100, rebalance_every=1,
                         cost_model=TransactionCostModel(0, 20))
    monthly = walk_forward(panel, strat, lookback=100, rebalance_every=21,
                           cost_model=TransactionCostModel(0, 20))
    assert daily.costs.sum() >= monthly.costs.sum()
