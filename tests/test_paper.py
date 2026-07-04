"""Tests for the paper-trading engine (core.paper).

Synthetic prices, fully offline. The headline test is reconciliation: the paper
equity curve must equal `initial_capital * evaluate_weight_schedule(schedule,
returns, cost_model).wealth` — i.e. paper P&L is the backtester's accounting in
dollars, never a divergent second implementation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.backtest import evaluate_weight_schedule
from core.paper import PaperLedger, PaperTrade, build_schedule, evaluate_ledger


@pytest.fixture
def prices() -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=60, freq="B")
    rng = np.random.default_rng(0)
    data = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, (60, 3)), axis=0)
    return pd.DataFrame(data, index=idx, columns=["A", "B", "C"])


# ---- ledger mechanics ----------------------------------------------- #


def test_record_normalizes_and_orders() -> None:
    led = PaperLedger()
    led.record("2025-01-02", {"a": 0.6, "b": 0.4})
    assert led.trades[0].weights == {"A": 0.6, "B": 0.4}
    assert led.tickers == ["A", "B"]


def test_record_rejects_out_of_order_dates() -> None:
    led = PaperLedger()
    led.record("2025-02-01", {"A": 1.0})
    with pytest.raises(ValueError, match="append-only"):
        led.record("2025-01-15", {"A": 1.0})


def test_trade_validation() -> None:
    with pytest.raises(ValueError):
        PaperTrade(date="2025-01-01", weights={})  # empty weights


def test_tickers_union_across_trades() -> None:
    led = PaperLedger()
    led.record("2025-01-02", {"A": 1.0})
    led.record("2025-01-03", {"B": 0.5, "C": 0.5})
    assert led.tickers == ["A", "B", "C"]


# ---- schedule construction ------------------------------------------ #


def test_build_schedule_flat_before_first_trade(prices: pd.DataFrame) -> None:
    led = PaperLedger()
    led.record("2025-01-15", {"A": 1.0})
    sched = build_schedule(led, prices.index)
    # Everything strictly before the first rebalance is cash (zero weights).
    assert sched.loc[: "2025-01-14"].abs().sum().sum() == 0.0
    assert sched.loc["2025-01-16", "A"] == 1.0


def test_build_schedule_steps_between_trades(prices: pd.DataFrame) -> None:
    led = PaperLedger()
    led.record("2025-01-01", {"A": 0.5, "B": 0.5})
    led.record("2025-02-03", {"A": 1.0})
    sched = build_schedule(led, prices.index)
    assert sched.loc["2025-01-10", "A"] == 0.5  # first regime
    assert sched.loc["2025-02-10", "A"] == 1.0  # second regime
    assert sched.loc["2025-02-10", "B"] == 0.0


# ---- the reconciliation guarantee ----------------------------------- #


def test_equity_reconciles_with_backtester(prices: pd.DataFrame) -> None:
    led = PaperLedger(initial_capital=100_000, slippage_bps=5.0)
    led.record("2025-01-01", {"A": 0.5, "B": 0.5})
    led.record("2025-02-03", {"A": 0.34, "B": 0.33, "C": 0.33})

    res = evaluate_ledger(led, prices)
    returns = prices.pct_change().dropna()
    sched = build_schedule(led, returns.index)
    bt = evaluate_weight_schedule(sched, returns, cost_model=led.cost_model())
    assert np.allclose(res.equity_curve.values, 100_000 * bt.wealth.values)
    assert res.current_weights == {"A": 0.34, "B": 0.33, "C": 0.33}


def test_higher_costs_lower_terminal_value(prices: pd.DataFrame) -> None:
    def terminal(slippage: float) -> float:
        led = PaperLedger(initial_capital=100_000, slippage_bps=slippage)
        # Alternate targets so there's real turnover to charge.
        led.record("2025-01-01", {"A": 1.0})
        led.record("2025-01-20", {"B": 1.0})
        led.record("2025-02-10", {"A": 1.0})
        return evaluate_ledger(led, prices).current_value

    assert terminal(50.0) < terminal(0.0)


def test_missing_prices_raises(prices: pd.DataFrame) -> None:
    led = PaperLedger()
    led.record("2025-01-02", {"A": 0.5, "ZZZZ": 0.5})
    with pytest.raises(ValueError, match="missing ledger tickers"):
        evaluate_ledger(led, prices)


# ---- persistence ---------------------------------------------------- #


def test_save_load_roundtrip(prices: pd.DataFrame, tmp_path: Path) -> None:
    led = PaperLedger(initial_capital=50_000, slippage_bps=3.0, borrow_rate_annual=0.05)
    led.record("2025-01-02", {"A": 0.5, "B": 0.5}, note="initial")
    path = tmp_path / "ledger.json"
    led.save(path)

    loaded = PaperLedger.load(path)
    assert loaded.initial_capital == 50_000
    assert loaded.borrow_rate_annual == 0.05
    assert [t.weights for t in loaded.trades] == [{"A": 0.5, "B": 0.5}]
    assert loaded.trades[0].note == "initial"
    # And it evaluates identically to the original.
    assert np.allclose(
        evaluate_ledger(led, prices).equity_curve.values,
        evaluate_ledger(loaded, prices).equity_curve.values,
    )


def test_summary_reports_total_return(prices: pd.DataFrame) -> None:
    led = PaperLedger(initial_capital=100_000)
    led.record("2025-01-01", {"A": 0.5, "B": 0.5})
    s = evaluate_ledger(led, prices).summary()
    assert "total_return_pct" in s and "current_value" in s
    assert s["initial_capital"] == 100_000
