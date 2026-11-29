"""Sanity tests for core.portfolio.

Run with: `pytest tests/test_portfolio.py -v`
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from core.portfolio import Portfolio, Position


def test_position_normalizes_ticker() -> None:
    p = Position(ticker="  aapl  ", shares=10, cost_basis=150.0)
    assert p.ticker == "AAPL"


def test_position_rejects_zero_shares() -> None:
    with pytest.raises(ValueError):
        Position(ticker="AAPL", shares=0, cost_basis=150.0)


def test_position_allows_short() -> None:
    # Brokers report shorts as negative share counts (cost basis may be 0).
    p = Position(ticker="AAPL", shares=-5.0, cost_basis=0.0)
    assert p.shares == -5.0


def test_weights_with_short_position() -> None:
    portfolio = Portfolio(
        positions=[
            Position("VTI", 20, 200.0),
            Position("AAPL", -5, 0.0),
        ],
        cash=1000.0,
    )
    prices = {"VTI": 250.0, "AAPL": 200.0}  # MV = 5000 - 1000 + 1000 = 5000
    w = portfolio.weights(prices)
    assert w.sum() == pytest.approx(1.0)
    assert w["AAPL"] == pytest.approx(-1000 / 5000)


def test_book_value() -> None:
    p = Position(ticker="AAPL", shares=10, cost_basis=150.0)
    assert p.book_value == pytest.approx(1500.0)


def test_portfolio_weights_sum_to_one() -> None:
    portfolio = Portfolio(
        positions=[
            Position("AAPL", 10, 100.0),
            Position("VTI", 20, 200.0),
        ],
        cash=1000.0,
    )
    prices = {"AAPL": 200.0, "VTI": 250.0}  # MV = 2000 + 5000 + 1000 = 8000
    w = portfolio.weights(prices)
    assert w.sum() == pytest.approx(1.0)
    assert w["AAPL"] == pytest.approx(2000 / 8000)
    assert w["VTI"] == pytest.approx(5000 / 8000)
    assert w["CASH"] == pytest.approx(1000 / 8000)


def test_unrealized_pnl() -> None:
    portfolio = Portfolio(positions=[Position("AAPL", 10, 100.0)])
    prices = {"AAPL": 150.0}
    pnl = portfolio.unrealized_pnl(prices)
    assert pnl["AAPL"] == pytest.approx(500.0)


def test_from_csv_round_trip(tmp_path: Path) -> None:
    csv = tmp_path / "positions.csv"
    pd.DataFrame(
        {
            "ticker": ["AAPL", "VTI"],
            "shares": [10, 25],
            "cost_basis": [170.50, 235.00],
            "acquired": ["2024-01-15", "2024-03-02"],
            "cash": [5000.0, None],
            "as_of": ["2026-05-18", None],
        }
    ).to_csv(csv, index=False)

    p = Portfolio.from_csv(csv)
    assert p.tickers == ["AAPL", "VTI"]
    assert p.cash == pytest.approx(5000.0)
    assert p.as_of == date(2026, 5, 18)
    assert p.positions[0].acquired == date(2024, 1, 15)


def test_from_csv_skips_rows_with_zero_shares(tmp_path: Path) -> None:
    csv = tmp_path / "positions.csv"
    pd.DataFrame({"ticker": ["AAPL", "nvda", "VTI"], "shares": [10, 0, 25], "cost_basis": [170.5, 0.0, 235.0],
                  "cash": [5000.0, None, None]}).to_csv(csv, index=False)
    p = Portfolio.from_csv(csv)
    assert p.tickers == ["AAPL", "VTI"] and p.cash == pytest.approx(5000.0)
    with pytest.raises(ValueError, match="non-zero"):
        Position("NVDA", 0.0, 1.0)                    # a position itself still can't be empty


def test_options_value_counts_in_the_account_value_held_fixed_like_cash(tmp_path: Path) -> None:
    """Short options are a liability at their marks: in the account value, and in the CASH weight
    (held at a fixed dollar amount, not modeled as positions)."""
    csv = tmp_path / "positions.csv"
    pd.DataFrame({"ticker": ["AAPL", "VTI"], "shares": [10, 20], "cost_basis": [170.0, 230.0],
                  "cash": [5000.0, None], "options_value": [-1500.0, None], "as_of": ["2026-11-29", None]}).to_csv(csv, index=False)
    p = Portfolio.from_csv(csv)
    prices = {"AAPL": 200.0, "VTI": 250.0}                   # 2,000 + 5,000 of shares
    assert p.options_value == pytest.approx(-1500.0) and p.cash == pytest.approx(5000.0)
    assert p.market_value(prices) == pytest.approx(7000.0 + 5000.0 - 1500.0)
    w = p.weights(prices)
    assert w["CASH"] == pytest.approx(3500.0 / 10_500.0)
    assert w.sum() == pytest.approx(1.0)


def test_a_csv_without_options_has_none(tmp_path: Path) -> None:
    csv = tmp_path / "positions.csv"
    pd.DataFrame({"ticker": ["AAPL"], "shares": [10], "cost_basis": [170.0], "cash": [5000.0]}).to_csv(csv, index=False)
    assert Portfolio.from_csv(csv).options_value == 0.0
