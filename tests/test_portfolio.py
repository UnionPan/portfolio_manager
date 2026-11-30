"""Sanity tests for core.portfolio.

Run with: `pytest tests/test_portfolio.py -v`
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from core.portfolio import Portfolio, Position, options_path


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


def _short_puts(tmp_path: Path) -> Path:
    """A book with AAPL shares, a short AAPL put and a short NBIS put (NBIS not held as stock)."""
    csv = tmp_path / "positions.csv"
    pd.DataFrame({"ticker": ["AAPL"], "shares": [10], "cost_basis": [170.0], "cash": [5000.0],
                  "as_of": ["2026-11-30"]}).to_csv(csv, index=False)
    pd.DataFrame([{"underlying": "AAPL", "expiration": "2027-01-15", "strike": 180.0, "kind": "put", "quantity": -1,
                   "multiplier": 100, "mark": 4.0, "delta": -0.25, "price": 200.0},
                  {"underlying": "NBIS", "expiration": "2027-03-19", "strike": 65.0, "kind": "put", "quantity": -2,
                   "multiplier": 100, "mark": 8.75, "delta": -0.18, "price": 94.0}]).to_csv(options_path(csv), index=False)
    return csv


def test_options_count_as_the_stock_they_move_like(tmp_path: Path) -> None:
    """At the sync's prices each short put is a liability at its mark, and its delta exposure joins
    its underlying's weight (NBIS too, though no NBIS shares are held); CASH takes the rest."""
    p = Portfolio.from_csv(_short_puts(tmp_path))
    prices = {"AAPL": 200.0, "NBIS": 94.0}
    assert p.tickers == ["AAPL", "NBIS"]
    assert p.options_value(prices) == pytest.approx(-400.0 - 1750.0)
    mv = 2000.0 + 5000.0 - 2150.0
    assert p.market_value(prices) == pytest.approx(mv)
    w = p.weights(prices)
    aapl_put, nbis_put = 25 * 200.0, 36 * 94.0                      # long-stock dollars: delta x shares x price
    assert w["AAPL"] == pytest.approx((2000.0 + aapl_put) / mv)
    assert w["NBIS"] == pytest.approx(nbis_put / mv)
    assert w["CASH"] == pytest.approx((5000.0 - 2150.0 - aapl_put - nbis_put) / mv)
    assert w.sum() == pytest.approx(1.0)


def test_options_follow_their_underlying_between_syncs(tmp_path: Path) -> None:
    """A short put loses as its stock falls, by its delta, and is worth no less than zero."""
    p = Portfolio.from_csv(_short_puts(tmp_path))
    put = p.options[0]
    assert put.value(190.0) == pytest.approx(-100 * (4.0 + 0.25 * 10))            # 10 down: the put gains 2.50
    assert put.value(400.0) == 0.0                                                 # far up: worthless, not negative
    assert put.exposure(190.0) == pytest.approx(25 * 190.0)
    assert p.options_value({"AAPL": 190.0}) == pytest.approx(-650.0 - 1750.0)      # NBIS unpriced: the sync's price


def test_a_csv_without_options_has_none(tmp_path: Path) -> None:
    csv = tmp_path / "positions.csv"
    pd.DataFrame({"ticker": ["AAPL"], "shares": [10], "cost_basis": [170.0], "cash": [5000.0]}).to_csv(csv, index=False)
    p = Portfolio.from_csv(csv)
    assert p.options == [] and p.options_value({"AAPL": 200.0}) == 0.0
