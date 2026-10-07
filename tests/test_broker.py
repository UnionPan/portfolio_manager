"""Tests for core.broker.

The robin_stocks library is mocked end-to-end so these tests run offline.
We verify:
    - holdings → DataFrame conversion preserves the right numbers
    - cash extraction picks the right field
    - positions.csv schema is what core.portfolio.from_csv expects
    - the read-only invariant: no order-placement methods exposed
"""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from core import broker as broker_mod
from core.broker import RobinhoodClient
from core.portfolio import Portfolio


@pytest.fixture
def fake_rh(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the lazy robin_stocks import with a MagicMock."""
    fake = MagicMock(name="robin_stocks.robinhood")
    monkeypatch.setattr(broker_mod, "_rh", fake)
    monkeypatch.setattr(broker_mod, "_import_rh", lambda: fake)
    # Avoid real login: pretend we have valid env + skip rh.login network call
    monkeypatch.setenv("RH_USERNAME", "test@example.com")
    monkeypatch.setenv("RH_PASSWORD", "hunter2")
    monkeypatch.delenv("RH_MFA_TOTP_SEED", raising=False)
    return fake


def _sample_holdings() -> dict:
    """Mirror of robin_stocks.build_holdings() output shape."""
    return {
        "AAPL": {
            "price": "200.00",
            "quantity": "10.0000",
            "average_buy_price": "170.50",
            "equity": "2000.00",
            "percent_change": "17.59",
            "equity_change": "295.00",
            "type": "stock",
            "name": "Apple",
            "id": "abc",
            "pe_ratio": "30.0",
            "percentage": "40.00",
        },
        "VTI": {
            "price": "260.00",
            "quantity": "25.0000",
            "average_buy_price": "235.00",
            "equity": "6500.00",
            "percent_change": "10.64",
            "equity_change": "625.00",
            "type": "stock",
            "name": "Vanguard Total Stock Market ETF",
            "id": "def",
            "pe_ratio": "22.0",
            "percentage": "60.00",
        },
    }


def test_get_holdings_returns_normalized_dataframe(fake_rh: MagicMock) -> None:
    fake_rh.build_holdings.return_value = _sample_holdings()
    client = RobinhoodClient()
    client._logged_in = True  # short-circuit login

    df = client.get_holdings()

    assert list(df.columns) == [
        "ticker", "shares", "cost_basis", "last_price", "market_value",
        "equity_pct", "unrealized_pnl", "unrealized_pnl_pct", "name",
    ]
    # Sorted descending by market_value
    assert df.iloc[0]["ticker"] == "VTI"
    assert df.iloc[1]["ticker"] == "AAPL"
    assert df.iloc[0]["shares"] == pytest.approx(25.0)
    assert df.iloc[1]["cost_basis"] == pytest.approx(170.50)
    # Unrealized pnl pct = equity_change / (shares * cost_basis) = 295 / 1705
    assert df.iloc[1]["unrealized_pnl_pct"] == pytest.approx(295 / 1705)


def test_get_holdings_empty_returns_empty_frame_not_error(fake_rh: MagicMock) -> None:
    fake_rh.build_holdings.return_value = {}
    client = RobinhoodClient()
    client._logged_in = True
    df = client.get_holdings()
    assert df.empty
    # Schema preserved even when empty (downstream code expects these columns)
    assert "ticker" in df.columns
    assert "cost_basis" in df.columns


def test_get_cash_prefers_cash_field(fake_rh: MagicMock) -> None:
    fake_rh.load_account_profile.return_value = {
        "cash": "5000.00",
        "portfolio_cash": "5000.00",
        "buying_power": "10000.00",  # higher, but we should NOT pick this
    }
    client = RobinhoodClient()
    client._logged_in = True
    assert client.get_cash() == pytest.approx(5000.0)


def test_refresh_positions_csv_roundtrips_through_portfolio(
    fake_rh: MagicMock, tmp_path: Path
) -> None:
    """The csv we write must be readable by core.portfolio.Portfolio.from_csv."""
    fake_rh.build_holdings.return_value = _sample_holdings()
    fake_rh.load_account_profile.return_value = {"cash": "1234.56"}
    client = RobinhoodClient()
    client._logged_in = True

    csv_path = tmp_path / "positions.csv"
    client.refresh_positions_csv(path=csv_path)

    portfolio = Portfolio.from_csv(csv_path)
    assert sorted(portfolio.tickers) == ["AAPL", "VTI"]
    assert portfolio.cash == pytest.approx(1234.56)
    # Cost basis preserved
    aapl = next(p for p in portfolio.positions if p.ticker == "AAPL")
    assert aapl.cost_basis == pytest.approx(170.50)
    assert aapl.shares == pytest.approx(10.0)


def test_totp_seed_path(monkeypatch: pytest.MonkeyPatch, fake_rh: MagicMock) -> None:
    """If RH_MFA_TOTP_SEED is set, we use pyotp instead of prompting."""
    monkeypatch.setenv("RH_MFA_TOTP_SEED", "JBSWY3DPEHPK3PXP")
    client = RobinhoodClient()
    code = client._mfa_code()
    assert code is not None
    assert code.isdigit()
    assert len(code) == 6


def test_no_order_or_money_methods_exposed() -> None:
    """Read-only invariant: the public surface must not include order placement
    or money-movement methods. If you add a method that starts with these
    prefixes, this test will scream — change your method name (or, if you
    really mean it, update this test, which is itself a deliberate act)."""
    forbidden_prefixes = ("order_", "place_", "deposit_", "withdraw_", "cancel_")
    public = [
        name
        for name, _ in inspect.getmembers(RobinhoodClient, predicate=inspect.isfunction)
        if not name.startswith("_")
    ]
    offenders = [m for m in public if m.startswith(forbidden_prefixes)]
    assert not offenders, f"order/money methods leaked into public API: {offenders}"


def test_login_requires_credentials(monkeypatch: pytest.MonkeyPatch, fake_rh: MagicMock) -> None:
    monkeypatch.delenv("RH_USERNAME", raising=False)
    monkeypatch.delenv("RH_PASSWORD", raising=False)
    client = RobinhoodClient()
    with pytest.raises(RuntimeError, match="RH_USERNAME"):
        client.login()


def test_login_omits_pickle_name_when_label_empty(
    fake_rh: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default behavior: no pickle_name kwarg, library uses ~/.tokens/robinhood.pickle.

    Regression test for the path-doubling bug where pickle_name was being
    passed the full file path, causing ~/.tokens/robinhood + /full/path + .pickle.
    """
    monkeypatch.delenv("RH_PICKLE_LABEL", raising=False)
    client = RobinhoodClient()
    client.login()
    _, kwargs = fake_rh.login.call_args
    assert "pickle_name" not in kwargs, (
        f"pickle_name leaked into login kwargs: {kwargs.get('pickle_name')!r}"
    )


def test_login_passes_pickle_label_when_provided(
    fake_rh: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If user sets a label (constructor arg or RH_PICKLE_LABEL), pass it through
    as a LABEL — not a path. Library prepends ~/.tokens/robinhood and appends .pickle."""
    monkeypatch.delenv("RH_PICKLE_LABEL", raising=False)
    client = RobinhoodClient(pickle_label="trading")
    client.login()
    _, kwargs = fake_rh.login.call_args
    assert kwargs.get("pickle_name") == "trading"


def test_pickle_label_falls_back_to_env(
    fake_rh: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RH_PICKLE_LABEL", "from_env")
    client = RobinhoodClient()
    assert client.pickle_label == "from_env"
    client.login()
    _, kwargs = fake_rh.login.call_args
    assert kwargs.get("pickle_name") == "from_env"


def _long_short_holdings() -> dict:
    """build_holdings() for a margin account with a short: robin_stocks reports the short with a
    negative quantity and no average price."""
    return {
        "AAPL": {"price": "200.00", "quantity": "100.0000", "average_buy_price": "170.00",
                 "equity": "20000.00", "equity_change": "3000.00", "percentage": "100.00", "name": "Apple"},
        "CRWD": {"price": "265.00", "quantity": "-10.0000", "average_buy_price": "0.0000",
                 "equity": "-2650.00", "equity_change": "-2650.00", "percentage": "-10.00",
                 "name": "CrowdStrike"},
    }


def test_positions_csv_value_matches_the_account_with_shorts(fake_rh: MagicMock, tmp_path: Path) -> None:
    """The account profile's cash leaves out the short-sale proceeds; the csv's cash is reconciled
    so that positions + cash equal the total equity Robinhood reports."""
    fake_rh.build_holdings.return_value = _long_short_holdings()
    fake_rh.load_account_profile.return_value = {"cash": "-5000.00"}       # proceeds of 2,568.20 missing
    true_cash = -5000.00 + 2568.20
    equity = 100 * 200.0 - 10 * 265.0 + true_cash
    fake_rh.load_portfolio_profile.return_value = {"equity": f"{equity:.2f}", "extended_hours_equity": None}
    client = RobinhoodClient()
    client._logged_in = True

    csv_path = tmp_path / "positions.csv"
    client.refresh_positions_csv(path=csv_path)
    portfolio = Portfolio.from_csv(csv_path)
    assert portfolio.cash == pytest.approx(true_cash)
    assert portfolio.market_value({"AAPL": 200.0, "CRWD": 265.0}) == pytest.approx(equity)
    # the short's cost is unknown, not $0: no fake loss of its whole value
    crwd = next(p for p in portfolio.positions if p.ticker == "CRWD")
    assert crwd.shares == -10.0 and np.isnan(crwd.cost_basis)
    pnl = portfolio.unrealized_pnl({"AAPL": 200.0, "CRWD": 265.0})
    assert pnl["AAPL"] == pytest.approx(3000.0) and np.isnan(pnl["CRWD"])


def test_total_equity_prefers_the_newer_extended_hours_figure(fake_rh: MagicMock) -> None:
    fake_rh.load_portfolio_profile.return_value = {"equity": "1000.00", "extended_hours_equity": "1010.00"}
    client = RobinhoodClient()
    client._logged_in = True
    assert client.get_total_equity() == pytest.approx(1010.0)
    fake_rh.load_portfolio_profile.return_value = {}
    assert client.get_total_equity() is None
