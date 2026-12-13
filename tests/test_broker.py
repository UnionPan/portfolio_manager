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
from core.broker import RobinhoodClient, RobinhoodSessionError, fifo_average_price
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


def test_get_holdings_leaves_out_positions_closed_to_zero_shares(fake_rh: MagicMock) -> None:
    closed = {**_sample_holdings()["AAPL"], "quantity": "0.00000000", "average_buy_price": "0.0000",
              "equity": "0.00", "name": "Closed Co"}
    fake_rh.build_holdings.return_value = {**_sample_holdings(), "NVDA": closed}
    client = RobinhoodClient()
    client._logged_in = True
    assert client.get_holdings()["ticker"].tolist() == ["VTI", "AAPL"]
    fake_rh.build_holdings.return_value = {"NVDA": closed}
    assert client.get_holdings().empty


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
                 "equity": "20000.00", "equity_change": "3000.00", "percentage": "100.00", "name": "Apple",
                 "id": "aapl-id"},
        "CRWD": {"price": "265.00", "quantity": "-10.0000", "average_buy_price": "0.0000",
                 "equity": "-2650.00", "equity_change": "-2650.00", "percentage": "-10.00",
                 "name": "CrowdStrike", "id": "crwd-id"},
    }


def _order(when: str, side: str, qty: float, price: float, instrument_id: str = "crwd-id",
           state: str = "filled") -> dict:
    """A filled order as robin_stocks' get_all_stock_orders() returns it (strings, executions)."""
    return {"instrument_id": instrument_id, "side": side, "state": state, "quantity": f"{qty:.8f}",
            "cumulative_quantity": f"{qty:.8f}", "average_price": f"{price:.8f}", "created_at": when,
            "last_transaction_at": when,
            "executions": [{"price": f"{price:.8f}", "quantity": f"{qty:.8f}", "timestamp": when}]}


def _crwd_orders() -> list[dict]:
    """CRWD's real history up to 2026-10-07 (newest first, as the API lists it): a closed long,
    then a short built in three sells and half covered. Robinhood showed an average of $256.82."""
    return [
        _order("2026-10-07T19:12:07Z", "buy", 5, 264.75),
        _order("2026-10-07T14:33:03Z", "buy", 5, 269.77),
        _order("2026-10-02T14:13:40Z", "sell_short", 5, 270.70),
        _order("2026-09-17T13:57:19Z", "sell_short", 10, 242.9359),
        _order("2026-09-14T15:54:43Z", "sell_short", 5, 237.19),
        _order("2026-09-14T14:52:26Z", "sell", 10, 235.00),
        _order("2026-09-08T15:48:52Z", "buy", 10, 209.30),
        _order("2026-09-01T10:00:00Z", "buy", 3, 216.00, state="cancelled") | {"cumulative_quantity": "0.00000000"},
        _order("2026-08-31T09:00:00Z", "buy", 2, 999.0, instrument_id="other-id"),
    ]


def test_positions_csv_value_matches_the_account_with_shorts(fake_rh: MagicMock, tmp_path: Path) -> None:
    """The account profile's cash leaves out the short-sale proceeds; the csv's cash is reconciled
    so that positions + cash equal the total equity Robinhood reports."""
    fake_rh.build_holdings.return_value = _long_short_holdings()
    fake_rh.load_account_profile.return_value = {"cash": "-5000.00"}       # proceeds of 2,568.20 missing
    true_cash = -5000.00 + 2568.20
    equity = 100 * 200.0 - 10 * 265.0 + true_cash
    fake_rh.load_portfolio_profile.return_value = {"equity": f"{equity:.2f}", "extended_hours_equity": None,
                                                   "market_value": f"{equity - true_cash:.2f}"}   # net of the short
    fake_rh.get_all_stock_orders.return_value = []  # no history to rebuild the short's price from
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


def test_short_cost_basis_is_rebuilt_from_the_orders_first_in_first_out(fake_rh: MagicMock, tmp_path: Path) -> None:
    """robin_stocks reports a short's average price as 0; the order history gives it. Covering
    closes the oldest lots first, so the open half of the short is the later, pricier sells."""
    fake_rh.build_holdings.return_value = _long_short_holdings()
    fake_rh.get_all_stock_orders.return_value = _crwd_orders()
    client = RobinhoodClient()
    client._logged_in = True

    df = client.get_holdings().set_index("ticker")
    cost = (5 * 242.9359 + 5 * 270.70) / 10
    assert cost == pytest.approx(256.82, abs=0.005)
    assert df.loc["CRWD", "cost_basis"] == pytest.approx(cost)
    assert df.loc["CRWD", "unrealized_pnl"] == pytest.approx(-10 * (265.0 - cost))   # price rose: a loss
    assert df.loc["CRWD", "unrealized_pnl_pct"] == pytest.approx(-(265.0 - cost) / cost)
    assert df.loc["AAPL", "unrealized_pnl"] == pytest.approx(3000.0)
    fake_rh.get_all_stock_orders.assert_called_once()

    client.refresh_positions_csv(path=tmp_path / "positions.csv")
    crwd = next(p for p in Portfolio.from_csv(tmp_path / "positions.csv").positions if p.ticker == "CRWD")
    assert crwd.cost_basis == pytest.approx(cost, abs=0.01)


def test_short_cost_basis_stays_unknown_when_the_orders_do_not_add_up(fake_rh: MagicMock) -> None:
    """Shares the orders can't account for (a transfer, a split) leave the cost unknown, not wrong."""
    fake_rh.build_holdings.return_value = _long_short_holdings()
    fake_rh.get_all_stock_orders.return_value = _crwd_orders()[1:]   # the last cover is missing: -15
    client = RobinhoodClient()
    client._logged_in = True
    df = client.get_holdings().set_index("ticker")
    assert np.isnan(df.loc["CRWD", "cost_basis"]) and np.isnan(df.loc["CRWD", "unrealized_pnl"])


def test_holdings_with_known_prices_do_not_read_the_order_history(fake_rh: MagicMock) -> None:
    fake_rh.build_holdings.return_value = _sample_holdings()
    client = RobinhoodClient()
    client._logged_in = True
    client.get_holdings()
    fake_rh.get_all_stock_orders.assert_not_called()


def test_fifo_average_price() -> None:
    assert fifo_average_price([(10, 100.0), (10, 110.0)], 20) == pytest.approx(105.0)
    assert fifo_average_price([(10, 100.0), (10, 110.0), (-10, 120.0)], 10) == pytest.approx(110.0)
    # one order through zero: the long closes, the rest opens a short at that order's price
    assert fifo_average_price([(5, 100.0), (-8, 90.0)], -3) == pytest.approx(90.0)
    # fractional shares with float noise
    assert fifo_average_price([(0.1, 50.0), (0.2, 50.0), (-0.3, 55.0), (-1, 60.0)], -1) == pytest.approx(60.0)
    assert np.isnan(fifo_average_price([(10, 100.0)], -10))
    assert np.isnan(fifo_average_price([], -10))


def test_cash_does_not_move_with_after_hours_prices(fake_rh: MagicMock, tmp_path: Path) -> None:
    """After the close: the profile's regular figures are at the 4:00 prices, the extended ones at
    after-hours prices, and robin_stocks prices the holdings after hours. Cash is the same in both
    of Robinhood's snapshots; the old reconciliation mixed one's total with the other's prices and
    put the after-hours move into cash (2026-10-14: $1,369 too much)."""
    fake_rh.build_holdings.return_value = _sample_holdings()      # priced after hours
    true_cash = -3000.0
    regular_mv, after_hours_mv = 26_000.0, 25_000.0                # positions fell 1,000 after hours
    fake_rh.load_portfolio_profile.return_value = {
        "equity": f"{regular_mv + true_cash:.2f}", "market_value": f"{regular_mv:.2f}",
        "extended_hours_equity": f"{after_hours_mv + true_cash:.2f}",
        "extended_hours_market_value": f"{after_hours_mv:.2f}"}
    client = RobinhoodClient()
    client._logged_in = True
    assert client.reconciled_cash() == pytest.approx(true_cash)
    client.refresh_positions_csv(path=tmp_path / "positions.csv")
    assert Portfolio.from_csv(tmp_path / "positions.csv").cash == pytest.approx(true_cash)


def test_cash_counts_a_sale_made_after_the_close(fake_rh: MagicMock, tmp_path: Path) -> None:
    """The profile's regular snapshot stays at the close; a sale after hours is only in the
    extended one. The holdings no longer have the shares, so the cash has to hold the proceeds
    (2026-11-29: the regular snapshot left $11,856 out, and the account value with it)."""
    fake_rh.build_holdings.return_value = _sample_holdings()      # after the sale: 2,000 + 6,500
    cash_at_close, proceeds = 12_000.0, 11_000.0
    mv_at_close, mv_now = 8_500.0 + proceeds, 8_500.0
    fake_rh.load_portfolio_profile.return_value = {
        "equity": f"{mv_at_close + cash_at_close:.2f}", "market_value": f"{mv_at_close:.2f}",
        "extended_hours_equity": f"{mv_now + cash_at_close + proceeds:.2f}",
        "extended_hours_market_value": f"{mv_now:.2f}"}
    client = RobinhoodClient()
    client._logged_in = True
    assert client.reconciled_cash() == pytest.approx(cash_at_close + proceeds)
    client.refresh_positions_csv(path=tmp_path / "positions.csv")
    assert Portfolio.from_csv(tmp_path / "positions.csv").cash == pytest.approx(cash_at_close + proceeds)


def test_cash_counts_a_trade_in_the_session_when_last_nights_snapshot_lingers(fake_rh: MagicMock) -> None:
    """If Robinhood left last night's extended snapshot filled in while the market is open, a
    purchase today is only in the live regular one; that is the one matching the holdings."""
    fake_rh.build_holdings.return_value = _sample_holdings()      # after buying 6,500 of VTI today
    cash_now, bought = 1_000.0, 6_500.0
    fake_rh.load_portfolio_profile.return_value = {
        "equity": f"{8_500.0 + cash_now:.2f}", "market_value": "8500.00",
        "extended_hours_equity": f"{2_000.0 + cash_now + bought:.2f}",   # last night: AAPL only, more cash
        "extended_hours_market_value": "2000.00"}
    client = RobinhoodClient()
    client._logged_in = True
    assert client.reconciled_cash() == pytest.approx(cash_now)


def _option(symbol: str, side: str, quantity: str, option_id: str) -> dict:
    return {"chain_symbol": symbol, "type": side, "quantity": quantity, "option_id": option_id,
            "trade_value_multiplier": "100.0000", "expiration_date": "2027-03-19"}


def test_refresh_saves_each_open_option_next_to_the_positions(fake_rh: MagicMock, tmp_path: Path) -> None:
    """Each contract with its signed quantity, mark, delta, strike and the underlying's price, from
    the holdings' account only; a closed one is skipped. Cash is still the snapshot's
    (2026-11-30: three short puts that move like $3,800 of stock)."""
    fake_rh.build_holdings.return_value = _sample_holdings()
    fake_rh.load_account_profile.return_value = {"account_number": "ACCT-TEST"}
    fake_rh.load_portfolio_profile.return_value = {"equity": "30000.00", "market_value": "25000.00"}
    fake_rh.options.get_open_option_positions.return_value = [
        _option("NBIS", "short", "1.0000", "a"), _option("SNDK", "short", "2.0000", "b"),
        _option("AEHR", "long", "1.0000", "c"), _option("MU", "short", "0.0000", "d")]   # a closed one
    market = {"a": ("10.35", "-0.18"), "b": ("9.10", "-0.17"), "c": ("4.35", "-0.13")}
    fake_rh.options.get_option_market_data_by_id.side_effect = (
        lambda i: [{"adjusted_mark_price": market[i][0], "delta": market[i][1]}])
    fake_rh.options.get_option_instrument_data_by_id.side_effect = lambda i: {"strike_price": "60.0000", "type": "put"}
    fake_rh.get_quotes.return_value = [{"symbol": s, "last_trade_price": f"{px:.2f}"}
                                       for s, px in (("AEHR", 45.4), ("NBIS", 94.31), ("SNDK", 88.08))]
    client = RobinhoodClient()
    client._logged_in = True
    held = client.option_holdings()
    assert held[["underlying", "quantity", "mark", "delta", "price"]].values.tolist() == [
        ["NBIS", -1.0, 10.35, -0.18, 94.31], ["SNDK", -2.0, 9.10, -0.17, 88.08], ["AEHR", 1.0, 4.35, -0.13, 45.4]]
    fake_rh.options.get_open_option_positions.assert_called_with(account_number="ACCT-TEST")

    client.refresh_positions_csv(path=tmp_path / "positions.csv")
    book = Portfolio.from_csv(tmp_path / "positions.csv")
    at_sync = {"NBIS": 94.31, "SNDK": 88.08, "AEHR": 45.4}
    assert book.cash == pytest.approx(5000.0)
    assert book.options_value(at_sync) == pytest.approx(-1035.0 - 1820.0 + 435.0)
    assert [(o.underlying, o.strike, o.kind) for o in book.options] == [("NBIS", 60.0, "put"), ("SNDK", 60.0, "put"),
                                                                        ("AEHR", 60.0, "put")]


def test_option_holdings_refuse_to_guess_without_a_mark(fake_rh: MagicMock) -> None:
    fake_rh.load_account_profile.return_value = {"account_number": "ACCT-TEST"}
    fake_rh.options.get_open_option_positions.return_value = [_option("NBIS", "short", "1.0000", "a")]
    fake_rh.options.get_option_market_data_by_id.return_value = None      # Robinhood's instrument lookup failed
    fake_rh.get_quotes.return_value = [{"symbol": "NBIS", "last_trade_price": "94.31"}]
    client = RobinhoodClient()
    client._logged_in = True
    with pytest.raises(RuntimeError, match="no quote for the NBIS option"):
        client.option_holdings()
    fake_rh.options.get_option_market_data_by_id.return_value = [{"adjusted_mark_price": "8.70", "delta": "-0.18"}]
    fake_rh.get_quotes.return_value = []                                   # and no stock quote
    with pytest.raises(RuntimeError, match="no quote for the NBIS option"):
        client.option_holdings()


def test_cash_falls_back_to_the_account_field_without_a_portfolio_profile(fake_rh: MagicMock) -> None:
    fake_rh.load_portfolio_profile.return_value = {}
    fake_rh.load_account_profile.return_value = {"cash": "-250.00"}
    client = RobinhoodClient()
    client._logged_in = True
    assert client.reconciled_cash() == pytest.approx(-250.0)


# ---- the backend's login: a saved session or a clear error, never a prompt ---- #


def _save_session(home: Path, exp: float) -> None:
    import base64
    import json
    import pickle

    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode().rstrip("=")
    (home / ".tokens").mkdir(exist_ok=True)
    with (home / ".tokens" / "robinhood.pickle").open("wb") as f:
        pickle.dump({"access_token": f"h.{payload}.s", "token_type": "Bearer",
                     "refresh_token": "r", "device_token": "d"}, f)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("RH_PICKLE_LABEL", raising=False)
    return tmp_path


def test_saved_session_login_never_falls_back_to_a_password_login(fake_rh: MagicMock, home: Path) -> None:
    import time

    client = RobinhoodClient()
    with pytest.raises(RobinhoodSessionError, match="No saved Robinhood login"):
        client.login_from_saved_session()

    _save_session(home, exp=time.time() - 60)
    with pytest.raises(RobinhoodSessionError, match="expired"):
        client.login_from_saved_session()
    fake_rh.helper.request_get.assert_not_called()          # an expired token is caught locally

    _save_session(home, exp=time.time() + 86400)
    fake_rh.helper.request_get.return_value.raise_for_status.side_effect = RuntimeError("401")
    with pytest.raises(RobinhoodSessionError, match="rejected"):
        client.login_from_saved_session()
    assert not client._logged_in

    fake_rh.helper.request_get.return_value.raise_for_status.side_effect = None
    client.login_from_saved_session()
    assert client._logged_in
    fake_rh.helper.update_session.assert_called_with("Authorization", f"Bearer {_token(home)}")
    fake_rh.login.assert_not_called()


def _token(home: Path) -> str:
    import pickle

    with (home / ".tokens" / "robinhood.pickle").open("rb") as f:
        return pickle.load(f)["access_token"]


def test_live_quote_uses_after_hours_trades_only_outside_the_session() -> None:
    from datetime import UTC, datetime

    from core.broker import live_quote
    q = {"last_trade_price": "343.73", "last_extended_hours_trade_price": "342.03",
         "adjusted_previous_close": "349.52", "previous_close": "349.52", "updated_at": "2026-10-14T23:26:45Z"}
    after = live_quote(q, datetime(2026, 10, 14, 23, 30, tzinfo=UTC))       # 19:30 New York
    assert (after.price, after.previous_close, after.session) == (342.03, 349.52, "extended")
    during = live_quote(q, datetime(2026, 10, 15, 15, 0, tzinfo=UTC))       # 11:00: an old after-hours price is ignored
    assert (during.price, during.session) == (343.73, "regular")
    no_extended = live_quote({**q, "last_extended_hours_trade_price": None}, datetime(2026, 10, 14, 23, 30, tzinfo=UTC))
    assert (no_extended.price, no_extended.session) == (343.73, "regular")
    assert live_quote({"last_trade_price": "0"}, datetime(2026, 10, 14, 23, 30, tzinfo=UTC)) is None


def test_live_quote_names_the_24_hour_market() -> None:
    """Sunday 21:36 New York: the overnight trade is the price, and Friday's close the reference."""
    from datetime import UTC, datetime

    from core.broker import live_quote, overnight
    q = {"last_trade_price": "1149.50", "last_extended_hours_trade_price": "1180.00", "adjusted_previous_close": "1150.89",
         "venue_last_non_reg_trade_time": "2026-11-02T02:36:40.006Z", "updated_at": "2026-11-02T02:36:40Z"}
    got = live_quote(q, datetime(2026, 11, 2, 2, 37, tzinfo=UTC))
    assert (got.price, got.previous_close, got.session) == (1180.00, 1150.89, "overnight")
    friday = live_quote({**q, "venue_last_non_reg_trade_time": "2026-10-30T23:59:57Z"}, datetime(2026, 10, 31, 15, tzinfo=UTC))
    assert friday.session == "extended"                                          # 19:59 Friday: after hours
    edges = ("2026-11-02T00:59:00Z", "2026-11-02T01:00:00Z", "2026-11-02T08:59:00Z", "2026-11-02T09:00:00Z")   # EST
    assert [overnight(t) for t in edges] == [False, True, True, False]


def test_latest_quotes_read_robinhood_quotes(fake_rh: MagicMock) -> None:
    from datetime import UTC, datetime

    fake_rh.helper.request_get.return_value = [
        {"symbol": "goog", "last_trade_price": "343.73", "last_extended_hours_trade_price": "342.03",
         "previous_close": "349.52", "updated_at": "2026-10-14T23:26:45Z"}, None]
    client = RobinhoodClient()
    client._logged_in = True
    got = client.latest_quotes(["goog", "ZZZ"], now=datetime(2026, 10, 14, 23, 30, tzinfo=UTC))
    assert list(got) == ["GOOG"] and got["GOOG"].price == 342.03
    payload = fake_rh.helper.request_get.call_args.args[2]
    assert payload == {"symbols": "GOOG,ZZZ", "bounds": "24_5"}                  # overnight trades included
    assert client.latest_quotes([]) == {}
