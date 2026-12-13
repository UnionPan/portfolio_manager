"""Robinhood broker integration — READ-ONLY by design.

This module wraps the unofficial `robin_stocks` library. We expose only the
account-state and market-data getters; order-placing and money-movement
functions are intentionally NOT wrapped. If you ever want to place an order
you must `import robin_stocks.robinhood` yourself — making that an explicit
choice, not an accident.

Auth model
----------
- Username and password are read from `RH_USERNAME` and `RH_PASSWORD` in `.env`.
- MFA: by default we prompt interactively for the 6-digit code. If you set
  `RH_MFA_TOTP_SEED` (the base32 seed extracted when you set up MFA), we use
  `pyotp` to generate the code automatically.
- robin_stocks pickles the auth token under `~/.tokens/robinhood{label}.pickle`
  where `label` is whatever you pass as `pickle_label` to the constructor
  (default empty → `~/.tokens/robinhood.pickle`). Subsequent calls within the
  token's lifetime (default 24h) skip the login flow entirely. The path is
  controlled by the library, not by us — only the label is configurable.

Output model
------------
Every getter returns a pandas DataFrame or a plain dict — never a raw
robin_stocks response object. This keeps the rest of the codebase blissfully
unaware that Robinhood exists.
"""

from __future__ import annotations

import getpass
import math
import os
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv
from loguru import logger

from core.portfolio import OPTION_COLUMNS, options_path

load_dotenv()

# Lazy import: robin_stocks is heavy and brings in selenium under some configs.
# We only pull it in when someone actually instantiates the client.
_rh: Any = None


def _import_rh() -> Any:
    global _rh
    if _rh is None:
        import robin_stocks.robinhood as rh

        _rh = rh
    return _rh


class RobinhoodSessionError(RuntimeError):
    """No usable saved Robinhood login; the message says how to log in again."""


_RELOGIN = "log in once in a terminal: python scripts/refresh_positions.py (it asks for the MFA code)"
_SHARES_EPS = 1e-6


def fifo_average_price(fills: Iterable[tuple[float, float]], shares: float) -> float:
    """Average price of the open position after replaying `fills` (signed quantity, price per
    filled order, oldest first) with first-in-first-out lot matching, which is how Robinhood
    computes average cost: covering 10 of a 20-share short closes its oldest lots first.

    NaN when the replay does not end at `shares` (history the orders don't show, such as
    transfers or splits), so an unknown cost basis is never replaced by a wrong one."""
    lots: deque[list[float]] = deque()  # [signed quantity, price], oldest first
    for qty, price in fills:
        while abs(qty) > _SHARES_EPS and lots and (lots[0][0] > 0) != (qty > 0):
            take = min(abs(qty), abs(lots[0][0]))
            lots[0][0] -= math.copysign(take, lots[0][0])
            qty -= math.copysign(take, qty)
            if abs(lots[0][0]) <= _SHARES_EPS:
                lots.popleft()
        if abs(qty) > _SHARES_EPS:
            lots.append([qty, price])
    held = sum(q for q, _ in lots)
    if not lots or abs(held - shares) > _SHARES_EPS:
        return float("nan")
    return sum(abs(q) * p for q, p in lots) / abs(held)


NEW_YORK = ZoneInfo("America/New_York")
# bounds=24_5 adds the 24 Hour Market (20:00-04:00 New York, Sunday to Friday) to the quotes;
# robin_stocks' get_quotes leaves it out, so its last trade would stop at 20:00.
_QUOTES_URL = "https://api.robinhood.com/marketdata/quotes/"


def regular_session_open(now: datetime) -> bool:
    """Weekdays 09:30-16:00 New York time (exchange holidays aside: then the last trade simply
    stays the previous close)."""
    local = now.astimezone(NEW_YORK)
    return local.weekday() < 5 and time(9, 30) <= local.time() < time(16, 0)


def overnight(at: str) -> bool:
    """Whether a trade time (ISO 8601) falls in the 24 Hour Market, 20:00-04:00 New York."""
    local = datetime.fromisoformat(at.replace("Z", "+00:00")).astimezone(NEW_YORK).time()
    return local >= time(20, 0) or local < time(4, 0)


@dataclass(frozen=True)
class LiveQuote:
    """The latest price as the Robinhood app shows it: the regular session's last trade while it
    is open, otherwise the newest pre-market, after-hours or overnight trade when there is one."""

    price: float
    previous_close: float | None    # the reference for today's move, as Robinhood keeps it
    session: str                    # "regular", "extended" (pre-market, after hours) or "overnight"
    at: str | None                  # when Robinhood last updated the quote (UTC, ISO 8601)


def live_quote(q: dict[str, Any], now: datetime) -> LiveQuote | None:
    """A Robinhood quote as a LiveQuote (None without a usable price)."""
    def num(key: str) -> float | None:
        try:
            v = float(q.get(key) or 0)
        except (TypeError, ValueError):
            return None
        return v if v > 0 else None

    extended = None if regular_session_open(now) else num("last_extended_hours_trade_price")
    price = extended or num("last_trade_price")
    if price is None:
        return None
    traded = q.get("venue_last_non_reg_trade_time")
    session = "regular" if not extended else "overnight" if traded and overnight(traded) else "extended"
    return LiveQuote(price, num("adjusted_previous_close") or num("previous_close"), session, q.get("updated_at"))


_INSTRUMENTS_URL = "https://api.robinhood.com/instruments/"


def maintenance_ratios(symbols: Iterable[str], *, get: Any = requests.get, timeout: float = 10.0) -> dict[str, float]:
    """Robinhood's maintenance margin ratio per symbol: the share of a long position's value the
    account must keep as equity (0.25 base, higher for volatile names). Public instrument data, no
    login; a symbol Robinhood doesn't list, or a failed request, is left out."""
    out = {}
    for symbol in symbols:
        try:
            resp = get(_INSTRUMENTS_URL, params={"symbol": symbol.upper()}, timeout=timeout)
            resp.raise_for_status()
            rows = resp.json().get("results") or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning(f"maintenance ratio for {symbol}: {exc}")
            continue
        if rows and rows[0].get("maintenance_ratio") is not None:
            out[symbol.upper()] = float(rows[0]["maintenance_ratio"])
    return out


class RobinhoodClient:
    """Read-only Robinhood account client.

    Usage
    -----
    >>> client = RobinhoodClient()
    >>> client.login()                       # interactive MFA prompt
    >>> df = client.get_holdings()           # DataFrame in positions.csv schema
    >>> client.refresh_positions_csv()       # writes data/positions/positions.csv

    The client is intentionally narrow. To get something it doesn't expose,
    either add a method here (preferred — keeps the read-only contract centralized)
    or `import robin_stocks` directly (deliberate, not accidental).
    """

    def __init__(self, pickle_label: str | None = None) -> None:
        """
        Parameters
        ----------
        pickle_label : str
            Label appended to the cached token filename, so you can keep
            separate sessions for separate accounts. Empty string (default)
            uses `~/.tokens/robinhood.pickle`. `"trading"` would use
            `~/.tokens/robinhoodtrading.pickle`. This is a library
            constraint — we can only control the label, not the full path.
        """
        self._rh = _import_rh()
        self._logged_in = False
        # Constructor arg wins; otherwise fall back to env var; otherwise default empty.
        self.pickle_label = (
            pickle_label if pickle_label is not None else os.getenv("RH_PICKLE_LABEL", "")
        )
        # The library writes to ~/.tokens/<...>; ensure the directory exists.
        (Path.home() / ".tokens").mkdir(parents=True, exist_ok=True)

    # ---- Auth -------------------------------------------------------- #

    def login(self, *, force: bool = False) -> None:
        """Log in to Robinhood.

        If a valid pickled token exists, robin_stocks reuses it silently —
        no credentials or MFA prompt. Pass `force=True` to wipe the token
        and re-auth from scratch (useful if the token went stale).
        """
        if self._logged_in and not force:
            return

        if force:
            # The library's path is ~/.tokens/robinhood{label}.pickle
            cached = Path.home() / ".tokens" / f"robinhood{self.pickle_label}.pickle"
            if cached.exists():
                cached.unlink()
                logger.info(f"removed cached token at {cached}")

        username = os.getenv("RH_USERNAME", "").strip()
        password = os.getenv("RH_PASSWORD", "").strip()
        if not username or not password:
            raise RuntimeError(
                "RH_USERNAME / RH_PASSWORD missing in .env. "
                "Set them, or use force=False with an existing pickle token."
            )

        mfa_code = self._mfa_code()

        # Only pass pickle_name if we have a non-empty label; the library's
        # default (empty) already gives ~/.tokens/robinhood.pickle.
        login_kwargs = {
            "username": username,
            "password": password,
            "mfa_code": mfa_code,
            "store_session": True,
        }
        if self.pickle_label:
            login_kwargs["pickle_name"] = self.pickle_label
        self._rh.login(**login_kwargs)
        self._logged_in = True
        logger.info("logged in to Robinhood")

    def login_from_saved_session(self) -> None:
        """Reuse the token a terminal login saved, and never fall back to a password login.

        For processes nobody watches (the dashboard backend): robin_stocks' own login falls
        back to username + password when the token is stale, which can wait on an MFA prompt
        or an app approval. Raises RobinhoodSessionError instead; the token lasts about a week.
        """
        import base64
        import json
        import pickle
        import time

        path = Path.home() / ".tokens" / f"robinhood{self.pickle_label}.pickle"
        if not path.is_file():
            raise RobinhoodSessionError(f"No saved Robinhood login; {_RELOGIN}.")
        with path.open("rb") as f:
            saved = pickle.load(f)
        try:  # the access token is a JWT: check its expiry without a request
            payload = saved["access_token"].split(".")[1]
            expires = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["exp"]
        except (KeyError, IndexError, ValueError, TypeError):
            expires = None
        if expires is not None and expires <= time.time():
            raise RobinhoodSessionError(f"The saved Robinhood login expired; {_RELOGIN}.")
        helper, urls = self._rh.helper, self._rh.urls
        helper.update_session("Authorization", f"{saved['token_type']} {saved['access_token']}")
        helper.set_login_state(True)
        try:  # the same check robin_stocks makes before trusting a saved token
            helper.request_get(urls.positions_url(), "pagination", {"nonzero": "true"},
                               jsonify_data=False).raise_for_status()
        except Exception as exc:
            helper.update_session("Authorization", None)
            helper.set_login_state(False)
            raise RobinhoodSessionError(f"Robinhood rejected the saved login ({exc}); {_RELOGIN}.") from exc
        self._logged_in = True

    def _mfa_code(self) -> str | None:
        """Resolve a current MFA code. None if no MFA — robin_stocks will prompt."""
        seed = os.getenv("RH_MFA_TOTP_SEED", "").strip()
        if seed:
            import pyotp

            return pyotp.TOTP(seed).now()
        # Interactive prompt — only if stdin is a TTY (i.e. not in CI/notebook)
        if os.isatty(0):
            try:
                return getpass.getpass("Robinhood MFA code: ").strip() or None
            except (EOFError, KeyboardInterrupt):
                return None
        return None

    def logout(self) -> None:
        self._rh.logout()
        self._logged_in = False

    # ---- Account state ---------------------------------------------- #

    def get_account_profile(self) -> dict[str, Any]:
        """Account-level snapshot: cash, buying power, settled funds, etc."""
        self.login()
        return dict(self._rh.load_account_profile() or {})

    def get_portfolio_profile(self) -> dict[str, Any]:
        """Portfolio-level snapshot: total equity, day P&L per Robinhood."""
        self.login()
        return dict(self._rh.load_portfolio_profile() or {})

    def latest_quotes(self, tickers: list[str], now: datetime | None = None) -> dict[str, LiveQuote]:
        """Live prices for display (the account value as the Robinhood app shows it), extended
        and overnight trading included. Read-only; symbols without a usable quote are left out."""
        if not tickers:
            return {}
        self.login()
        now = now or datetime.now(UTC)
        out = {}
        payload = {"symbols": ",".join(t.upper() for t in tickers), "bounds": "24_5"}
        for q in self._rh.helper.request_get(_QUOTES_URL, "results", payload) or []:
            if q and (lq := live_quote(q, now)) is not None:
                out[str(q["symbol"]).upper()] = lq
        return out

    def get_cash(self) -> float:
        """Just the cash balance, as a float in USD. On a margin account with shorts this
        field leaves out the short-sale proceeds; positions.csv uses reconciled_cash()."""
        prof = self.get_account_profile()
        # 'cash' is the standard field; some account types use 'portfolio_cash'.
        for key in ("cash", "portfolio_cash", "buying_power"):
            if key in prof:
                try:
                    return float(prof[key])
                except (TypeError, ValueError):
                    continue
        return 0.0

    # ---- Holdings → positions.csv schema ---------------------------- #

    def get_holdings(self) -> pd.DataFrame:
        """Current equity holdings as a DataFrame.

        Columns: ticker, shares, cost_basis, last_price, market_value,
                 equity_pct, unrealized_pnl, unrealized_pnl_pct, name.

        This is the canonical method for populating positions.csv.
        """
        self.login()
        raw = self._rh.build_holdings() or {}
        # Robinhood also lists positions closed out to zero shares (seen 2026-11-29): not holdings
        closed = sorted(t for t, i in raw.items() if abs(float(i.get("quantity", 0) or 0)) <= _SHARES_EPS)
        if closed:
            logger.info(f"Robinhood lists {len(closed)} positions with zero shares, left out: {', '.join(closed)}")
            raw = {t: i for t, i in raw.items() if t not in closed}
        if not raw:
            return pd.DataFrame(
                columns=[
                    "ticker", "shares", "cost_basis", "last_price",
                    "market_value", "equity_pct", "unrealized_pnl",
                    "unrealized_pnl_pct", "name",
                ]
            )

        # robin_stocks reports a short's average price as 0; rebuild it from the order history
        unpriced = {ticker: (info.get("id", ""), float(info["quantity"])) for ticker, info in raw.items()
                    if float(info.get("quantity", 0) or 0) < 0
                    and float(info.get("average_buy_price", 0) or 0) <= 0}
        replayed = self._average_prices_from_orders(unpriced) if unpriced else {}

        rows = []
        for ticker, info in raw.items():
            shares = float(info.get("quantity", 0) or 0)
            # unknown stays NaN, never $0 (which would book the whole short as a loss)
            cost_basis = replayed.get(ticker, float("nan")) if ticker in unpriced else float(
                info.get("average_buy_price", 0) or 0)
            price = float(info.get("price", 0) or 0)
            pnl = shares * (price - cost_basis)
            rows.append(
                {
                    "ticker": ticker.upper(),
                    "shares": shares,
                    "cost_basis": cost_basis,
                    "last_price": price,
                    "market_value": float(info.get("equity", 0) or 0),
                    "equity_pct": float(info.get("percentage", 0) or 0),
                    "unrealized_pnl": pnl,
                    # a share of what the position cost (or raised, for a short): a loss is negative either way
                    "unrealized_pnl_pct": pnl / abs(shares * cost_basis) if shares * cost_basis else float("nan"),
                    "name": info.get("name", ""),
                }
            )
        return pd.DataFrame(rows).sort_values("market_value", ascending=False).reset_index(drop=True)

    def _average_prices_from_orders(self, positions: dict[str, tuple[str, float]]) -> dict[str, float]:
        """Average open price per ticker, replayed from the filled orders (fifo_average_price).
        `positions` maps ticker -> (instrument id, current shares). One read of the order
        history covers every ticker; a ticker whose history doesn't add up gets NaN."""
        filled = []
        for o in self._rh.get_all_stock_orders() or []:
            qty = float(o.get("cumulative_quantity") or 0)  # includes the filled part of cancelled orders
            if qty > 0 and o.get("average_price"):
                times = [e["timestamp"] for e in o.get("executions") or [] if e.get("timestamp")]
                when = min(times) if times else (o.get("last_transaction_at") or o.get("created_at") or "")
                signed = qty if o.get("side") == "buy" else -qty  # sell and sell_short
                filled.append((when, o.get("instrument_id"), signed, float(o["average_price"])))
        filled.sort(key=lambda f: f[0])
        prices = {}
        for ticker, (instrument_id, shares) in positions.items():
            fills = [(q, p) for _, inst, q, p in filled if instrument_id and inst == instrument_id]
            prices[ticker] = fifo_average_price(fills, shares)
            if math.isnan(prices[ticker]):
                logger.warning(f"{ticker}: the order history does not add up to {shares:g} shares; "
                               "cost basis unknown")
        return prices

    def reconciled_cash(self, holdings_value: float | None = None) -> float:
        """The account's cash as Robinhood itself splits it: total equity minus the positions'
        market value, both from one snapshot of the portfolio profile (net of shorts, so
        short-sale proceeds are in it, which the account profile's `cash` leaves out).

        Both figures come at the same prices, so the result doesn't depend on when it runs. Mixing
        the profile's total with prices from elsewhere put the after-hours move into cash.

        The profile has two snapshots: the regular one stays at the close once the session ends,
        the extended-hours one moves on outside it. A trade between them is in only one snapshot's
        cash, so the cash comes from the snapshot that holds today's positions: the one whose market
        value is nearest `holdings_value` (stocks and options now, fetched when not given). Without a
        trade in between, both snapshots give the same cash. This needs no rule for when Robinhood
        updates which snapshot, so half days and holidays are covered too (2026-11-29: a sale after
        the Nov 27 half-day close was in the extended snapshot only; the regular one left $11,856 out).
        Falls back to the account profile's `cash` if the portfolio profile lacks the figures."""
        prof = self.get_portfolio_profile()
        snapshots = []
        for equity_key, value_key in (("equity", "market_value"), ("extended_hours_equity", "extended_hours_market_value")):
            try:
                snapshots.append((float(prof[equity_key]), float(prof[value_key])))
            except (KeyError, TypeError, ValueError):
                continue
        if not snapshots:
            logger.warning("no equity and market value in the portfolio profile; using the account's cash field")
            return self.get_cash()
        if len(snapshots) > 1:
            if holdings_value is None:
                held, options = self.get_holdings(), self.option_holdings()
                stocks = float((held["shares"] * held["last_price"]).sum()) if len(held) else 0.0
                holdings_value = stocks + float((options["quantity"] * options["multiplier"] * options["mark"]).sum())
            snapshots.sort(key=lambda snap: abs(snap[1] - holdings_value))
        equity, value = snapshots[0]
        return equity - value

    def option_holdings(self) -> pd.DataFrame:
        """The account's open options, one row per contract in options.csv's columns
        (core.portfolio.OPTION_COLUMNS): Robinhood's mark and delta per share, signed quantity
        (short negative), and the underlying's last regular-session price, which the mark goes
        with. Read-only.

        Raises when an option has no mark, delta or underlying price: leaving it out would
        misstate the account."""
        self.login()
        account = self.get_account_profile().get("account_number")       # the account the holdings come from
        held = [p for p in self._rh.options.get_open_option_positions(account_number=account) or []
                if abs(float(p.get("quantity") or 0)) > _SHARES_EPS]
        if not held:
            return pd.DataFrame(columns=OPTION_COLUMNS)
        quotes = self.get_quotes(sorted({p["chain_symbol"] for p in held}))
        price = dict(zip(quotes["symbol"], quotes["last_trade_price"].astype(float), strict=True)) if len(quotes) else {}
        rows = []
        for p in held:
            data = self._rh.options.get_option_market_data_by_id(p["option_id"])
            data = (data[0] if isinstance(data, list) and data else data) or {}
            inst = self._rh.options.get_option_instrument_data_by_id(p["option_id"]) or {}
            try:
                mark, delta = float(data["adjusted_mark_price"]), float(data["delta"])
                strike, spot = float(inst["strike_price"]), price[p["chain_symbol"]]
            except (KeyError, TypeError, ValueError):
                raise RuntimeError(f"Robinhood has no quote for the {p.get('chain_symbol')} option expiring "
                                   f"{p.get('expiration_date')}, so the account value can't be stated") from None
            side = -1.0 if p.get("type") == "short" else 1.0
            rows.append({"underlying": p["chain_symbol"], "expiration": p["expiration_date"], "strike": strike,
                         "kind": inst.get("type"), "quantity": side * float(p["quantity"]),
                         "multiplier": float(p.get("trade_value_multiplier") or 100), "mark": mark, "delta": delta,
                         "price": spot})
        return pd.DataFrame(rows, columns=OPTION_COLUMNS)

    def refresh_positions_csv(
        self,
        path: str | Path | None = None,
        include_cash: bool = True,
    ) -> Path:
        """Write current Robinhood holdings to positions.csv in our schema, and the open options
        to options.csv next to it (core.portfolio.options_path; see option_holdings()).

        The schema is (ticker, shares, cost_basis, acquired, cash, as_of) —
        same as `data/positions/positions.csv.example`. `acquired` is left
        blank because robin_stocks's build_holdings doesn't expose lot dates.

        Returns the path of positions.csv.
        """
        if path is None:
            project_root = Path(__file__).resolve().parent.parent
            path = project_root / "data" / "positions" / "positions.csv"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        holdings, options = self.get_holdings(), self.option_holdings()
        stocks = float((holdings["shares"] * holdings["last_price"]).sum()) if len(holdings) else 0.0
        marked = float((options["quantity"] * options["multiplier"] * options["mark"]).sum())
        cash = self.reconciled_cash(holdings_value=stocks + marked) if include_cash else 0.0
        today = date.today().isoformat()

        out = pd.DataFrame(
            {
                "ticker": holdings["ticker"],
                "shares": holdings["shares"],
                "cost_basis": holdings["cost_basis"],
                "acquired": "",
            }
        )
        # Broadcast cash and as_of into the first row only (our from_csv reads them there).
        out["cash"] = ""
        out["as_of"] = ""
        if len(out) > 0:
            out.loc[0, "cash"] = f"{cash:.2f}"
            out.loc[0, "as_of"] = today
        else:
            # No holdings — still emit a row so cash is preserved.
            out = pd.DataFrame(
                [{"ticker": "", "shares": 0, "cost_basis": 0, "acquired": "", "cash": f"{cash:.2f}", "as_of": today}]
            )

        out.to_csv(path, index=False)
        options.to_csv(options_path(path), index=False)       # header only when none are open
        logger.info(f"wrote {len(holdings)} positions + ${cash:,.2f} cash + {len(options)} options "
                    f"(${marked:,.2f} at Robinhood's marks) to {path.parent}")
        return path

    # ---- History (for performance attribution, Phase 2) -------------- #

    def get_dividends(self) -> pd.DataFrame:
        """All dividend payments. Useful for total-return computation."""
        self.login()
        rows = self._rh.get_dividends() or []
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        for col in ("amount", "rate", "position", "withholding"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ("paid_at", "payable_date", "record_date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce", utc=True).dt.tz_localize(None)
        return df

    def get_bank_transfers(self) -> pd.DataFrame:
        """Deposit / withdrawal history. Net these to get true cost basis."""
        self.login()
        rows = self._rh.get_bank_transfers() or []
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        if "created_at" in df.columns:
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True).dt.tz_localize(None)
        return df

    def get_open_stock_orders(self) -> pd.DataFrame:
        """Currently-open (unfilled) orders. We're read-only — never placing them,
        but the agent can use this to know what the user has working."""
        self.login()
        rows = self._rh.get_all_open_stock_orders() or []
        return pd.DataFrame(rows)

    # ---- Market data via Robinhood (free quotes, news, etc.) -------- #

    def get_quotes(self, symbols: list[str] | str) -> pd.DataFrame:
        """Current quotes. Robinhood's feed; useful as a yfinance cross-check."""
        self.login()
        if isinstance(symbols, str):
            symbols = [symbols]
        rows = self._rh.get_quotes(symbols) or []
        return pd.DataFrame([r for r in rows if r])

    def get_fundamentals(self, symbols: list[str] | str) -> pd.DataFrame:
        """Robinhood's basic fundamentals: PE, market cap, sector, dividend yield."""
        self.login()
        if isinstance(symbols, str):
            symbols = [symbols]
        rows = self._rh.get_fundamentals(symbols) or []
        return pd.DataFrame([r for r in rows if r])

    def get_news(self, symbol: str) -> pd.DataFrame:
        """Recent news headlines for one symbol, as Robinhood sees them."""
        self.login()
        rows = self._rh.get_news(symbol) or []
        return pd.DataFrame(rows)

    def get_earnings(self, symbol: str) -> pd.DataFrame:
        """Earnings calendar + history for one symbol."""
        self.login()
        rows = self._rh.get_earnings(symbol) or []
        return pd.DataFrame(rows)
