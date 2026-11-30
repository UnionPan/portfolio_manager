"""Portfolio state.

A `Portfolio` is the user's current holdings. It is loaded from a CSV the user
maintains by hand (exported from Robinhood, or edited directly). No live broker
connection — by design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
from loguru import logger

OPTIONS_FILE = "options.csv"        # the open options, next to positions.csv (written by the same sync)
OPTION_COLUMNS = ["underlying", "expiration", "strike", "kind", "quantity", "multiplier", "mark", "delta", "price"]


def options_path(positions_path: str | Path) -> Path:
    """Where the open options of a positions.csv live."""
    return Path(positions_path).with_name(OPTIONS_FILE)


@dataclass(frozen=True)
class Position:
    """A single open position.

    Attributes
    ----------
    ticker : str
        Equity / ETF ticker as it appears in your broker. Normalized to upper.
    shares : float
        Share count. Fractional shares allowed (Robinhood supports them).
        Negative means a short position — brokers report shorts as negative
        quantities, and the CSV mirrors broker truth. Zero is rejected.
    cost_basis : float
        Average cost per share, in account currency (USD).
    acquired : date | None
        Acquisition date of the lot. Optional — only the agent's tax-aware
        rebalance logic uses it, and only if present.
    """

    ticker: str
    shares: float
    cost_basis: float
    acquired: date | None = None

    def __post_init__(self) -> None:
        # frozen dataclass: bypass via object.__setattr__
        object.__setattr__(self, "ticker", self.ticker.strip().upper())
        if self.shares == 0:
            raise ValueError(f"shares must be non-zero, got {self.shares}")
        if self.cost_basis < 0:
            raise ValueError(f"cost_basis must be non-negative, got {self.cost_basis}")

    @property
    def book_value(self) -> float:
        """Total dollars originally invested in this lot."""
        return self.shares * self.cost_basis


@dataclass(frozen=True)
class OptionHolding:
    """An open option contract as of the last sync: its mark and delta then, and the underlying's
    price then. Between syncs it is priced through its delta, so its value and the stock it moves
    like follow the underlying (time decay and the change in delta wait for the next sync)."""

    underlying: str
    expiration: str          # ISO date
    strike: float
    kind: str                # "put" or "call"
    quantity: float          # contracts, negative = short
    multiplier: float        # shares per contract (100)
    mark: float              # per share, at the sync
    delta: float             # per share, at the sync (a put's is negative)
    price: float             # the underlying's price at the sync

    @property
    def shares(self) -> float:
        return self.quantity * self.multiplier

    def value(self, price: float | None = None) -> float:
        """Dollars at the underlying's `price` (the sync's when None): the mark moved by the delta,
        never below zero per share."""
        s = self.price if price is None else price
        return self.shares * max(self.mark + self.delta * (s - self.price), 0.0)

    def exposure(self, price: float | None = None) -> float:
        """The stock it moves like, in dollars: delta x shares x the underlying's price."""
        return self.shares * self.delta * (self.price if price is None else price)


@dataclass
class Portfolio:
    """The user's portfolio: stock positions, uninvested cash and open options.

    An option counts in the account value at its mark moved by its delta, and in the weights as
    the stock it moves like (see `weights`).

    Intentionally a small, dumb container. All analytics live in `core.risk`,
    `core.optimizer`, etc. — this class just holds state.
    """

    positions: list[Position] = field(default_factory=list)
    cash: float = 0.0
    as_of: date | None = None
    options: list[OptionHolding] = field(default_factory=list)

    # ---- Construction ---------------------------------------------------- #

    @classmethod
    def from_csv(cls, path: str | Path) -> Portfolio:
        """Load a portfolio from a CSV with columns:
        ticker, shares, cost_basis, [acquired], [cash], [as_of].

        `cash` and `as_of` are read from the first row (broadcast — they describe the portfolio,
        not a position). Subsequent rows ignore them.
        A row with zero shares (a closed or merely watched name) holds nothing and is skipped.
        The open options come from options.csv next to it (OPTION_COLUMNS), when there is one.
        """
        df = pd.read_csv(path, comment="#")
        required = {"ticker", "shares", "cost_basis"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"positions.csv missing required columns: {missing}")

        positions: list[Position] = []
        flat = pd.to_numeric(df["shares"], errors="coerce") == 0
        if flat.any():
            names = ", ".join(df.loc[flat, "ticker"].astype(str).str.upper())
            logger.warning(f"{path}: skipping {int(flat.sum())} rows with zero shares ({names})")
        for _, row in df[~flat].iterrows():
            acquired = None
            if "acquired" in df.columns and pd.notna(row.get("acquired")):
                acquired = pd.to_datetime(row["acquired"]).date()
            positions.append(
                Position(
                    ticker=str(row["ticker"]),
                    shares=float(row["shares"]),
                    cost_basis=float(row["cost_basis"]),
                    acquired=acquired,
                )
            )

        cash = float(df.iloc[0]["cash"]) if "cash" in df.columns else 0.0
        held = options_path(path)
        options = ([OptionHolding(**row) for row in pd.read_csv(held, dtype={"expiration": str}).to_dict("records")]
                   if held.exists() else [])
        if not held.exists() and pd.notna(df.iloc[0].get("options_value")) and float(df.iloc[0]["options_value"]):
            logger.warning(f"{path} has an options total from an older sync but no {OPTIONS_FILE}: "
                           f"press Refresh to save the options contract by contract")
        as_of = (
            pd.to_datetime(df.iloc[0]["as_of"]).date()
            if "as_of" in df.columns and pd.notna(df.iloc[0].get("as_of"))
            else None
        )
        return cls(positions=positions, cash=cash, as_of=as_of, options=options)

    # ---- Views ----------------------------------------------------------- #

    @property
    def tickers(self) -> list[str]:
        """Every symbol the book moves with: the stocks, then the options' other underlyings."""
        held = [p.ticker for p in self.positions]
        return held + sorted({o.underlying for o in self.options} - set(held))

    def options_value(self, prices: dict[str, float] | pd.Series) -> float:
        """The open options in dollars (short ones negative) at the underlyings' `prices`; an
        underlying without one stays at the sync's price."""
        return sum(o.value(prices.get(o.underlying)) for o in self.options)

    def options_exposure(self, prices: dict[str, float] | pd.Series) -> float:
        """The stock the open options move like, in dollars (delta x shares x price)."""
        return sum(o.exposure(prices.get(o.underlying)) for o in self.options)

    @property
    def book_value(self) -> float:
        """Sum of cost basis across all positions plus cash."""
        return sum(p.book_value for p in self.positions) + self.cash

    def shares_by_ticker(self) -> dict[str, float]:
        return {p.ticker: p.shares for p in self.positions}

    def market_value(self, prices: dict[str, float] | pd.Series) -> float:
        """Mark-to-market the portfolio. `prices` maps ticker → last price."""
        if isinstance(prices, pd.Series):
            prices = prices.to_dict()
        return sum(p.shares * prices[p.ticker] for p in self.positions) + self.cash + self.options_value(prices)

    def weights(self, prices: dict[str, float] | pd.Series) -> pd.Series:
        """What the account is exposed to, as fractions of its value: each stock at its market
        value, each option as the stock it moves like (its delta exposure, added to the
        underlying's weight), and `"CASH"` for the rest: the cash and the part of the options'
        value that does not move with a stock. The weights add up to 1.
        """
        if isinstance(prices, pd.Series):
            prices = prices.to_dict()
        mv = self.market_value(prices)
        if mv <= 0:
            raise ValueError("market value is non-positive; cannot compute weights")
        w = {p.ticker: p.shares * prices[p.ticker] / mv for p in self.positions}
        rest = self.cash
        for o in self.options:
            price = prices.get(o.underlying)
            w[o.underlying] = w.get(o.underlying, 0.0) + o.exposure(price) / mv
            rest += o.value(price) - o.exposure(price)
        w["CASH"] = rest / mv
        return pd.Series(w).sort_values(ascending=False)

    def unrealized_pnl(self, prices: dict[str, float] | pd.Series) -> pd.Series:
        """Per-position unrealized P&L in dollars."""
        if isinstance(prices, pd.Series):
            prices = prices.to_dict()
        return pd.Series(
            {p.ticker: p.shares * (prices[p.ticker] - p.cost_basis) for p in self.positions}
        )
