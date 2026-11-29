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


@dataclass
class Portfolio:
    """The user's portfolio: positions + uninvested cash + the open options' value.

    The options are one dollar amount at Robinhood's marks from the last sync (`options_value`,
    short ones negative): counted in the account value, held fixed like cash, not modeled as positions.

    Intentionally a small, dumb container. All analytics live in `core.risk`,
    `core.optimizer`, etc. — this class just holds state.
    """

    positions: list[Position] = field(default_factory=list)
    cash: float = 0.0
    as_of: date | None = None
    options_value: float = 0.0

    # ---- Construction ---------------------------------------------------- #

    @classmethod
    def from_csv(cls, path: str | Path) -> Portfolio:
        """Load a portfolio from a CSV with columns:
        ticker, shares, cost_basis, [acquired], [cash], [options_value], [as_of].

        `cash`, `options_value` and `as_of` are read from the first row (broadcast — they
        describe the portfolio, not a position). Subsequent rows ignore them.
        A row with zero shares (a closed or merely watched name) holds nothing and is skipped.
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
        options = df.iloc[0].get("options_value") if "options_value" in df.columns else None
        options_value = float(options) if pd.notna(options) else 0.0
        as_of = (
            pd.to_datetime(df.iloc[0]["as_of"]).date()
            if "as_of" in df.columns and pd.notna(df.iloc[0].get("as_of"))
            else None
        )
        return cls(positions=positions, cash=cash, as_of=as_of, options_value=options_value)

    # ---- Views ----------------------------------------------------------- #

    @property
    def tickers(self) -> list[str]:
        return [p.ticker for p in self.positions]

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
        return sum(p.shares * prices[p.ticker] for p in self.positions) + self.cash + self.options_value

    def weights(self, prices: dict[str, float] | pd.Series) -> pd.Series:
        """Current allocation as fractions of total market value (incl. cash).

        Returns a Series indexed by ticker, plus `"CASH"`: everything held at a fixed dollar
        amount, the cash and the options' value.
        """
        if isinstance(prices, pd.Series):
            prices = prices.to_dict()
        mv = self.market_value(prices)
        if mv <= 0:
            raise ValueError("market value is non-positive; cannot compute weights")
        w = {p.ticker: p.shares * prices[p.ticker] / mv for p in self.positions}
        w["CASH"] = (self.cash + self.options_value) / mv
        return pd.Series(w).sort_values(ascending=False)

    def unrealized_pnl(self, prices: dict[str, float] | pd.Series) -> pd.Series:
        """Per-position unrealized P&L in dollars."""
        if isinstance(prices, pd.Series):
            prices = prices.to_dict()
        return pd.Series(
            {p.ticker: p.shares * (prices[p.ticker] - p.cost_basis) for p in self.positions}
        )
