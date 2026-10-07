"""Trading costs for the portfolio engine (docs/portfolio-engine.md, section 3).

    model = CostModel.from_quotes(bq.quotes(start=...))
    model.cost(w, w_prev, horizon=3)          # fraction of wealth
    model.half_spread                          # per symbol

c(w - w⁻) = Σᵢ sᵢ |wᵢ - w⁻ᵢ|  +  Σᵢ bᵢ (H / 252) max(-wᵢ, 0)

sᵢ is the median relative half-spread (ask - bid) / (2 mid) over the last
hour of each session in the quotes collected every 5 minutes; trades happen
at the close, so the last hour is the relevant liquidity. Commissions are
zero at Robinhood. bᵢ is the annual cost of borrowing stock to short it: we
have no borrow-rate data, so it defaults to DEFAULT_BORROW with per-name
overrides. Symbols without quotes get DEFAULT_HALF_SPREAD (conservative).
Quotes start in late September 2026, so backtests over earlier years apply
today's spreads: a stated approximation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core import conventions as cv

DEFAULT_HALF_SPREAD = 0.0010   # 10 bps for a symbol without quotes (median quoted name: ~2 bps)
DEFAULT_BORROW = 0.01          # 1% a year to borrow shares (general collateral is lower)
LAST_HOUR = 15                 # ET hour of the snapshots used (15:00-15:59)
MAX_HALF_SPREAD = 0.05         # ignore crossed/broken quotes wider than 10% round trip


def half_spreads(quotes: pd.DataFrame, *, hour: int | None = LAST_HOUR) -> pd.Series:
    """Median relative half-spread per symbol from 5-minute quotes (symbol, snapshot_ts, bid, ask):
    the median over snapshots in `hour` (ET) of each session, then the median over sessions."""
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])].copy()
    q["half"] = (q["ask"] - q["bid"]) / (q["ask"] + q["bid"])
    q = q[q["half"] < MAX_HALF_SPREAD]
    ts = pd.to_datetime(q["snapshot_ts"], utc=True).dt.tz_convert("America/New_York")
    q["day"] = ts.dt.date
    if hour is not None:
        q = q[ts.dt.hour == hour]
    per_day = q.groupby(["symbol", "day"])["half"].median()
    return per_day.groupby(level="symbol").median().rename("half_spread")


@dataclass(frozen=True)
class CostModel:
    half_spread: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # symbol -> fraction
    borrow: dict[str, float] = field(default_factory=dict)                          # symbol -> annual rate
    default_half_spread: float = DEFAULT_HALF_SPREAD
    default_borrow: float = DEFAULT_BORROW

    @classmethod
    def from_quotes(cls, quotes: pd.DataFrame, **kw: Any) -> CostModel:
        return cls(half_spread=half_spreads(quotes), **kw)

    def spreads(self, symbols: list[str]) -> np.ndarray:
        return self.half_spread.reindex(symbols).fillna(self.default_half_spread).to_numpy(dtype=float)

    def borrow_rates(self, symbols: list[str]) -> np.ndarray:
        return np.array([self.borrow.get(s, self.default_borrow) for s in symbols], dtype=float)

    def cost(self, w: pd.Series, w_prev: pd.Series, horizon: int) -> float:
        """Cost of moving from w_prev to w and holding w for `horizon` sessions, as a fraction of wealth."""
        symbols = sorted(set(w.index) | set(w_prev.index))
        new = w.reindex(symbols).fillna(0.0).to_numpy()
        old = w_prev.reindex(symbols).fillna(0.0).to_numpy()
        trade = float(self.spreads(symbols) @ np.abs(new - old))
        short = float(self.borrow_rates(symbols) @ np.maximum(-new, 0.0)) * horizon / cv.TRADING_DAYS
        return trade + short

    def breakdown(self, w: pd.Series, w_prev: pd.Series, horizon: int) -> pd.DataFrame:
        """Per symbol: trade size, spread cost and borrow cost."""
        symbols = sorted(set(w.index) | set(w_prev.index))
        new = w.reindex(symbols).fillna(0.0)
        old = w_prev.reindex(symbols).fillna(0.0)
        return pd.DataFrame({
            "trade": new - old,
            "spread_cost": self.spreads(symbols) * (new - old).abs().to_numpy(),
            "borrow_cost": self.borrow_rates(symbols) * np.maximum(-new.to_numpy(), 0.0) * horizon / cv.TRADING_DAYS,
        }, index=symbols)
