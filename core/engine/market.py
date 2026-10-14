"""Market data for the engine, and point-in-time views of it.

    market = MarketData.from_bigquery()          # bars (history_start applied), dividends, universe, quotes
    view = market.view("2026-10-02")             # everything dated <= that session
    view.total_returns                           # daily simple total returns (dates x symbols)

Models only ever receive a MarketView, so they cannot see data after the
decision date by construction (docs/portfolio-engine.md, section 1).

Daily total return r_s = (close_s + dividend_s) / close_{s-1} - 1, with the
dividend counted on its ex-date and every price on today's share basis. A
return across a break of more than MAX_GAP_DAYS calendar days (halts,
suspensions) is unknown, as in core.volmodels.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core import volmodels as vm
from core.costs import CostModel


def total_returns(bars: pd.DataFrame, dividends: pd.DataFrame | None) -> pd.DataFrame:
    """Daily simple total returns, dates x symbols (NaN where unknown)."""
    b = bars[bars["close"] > 0]
    if "volume" in b:
        b = b[b["volume"] > 0]                       # no trades: halts, suspensions
    b = b[["symbol", "date", "close"]].assign(date=lambda d: pd.to_datetime(d["date"]))
    b = b.sort_values(["symbol", "date"]).reset_index(drop=True)
    if dividends is not None and len(dividends):
        d = (dividends.assign(date=pd.to_datetime(dividends["ex_date"]))
             .groupby(["symbol", "date"], as_index=False)["amount"].sum())
        b = b.merge(d, on=["symbol", "date"], how="left")
    else:
        b["amount"] = 0.0
    g = b.groupby("symbol")
    prev_close, prev_date = g["close"].shift(1), g["date"].shift(1)
    r = (b["close"] + b["amount"].fillna(0.0)) / prev_close - 1.0
    r = r.mask(b["date"] - prev_date > pd.Timedelta(days=vm.MAX_GAP_DAYS))
    return b.assign(r=r).pivot(index="date", columns="symbol", values="r").sort_index()


@dataclass
class MarketData:
    bars: pd.DataFrame                  # symbol, date, open, high, low, close, volume
    universe: pd.DataFrame              # symbol, name, sector, asset_class[, history_start]
    dividends: pd.DataFrame | None = None
    costs: CostModel | None = None
    source: str = "memory"
    data_versions: dict[str, Any] = field(default_factory=dict)   # table -> core.bq.DataVersion read
    forecasts: pd.DataFrame | None = None   # the served champions' forecasts (models.ChampionVol), if attached
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.bars = self.bars.assign(date=pd.to_datetime(self.bars["date"])).sort_values(["symbol", "date"])
        if "history_start" in self.universe:
            self.bars = vm.trim_history(self.bars, self.universe.set_index("symbol")["history_start"])
        self.sessions = np.sort(self.bars["date"].unique())

    @classmethod
    def from_bigquery(cls, *, start: str | dt.date | None = None, quotes_from: str | None = None,
                      data_as_of: str | dt.date | None = None, data_end: str | dt.date | None = None) -> MarketData:
        """Everything the engine reads, as it was at `data_as_of` and through `data_end` (core.bq: Versions)."""
        from core import bq

        quotes = bq.quotes(start=quotes_from, as_of=data_as_of)
        frames = [bq.daily_bars(start=start, end=data_end, as_of=data_as_of), bq.universe(as_of=data_as_of),
                  bq.dividends(as_of=data_as_of), quotes]
        versions = {t: v for f in frames for t, v in f.attrs.get("data_versions", {}).items()}
        return cls(bars=frames[0], universe=frames[1], dividends=frames[2],
                   costs=CostModel.from_quotes(quotes) if len(quotes) else None, source="bigquery",
                   data_versions=versions)

    # ---- derived, computed once ------------------------------------------ #

    @property
    def total_returns(self) -> pd.DataFrame:
        if "tr" not in self._cache:
            self._cache["tr"] = total_returns(self.bars, self.dividends)
        return self._cache["tr"]

    @property
    def variance(self) -> pd.DataFrame:
        if "var" not in self._cache:
            self._cache["var"] = vm.daily_variance(self.bars)
        return self._cache["var"]

    @property
    def dollar_volume(self) -> pd.DataFrame:
        if "dv" not in self._cache:
            b = self.bars.assign(dv=self.bars["close"] * self.bars.get("volume", np.nan))
            self._cache["dv"] = b.pivot(index="date", columns="symbol", values="dv").sort_index()
        return self._cache["dv"]

    def session(self, as_of: Any = None) -> pd.Timestamp:
        """The latest session on or before `as_of` (default: the last one)."""
        if as_of is None:
            return pd.Timestamp(self.sessions[-1])
        i = int(np.searchsorted(self.sessions, np.datetime64(pd.Timestamp(as_of)), side="right")) - 1
        if i < 0:
            raise ValueError(f"no data on or before {as_of}")
        return pd.Timestamp(self.sessions[i])

    def view(self, as_of: Any = None) -> MarketView:
        return MarketView(self, self.session(as_of))


@dataclass(frozen=True)
class MarketView:
    """Everything known at the decision date t (data dated <= t)."""

    market: MarketData
    t: pd.Timestamp

    @property
    def sessions(self) -> np.ndarray:
        s = self.market.sessions
        return s[: int(np.searchsorted(s, np.datetime64(self.t), side="right"))]

    @property
    def total_returns(self) -> pd.DataFrame:
        return self.market.total_returns.loc[: self.t]

    @property
    def variance(self) -> pd.DataFrame:
        v = self.market.variance
        return v[v["date"] <= self.t]

    @property
    def universe(self) -> pd.DataFrame:
        return self.market.universe

    def history_length(self) -> pd.Series:
        """Sessions with a known total return per symbol, up to t."""
        return self.total_returns.notna().sum()

    def eligible(self, min_history: int) -> list[str]:
        """Symbols with a bar at t and at least `min_history` known daily returns."""
        n = self.history_length()
        traded = set(self.market.bars.loc[self.market.bars["date"] == self.t, "symbol"])
        return sorted(s for s in n.index[n >= min_history] if s in traded)

    def liquidity(self, window: int = 63) -> pd.Series:
        """Median daily dollar volume over the trailing `window` sessions."""
        return self.market.dollar_volume.loc[: self.t].tail(window).median()
