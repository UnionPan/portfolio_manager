"""The lake inputs, read from BigQuery once a day and cached as Parquet.

    daily(["SPY", "QQQ"])            # official daily bars since 2016, any asset class
    implied_indices()                # VIX (SPY) and VXN (QQQ) closes, plus the 3-month T-bill
    universe()                       # the trading universe's stocks and ETFs: what can be screened

The cache lives in data/cache/options/lake/; `refresh=True` rereads.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from core import bq

CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "options" / "lake"
# each underlying with an implied-vol index of the same index: (FRED series, what it measures)
IMPLIED = {"SPY": ("VIXCLS", "S&P 500, 30 days"), "QQQ": ("VXNCLS", "Nasdaq-100, 30 days")}
RATE = "DGS3MO"
START = "2016-01-01"


def _cached(name: str, read: Callable[[], pd.DataFrame], refresh: bool) -> pd.DataFrame:
    path = CACHE / f"{name}.parquet"
    fresh = path.exists() and dt.date.fromtimestamp(path.stat().st_mtime) == dt.date.today()
    if fresh and not refresh:
        return pd.read_parquet(path)
    df = read()
    df.attrs = {}   # bq attaches its DataVersion records, which Parquet metadata cannot hold
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def daily(symbols: list[str], start: str = START, *, refresh: bool = False) -> pd.DataFrame:
    syms = sorted({s.upper() for s in symbols})

    def read() -> pd.DataFrame:
        df = bq.query("SELECT symbol, date, open, high, low, close, volume FROM `{project}.pm_lake.bars_1d` "
                      "WHERE symbol IN UNNEST(@s) AND date >= @start ORDER BY symbol, date",
                      {"s": syms, "start": pd.Timestamp(start).date()})
        return df.assign(date=pd.to_datetime(df["date"]))

    return _cached(f"daily_{'_'.join(syms)}_{start}", read, refresh)


def universe(*, refresh: bool = False) -> pd.DataFrame:
    """symbol, name, theme of the trading universe's stocks and ETFs (core.bq.universe): the
    underlyings with daily bars in the lake. Its indexes (VIX and the like) are context only."""
    u = _cached("universe", bq.universe, refresh)          # the catalog as the lake has it
    return u.loc[u["asset_class"] != "index", ["symbol", "name", "theme"]].reset_index(drop=True)


def implied_indices(*, refresh: bool = False) -> pd.DataFrame:
    """date, VIXCLS, VXNCLS (percent, as published) and DGS3MO (percent): the latest
    vintage of each observation, forward-filled over a missing print (holidays)."""
    ids = [*(s for s, _ in IMPLIED.values()), RATE]

    def read() -> pd.DataFrame:
        df = bq.query("SELECT series_id, date, ARRAY_AGG(value ORDER BY realtime_start DESC LIMIT 1)[OFFSET(0)] AS value "
                      "FROM `{project}.pm_lake.macro_daily` WHERE series_id IN UNNEST(@s) AND value IS NOT NULL "
                      "GROUP BY series_id, date", {"s": ids})
        wide = df.assign(date=pd.to_datetime(df["date"])).pivot(index="date", columns="series_id", values="value")
        return wide.sort_index().ffill().reset_index()

    return _cached("implied_indices", read, refresh)
