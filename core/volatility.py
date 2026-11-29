"""Realized volatility from 1-minute bars, and the HAR-RV dataset built on it.

    rv = realized_variance(store.bars(start="2026-08-01"))       # one row per symbol-day
    ds = har_dataset(rv, horizon=3)                               # features + 3-day target

Realized variance (RV) for a day is the sum of squared log returns sampled every
`sample` (5 minutes by default, a common compromise between using more data and
avoiding bid-ask bounce). The overnight gap, log(open / previous close), is kept
separately: it is where earnings and macro jumps land, so the position-risk
target includes it by default.

HAR-RV (Corsi 2009) forecasts future variance from today's, the past week's and
the past month's average variance: a linear regression that is hard to beat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.volmodels import daily_variance

TRADING_DAYS = 252


def realized_variance(bars: pd.DataFrame, sample: str = "5min", *, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per symbol and trading day: open, close, intraday RV, returns used, overnight return.

    `bars` needs columns symbol, dt, ts (bar start, UTC), open, close, as
    returned by `core.store.bars`. The first sampled price is the day's first
    open, then the close at the end of each `sample` interval.

    Minute bars are raw prices, so an overnight return computed from them is wrong
    across a split (an 8-for-1 split reads as a -88% gap). Pass `daily`, the
    split-adjusted daily bars (`core.store.daily_bars`), and the overnight return
    comes from those instead, as in the vol models (core.volmodels.daily_variance).
    """
    need = {"symbol", "dt", "ts", "open", "close"}
    missing = need - set(bars.columns)
    if missing:
        raise ValueError(f"bars is missing columns: {sorted(missing)}")
    rows = []
    for (symbol, dt), g in bars.sort_values("ts").groupby(["symbol", "dt"], sort=True):
        end_times = pd.to_datetime(g["ts"], utc=True) + pd.Timedelta(minutes=1)
        closes = pd.Series(g["close"].to_numpy(dtype=float), index=end_times)
        start = end_times.iloc[0] - pd.Timedelta(minutes=1)
        grid = closes.resample(sample, label="right", closed="right", origin=start).last().dropna()
        path = np.concatenate([[float(g["open"].iloc[0])], grid.to_numpy()])
        r = np.diff(np.log(path))
        rows.append({
            "symbol": symbol, "dt": pd.Timestamp(dt),
            "open": float(g["open"].iloc[0]), "close": float(g["close"].iloc[-1]),
            "rv": float(np.sum(r ** 2)), "n_returns": len(r),
        })
    out = pd.DataFrame(rows, columns=["symbol", "dt", "open", "close", "rv", "n_returns"])
    if daily is None:
        prev_close = out.groupby("symbol")["close"].shift(1)
        out["overnight_ret"] = np.log(out["open"] / prev_close)
        return out
    adjusted = daily_variance(daily)[["symbol", "date", "overnight_ret"]].rename(columns={"date": "dt"})
    return out.merge(adjusted, on=["symbol", "dt"], how="left")


def har_dataset(rv: pd.DataFrame, horizon: int = 3, *, include_overnight: bool = True,
                week: int = 5, month: int = 22) -> pd.DataFrame:
    """HAR-RV features and a forward-variance target, per symbol.

    Daily variance is intraday RV plus the squared overnight return when
    `include_overnight` (the risk you carry holding a position across closes).
    Columns added:
      var_d     today's variance
      var_w     mean of the last `week` days
      var_m     mean of the last `month` days
      target    total variance over the next `horizon` days (what to forecast)
    Rows without a full month of history or a full forward window are NaN in
    the affected columns; drop them before fitting.
    """
    df = rv.sort_values(["symbol", "dt"]).copy()
    var = df["rv"]
    if include_overnight:
        var = var + df["overnight_ret"].fillna(0.0) ** 2
    df["var_d"] = var
    g = df.groupby("symbol")["var_d"]
    df["var_w"] = g.transform(lambda s: s.rolling(week, min_periods=week).mean())
    df["var_m"] = g.transform(lambda s: s.rolling(month, min_periods=month).mean())
    df["target"] = g.transform(
        lambda s: s[::-1].rolling(horizon, min_periods=horizon).sum()[::-1].shift(-1))
    return df.reset_index(drop=True)


def annualized_vol(variance: pd.Series | float, days: int = 1) -> pd.Series | float:
    """Convert variance over `days` trading days to annualized volatility."""
    return np.sqrt(variance * TRADING_DAYS / days)
