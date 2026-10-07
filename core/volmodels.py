"""Volatility forecasting on daily bars: an EWMA baseline and HAR models.

    v = daily_variance(store.daily_bars(start="2016-01-01"))   # one row per symbol-day
    ds = har_features(v, horizon=3)                             # features + 3-day target
    preds = walk_forward(ds, fit_har, start="2020-01-01")       # purged out-of-sample
    qlike(preds["target"], preds["forecast"])
    forecast_latest(fit_har(ds, sectors), recent_daily_bars)    # next 3 days, per symbol

Daily variance = Garman-Klass intraday variance from the session's OHLC plus
the squared overnight return (previous close to open), so the total covers
the risk of holding across closes. HAR (Corsi 2009) regresses log future
variance on log variance today, over the past week and the past month.

A day's variance is unknown (NaN) when it cannot be measured: the first day
of a history, the first day after a break of more than a week (trading halts,
suspensions), or a bar with a bad print. Bars before a symbol's history_start
(a SPAC trading as a cash trust before its merger) are dropped up front with
trim_history. Every rolling window that touches an
unknown day is NaN too, so no feature or target spans a halt or a bad tick.

Three ways to fit HAR:
    fit_har(..., pooling="stock")    one regression per stock (enough data:
                                     ~10 years of daily bars per name)
    fit_har(..., pooling="shrunk")   per stock, pulled toward its sector's
                                     coefficients by w = n / (n + k)
    fit_har(..., pooling="sector")   one regression per sector
Stocks with too little history fall back to their sector, then to all stocks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS = 252
GK_K = 2 * np.log(2) - 1
VAR_FLOOR = 1e-8          # ~0.01% daily vol; keeps logs finite on flat days
MAX_GAP_DAYS = 7          # a longer break between bars (halt, suspension) resets
MAX_WICK = 1.0            # high/low > e times beyond the open-close body: bad print
FEATURES = ("var_d", "var_w", "var_m")
MIN_OBS = 250             # a stock needs ~1 year of rows for its own regression
SHRINK_K = 500            # rows at which a stock's own fit gets half the weight


# ---------------------------------------------------------------------- #
# Variance and features
# ---------------------------------------------------------------------- #


def daily_variance(daily: pd.DataFrame) -> pd.DataFrame:
    """Per symbol and date: overnight return, Garman-Klass variance, and total.

    `daily` needs symbol, date, open, high, low, close (split-adjusted, as in
    store.daily_bars) and optionally volume. Rows with non-positive prices or
    zero volume (no trades: halts, suspensions) are dropped. `var` is NaN on
    days it cannot be measured (see the module docstring).
    """
    need = ["symbol", "date", "open", "high", "low", "close"]
    if missing := set(need) - set(daily.columns):
        raise ValueError(f"daily bars missing columns: {sorted(missing)}")
    df = daily[need + (["volume"] if "volume" in daily.columns else [])].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    if "volume" in df.columns:
        df = df[df["volume"] > 0]
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    g = df.groupby("symbol")
    after_gap = g["date"].diff() > pd.Timedelta(days=MAX_GAP_DAYS)
    df["overnight_ret"] = np.log(df["open"] / g["close"].shift(1)).mask(after_gap)

    body_hi = np.maximum(df["open"], df["close"])
    body_lo = np.minimum(df["open"], df["close"])
    up, down = np.log(df["high"] / body_hi), np.log(body_lo / df["low"])
    # IPO days print the offer price as the open, outside the day's range
    bad = (np.minimum(up, down) < -1e-6) | (np.maximum(up, down) > MAX_WICK)
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    df["gk"] = (0.5 * hl ** 2 - GK_K * co ** 2).clip(lower=0.0).mask(bad)
    df["var"] = (df["gk"] + df["overnight_ret"] ** 2).clip(lower=VAR_FLOOR)
    return df[["symbol", "date", "close", "overnight_ret", "gk", "var"]]


def trim_history(daily: pd.DataFrame, history_start: Any) -> pd.DataFrame:
    """Drop each symbol's bars before its history_start (a mapping or Series symbol -> date;
    missing or null = keep everything). Used for SPACs, which traded as a cash trust
    pinned near $10 before becoming the company (universe catalog, history_start)."""
    starts = pd.Series(history_start, dtype="object").dropna() if history_start is not None else pd.Series(dtype="object")
    if starts.empty:
        return daily
    start = pd.to_datetime(daily["symbol"].map(starts))
    keep = start.isna() | (pd.to_datetime(daily["date"]) >= start)
    return daily[keep.to_numpy()]


def har_features(var: pd.DataFrame, horizon: int = 3, *, week: int = 5,
                 month: int = 22, lag: int = 0) -> pd.DataFrame:
    """Add var_d / var_w / var_m (today, 5-day and 22-day means) and `target`,
    the total variance over sessions t+1+lag .. t+lag+horizon. Incomplete rows are NaN.

    lag = 1 is the portfolio engine's convention (docs/portfolio-engine.md):
    decide with data through session t, trade at the close of t+1, hold
    through t+1+horizon."""
    df = var.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
    g = df.groupby("symbol")["var"]
    df["var_d"] = df["var"]
    df["var_w"] = g.transform(lambda s: s.rolling(week, min_periods=week).mean())
    df["var_m"] = g.transform(lambda s: s.rolling(month, min_periods=month).mean())
    df["target"] = g.transform(
        lambda s: s[::-1].rolling(horizon, min_periods=horizon).sum()[::-1].shift(-1 - lag))
    df.attrs["horizon"] = horizon
    df.attrs["lag"] = lag
    return df


def annualized_vol(variance: pd.Series | float, days: int) -> pd.Series | float:
    """Variance over `days` trading days -> annualized volatility."""
    return np.sqrt(variance * TRADING_DAYS / days)


def forecast_latest(fit: HarFit, daily: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    """Each symbol's forecast from its latest day with complete features.

    Returns symbol, date (the last session used), the features, forecast_var
    (total variance over the next `horizon` sessions) and forecast_vol
    (annualized). Needs ~a month of daily bars per symbol; symbols the fit
    has no coefficients for get NaN.
    """
    ds = har_features(daily_variance(daily), horizon)
    last = ds.dropna(subset=list(FEATURES)).groupby("symbol").tail(1)
    out = last[["symbol", "date", *FEATURES]].reset_index(drop=True)
    out["forecast_var"] = fit.predict(out).to_numpy()
    out["forecast_vol"] = annualized_vol(out["forecast_var"], horizon)
    return out


# ---------------------------------------------------------------------- #
# Loss
# ---------------------------------------------------------------------- #


def qlike(y: pd.Series | np.ndarray, f: pd.Series | np.ndarray) -> float:
    """QLIKE loss for variance forecasts: mean(y/f - log(y/f) - 1), 0 is perfect.

    Robust to noise in the realized-variance proxy (Patton 2011) and, unlike
    MSE, not dominated by a handful of crash days.
    """
    y = np.maximum(np.asarray(y, dtype=float), VAR_FLOOR)
    f = np.maximum(np.asarray(f, dtype=float), VAR_FLOOR)
    r = y / f
    return float(np.mean(r - np.log(r) - 1.0))


# ---------------------------------------------------------------------- #
# Models
# ---------------------------------------------------------------------- #


def ewma_forecast(ds: pd.DataFrame, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA: sigma2_t = lam * sigma2_{t-1} + (1 - lam) * var_t,
    forecast over the horizon = horizon * sigma2_t. Causal (uses data <= t)."""
    horizon = ds.attrs.get("horizon", 3)
    s2 = ds.groupby("symbol")["var"].transform(
        lambda s: s.ewm(alpha=1 - lam, adjust=False).mean())
    return horizon * s2


@dataclass(frozen=True)
class HarFit:
    """Coefficients per symbol: log(target) ~ b0 + b_d log var_d + b_w log var_w
    + b_m log var_m, times a smearing factor that undoes the log's bias."""

    coefs: pd.DataFrame  # symbol, b0, b_d, b_w, b_m, smear, n_obs, method
    pooling: str

    def predict(self, ds: pd.DataFrame) -> pd.Series:
        m = ds[["symbol", *FEATURES]].merge(self.coefs, on="symbol", how="left")
        x = np.log(np.maximum(m[list(FEATURES)].to_numpy(dtype=float), VAR_FLOOR))
        b = m[["b_d", "b_w", "b_m"]].to_numpy(dtype=float)
        pred = np.exp(m["b0"].to_numpy(dtype=float) + np.sum(x * b, axis=1)) * m["smear"].to_numpy()
        return pd.Series(pred, index=ds.index)


def _design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = np.log(np.maximum(df[list(FEATURES)].to_numpy(dtype=float), VAR_FLOOR))
    y = np.log(np.maximum(df["target"].to_numpy(dtype=float), VAR_FLOOR))
    return np.column_stack([np.ones(len(x)), x]), y


def _ols(df: pd.DataFrame) -> np.ndarray:
    xmat, y = _design(df)
    beta, *_ = np.linalg.lstsq(xmat, y, rcond=None)
    return beta


def _smear(df: pd.DataFrame, beta: np.ndarray) -> float:
    xmat, y = _design(df)
    return float(np.mean(np.exp(y - xmat @ beta)))


def fit_har(train: pd.DataFrame, sectors: dict[str, str] | None = None, *,
            pooling: str = "shrunk", min_obs: int = MIN_OBS,
            shrink_k: float = SHRINK_K) -> HarFit:
    """Fit HAR on complete training rows. `sectors` maps symbol -> sector
    (needed for 'shrunk' and 'sector'; missing symbols share one group)."""
    if pooling not in ("stock", "shrunk", "sector"):
        raise ValueError("pooling must be 'stock', 'shrunk' or 'sector'")
    df = train.dropna(subset=[*FEATURES, "target"])
    if df.empty:
        raise ValueError("no complete training rows")
    sectors = sectors or {}
    sector_of = df["symbol"].map(lambda s: sectors.get(s, "_all"))
    global_beta = _ols(df)
    sector_beta = {sec: _ols(g) if len(g) >= min_obs else global_beta
                   for sec, g in df.groupby(sector_of)}
    # A stock with too little history borrows its sector's smearing factor along with
    # its coefficients: estimated from a handful of residuals it is mostly noise.
    sector_smear = {sec: _smear(g, sector_beta[sec]) for sec, g in df.groupby(sector_of)}

    rows = []
    for sym, g in df.groupby("symbol"):
        n = len(g)
        sec = sectors.get(sym, "_all")
        sec_b = sector_beta.get(sec, global_beta)
        if pooling == "sector" or n < min_obs:
            beta, method = sec_b, "sector" if pooling == "sector" else "fallback-sector"
        elif pooling == "stock":
            beta, method = _ols(g), "stock"
        else:
            w = n / (n + shrink_k)
            beta, method = w * _ols(g) + (1 - w) * sec_b, "shrunk"
        smear = sector_smear.get(sec, _smear(g, beta)) if n < min_obs else _smear(g, beta)
        rows.append({"symbol": sym, "b0": beta[0], "b_d": beta[1], "b_w": beta[2],
                     "b_m": beta[3], "smear": smear, "n_obs": n, "method": method})
    return HarFit(pd.DataFrame(rows), pooling)


# ---------------------------------------------------------------------- #
# Purged walk-forward evaluation
# ---------------------------------------------------------------------- #


def walk_forward(ds: pd.DataFrame, fit: Callable[[pd.DataFrame], HarFit] | None,
                 start: str | pd.Timestamp, *, step: int = 21,
                 horizon: int | None = None, lag: int | None = None) -> pd.DataFrame:
    """Out-of-sample forecasts, refitting every `step` trading days.

    Each test block starts at session T; the model is fit only on rows whose
    target window ends before T (date <= T - horizon - lag - 1 sessions), so
    no training label overlaps the test period. `fit=None` evaluates EWMA, which
    needs no fitting. Returns symbol, date, target, forecast for test rows.
    """
    horizon = horizon or ds.attrs.get("horizon", 3)
    lag = ds.attrs.get("lag", 0) if lag is None else lag
    dates = np.sort(ds["date"].unique())
    start_i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(start))))
    complete = ds.dropna(subset=[*FEATURES, "target"])
    ewma = ewma_forecast(ds) if fit is None else None
    out = []
    for i in range(start_i, len(dates), step):
        block = dates[i:i + step]
        test = complete[complete["date"].isin(block)]
        if test.empty:
            continue
        if fit is None:
            f = ewma.loc[test.index]
        else:
            cutoff = dates[i - horizon - lag - 1]
            model = fit(complete[complete["date"] <= cutoff])
            f = model.predict(test)
        out.append(pd.DataFrame({"symbol": test["symbol"], "date": test["date"],
                                 "target": test["target"], "forecast": f.to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["symbol", "date", "target", "forecast"])


def score(preds: pd.DataFrame, sectors: dict[str, str] | None = None) -> dict[str, float]:
    """QLIKE overall and per sector, plus the mean forecast bias (f / y)."""
    p = preds.dropna(subset=["target", "forecast"])
    out = {"qlike": qlike(p["target"], p["forecast"]),
           "bias": float(np.median(p["forecast"] / np.maximum(p["target"], VAR_FLOOR))),
           "n": float(len(p))}
    if sectors:
        for sec, g in p.groupby(p["symbol"].map(lambda s: sectors.get(s, "Other"))):
            out[f"qlike_{sec}"] = qlike(g["target"], g["forecast"])
    return out
