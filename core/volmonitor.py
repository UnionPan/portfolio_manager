"""Forecast vs realized volatility, for the dashboard's Volatility tab.

    r = realized(daily_bars)                        # per symbol and session
    universe_table(universe, r, forecasts, backtest, weights)
    ticker_series("NVDA", r, backtest, forecasts)
    live_summary(forecast_scores)                   # how published forecasts did

Inputs are what the pipeline publishes (core.bq): daily bars, the latest
training run's backtest and the published forecasts. Realized volatility uses
core.volmodels, the same definition the models are trained and scored on, so
forecast and realized compare like for like. Every vol here is annualized and
in percent; a forecast made at session t covers sessions t+1+lag .. t+lag+H (lag = 1 by convention).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core import conventions as cv
from core import volmodels as vm

HORIZON = cv.DEFAULT_HORIZON
BASELINE = "ewma"


def ann_pct(variance: pd.Series | float, days: int) -> pd.Series | float:
    """Total variance over `days` sessions -> annualized volatility in percent."""
    return 100 * vm.annualized_vol(variance, days)


def realized(daily: pd.DataFrame, horizon: int = HORIZON, lag: int = 0) -> pd.DataFrame:
    """symbol, date and realized vol: that session (1d), the past week and month
    (mean daily variance), and over sessions t+1+lag .. t+lag+horizon (NaN until known)."""
    ds = vm.har_features(vm.daily_variance(daily), horizon, lag=lag)
    return pd.DataFrame({
        "symbol": ds["symbol"], "date": ds["date"],
        "realized_1d": ann_pct(ds["var_d"], 1), "realized_1w": ann_pct(ds["var_w"], 1),
        "realized_1m": ann_pct(ds["var_m"], 1), "realized_next": ann_pct(ds["target"], horizon),
    })


def select_lag(df: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Rows published under one lag convention (rows without a lag used lag 0)."""
    if df.empty or "horizon" not in df:
        return df.iloc[:0]
    lags = df["lag"].fillna(0).astype(int) if "lag" in df else pd.Series(0, index=df.index)
    return df[lags == lag]


def select(df: pd.DataFrame, horizon: int, lag: int) -> pd.DataFrame:
    """Rows for one horizon and lag (rows without a lag were published with lag 0)."""
    if df.empty or "horizon" not in df:
        return df.iloc[:0]
    lags = df["lag"].fillna(0).astype(int) if "lag" in df else pd.Series(0, index=df.index)
    return df[(df["horizon"] == horizon) & (lags == lag)]


def champion_variant(forecasts: pd.DataFrame) -> str | None:
    """The model variant behind the newest published champion forecasts."""
    champ = forecasts[forecasts["variant"] != BASELINE]
    if champ.empty:
        return None
    return str(champ.sort_values(["as_of", "created_at"]).iloc[-1]["variant"])


def model_scores(backtest: pd.DataFrame) -> pd.DataFrame:
    """QLIKE per model over the whole backtest and per symbol (index: symbol, '' = all)."""
    def per_model(g: pd.DataFrame) -> pd.Series:
        return g.groupby("model").apply(lambda m: vm.qlike(m["target_var"], m["forecast_var"]))

    overall = per_model(backtest).rename("").to_frame().T
    by_symbol = backtest.groupby("symbol").apply(per_model)
    if isinstance(by_symbol, pd.Series):  # a single model unstacks to a Series
        by_symbol = by_symbol.unstack()
    return pd.concat([overall, by_symbol])


LIVE_WINDOW = 20


def live_summary(scores: pd.DataFrame, window: int = LIVE_WINDOW) -> dict[str, Any]:
    """From pm_ml.forecast_scores: QLIKE per variant over all scored sessions and
    over the last `window`, plus one point per session for a chart."""
    if scores.empty:
        return {"by_variant": {}, "daily": [], "window": window}
    sessions = np.sort(scores["as_of"].unique())
    recent = set(sessions[-window:])
    by_variant = {}
    for variant, g in scores.groupby("variant"):
        w = g[g["as_of"].isin(recent)]
        by_variant[str(variant)] = {"qlike": float(g["qlike"].mean()), "n": len(g),
                                    "sessions": int(g["as_of"].nunique()),
                                    "qlike_window": float(w["qlike"].mean()) if len(w) else None,
                                    "sessions_window": int(w["as_of"].nunique())}
    daily = scores.pivot_table(index="as_of", columns="variant", values="qlike", aggfunc="mean")
    return {"by_variant": by_variant, "daily": records(daily.reset_index()), "window": window}


def _latest(forecasts: pd.DataFrame, variant: str | None) -> pd.DataFrame:
    if variant is None:
        return pd.DataFrame(columns=["symbol", "as_of", "forecast_vol"])
    f = forecasts[forecasts["variant"] == variant]
    return f[f["as_of"] == f["as_of"].max()] if not f.empty else f


def universe_table(universe: pd.DataFrame, real: pd.DataFrame, forecasts: pd.DataFrame,
                   scores: pd.DataFrame, weights: dict[str, float] | None = None,
                   horizon: int = HORIZON) -> pd.DataFrame:
    """One row per universe symbol: position weight, today's forecasts (champion
    and EWMA), recent realized vol, and the champion's backtest QLIKE."""
    champ = champion_variant(forecasts)
    last_real = real.sort_values("date").groupby("symbol").tail(1).set_index("symbol")
    if "asset_class" in universe:  # indexes (VIX, SPX, ...) are context, not tradable or modeled
        universe = universe[universe["asset_class"] != "index"]
    out = universe.set_index("symbol")[["name", "sector"]].copy()
    out["weight"] = pd.Series(weights or {}, dtype=float)
    for col, variant in (("forecast", champ), ("ewma", BASELINE)):
        latest = _latest(forecasts, variant).set_index("symbol")
        out[col] = ann_pct(latest["forecast_var"], horizon) if "forecast_var" in latest else np.nan
    out["as_of"] = _latest(forecasts, champ).set_index("symbol")["as_of"]
    out["realized_date"] = last_real["date"]
    out["realized_1d"] = last_real["realized_1d"]
    out["realized_1w"] = last_real["realized_1w"]
    out["realized_1m"] = last_real["realized_1m"]
    out["vs_1m"] = out["forecast"] / out["realized_1m"] - 1
    out["qlike"] = scores.get(champ, np.nan)
    out["qlike_ewma"] = scores.get(BASELINE, np.nan)
    return out.reset_index()


def ticker_series(symbol: str, real: pd.DataFrame, backtest: pd.DataFrame,
                  forecasts: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Per session for one symbol: realized vol (that day, over the next HORIZON),
    each model's backtest forecast and each published forecast."""
    r = real[real["symbol"] == symbol].set_index("date")[["realized_1d", "realized_next"]]
    bt = backtest[backtest["symbol"] == symbol]
    fc = bt.pivot_table(index="date", columns="model", values="forecast_var").pipe(ann_pct, horizon)
    pub = forecasts[forecasts["symbol"] == symbol].pivot_table(index="as_of", columns="variant",
                                                               values="forecast_var").pipe(ann_pct, horizon)
    out = r.join(fc.add_prefix("backtest:"), how="left").join(pub.add_prefix("published:"), how="left")
    return out.reset_index().rename(columns={"index": "date"})


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-ready rows: dates as YYYY-MM-DD, NaN as None, floats rounded."""
    rows = []
    for row in df.to_dict(orient="records"):
        clean = {}
        for k, v in row.items():
            if v is None or (not isinstance(v, str) and pd.api.types.is_scalar(v) and pd.isna(v)):
                v = None
            elif isinstance(v, pd.Timestamp):
                v = v.strftime("%Y-%m-%d")
            elif hasattr(v, "isoformat"):
                v = v.isoformat()
            elif isinstance(v, float | np.floating):
                v = round(float(v), 4)
            elif isinstance(v, np.integer):
                v = int(v)
            clean[k] = v
        rows.append(clean)
    return rows
