"""Volatility tab endpoints: forecast vs realized for the trading universe.

    GET  /api/vol/overview          universe table, model scores, data freshness
    GET  /api/vol/ticker/{symbol}   per-session series for one symbol
    POST /api/vol/refresh           drop the cache; the next call reloads

Data comes from BigQuery (core.bq): the vol pipeline's published forecasts and
backtest, the daily bars and the universe catalog. Loading takes a few
seconds, so it is cached for CACHE_SECONDS. Everything here is read-only.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from core import conventions as cv
from core import volmonitor as mon

CACHE_SECONDS = 30 * 60  # bars and forecasts change once a day; Refresh reloads on demand


@dataclass
class Frames:
    """Everything loaded from BigQuery, plus per-horizon views built on first use."""

    universe: pd.DataFrame
    daily: pd.DataFrame
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    live: pd.DataFrame          # pm_ml.forecast_scores
    loaded_at: dt.datetime
    monotonic: float
    views: dict[int, View] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def horizons(self) -> list[int]:
        """Horizons with current-convention forecasts or a backtest."""
        have = set(mon.select_lag(self.forecasts, cv.LAG)["horizon"].dropna().astype(int))
        have |= set(mon.select_lag(self.backtest, cv.LAG)["horizon"].dropna().astype(int))
        return sorted(h for h in have if h in cv.HORIZONS)

    def view(self, horizon: int) -> View:
        with self.lock:
            if horizon not in self.views:
                bt = mon.select(self.backtest, horizon, cv.LAG)
                self.views[horizon] = View(
                    horizon=horizon, real=mon.realized(self.daily, horizon, cv.LAG),
                    forecasts=mon.select(self.forecasts, horizon, cv.LAG), backtest=bt,
                    scores=mon.model_scores(bt) if len(bt) else pd.DataFrame(),
                    live=mon.select(self.live, horizon, cv.LAG))
            return self.views[horizon]


@dataclass(frozen=True)
class View:
    horizon: int
    real: pd.DataFrame          # core.volmonitor.realized for this horizon
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    scores: pd.DataFrame        # core.volmonitor.model_scores (backtest QLIKE)
    live: pd.DataFrame


class VolData:
    """Loads and caches what the Volatility tab shows. `loader` is anything with
    daily_bars(), universe(), forecasts(), backtest() and forecast_scores() (core.bq by default)."""

    def __init__(self, loader: Any = None, ttl: float = CACHE_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._loader = loader
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()
        self._frames: Frames | None = None

    def frames(self) -> Frames:
        with self._lock:  # one load at a time; concurrent callers wait for it
            if self._frames is None or self._clock() - self._frames.monotonic > self._ttl:
                self._frames = self._load()
            return self._frames

    def refresh(self) -> None:
        with self._lock:
            self._frames = None

    def _load(self) -> Frames:
        loader = self._loader
        if loader is None:
            from core import bq as loader
        with ThreadPoolExecutor(max_workers=5) as pool:
            jobs = {name: pool.submit(getattr(loader, name))
                    for name in ("daily_bars", "universe", "forecasts", "backtest", "forecast_scores")}
            got = {name: job.result() for name, job in jobs.items()}
        return Frames(universe=got["universe"], daily=got["daily_bars"], forecasts=got["forecasts"],
                      backtest=got["backtest"], live=got["forecast_scores"],
                      loaded_at=dt.datetime.now(dt.UTC), monotonic=self._clock())


def _frames_or_503(data: VolData) -> Frames:
    try:
        return data.frames()
    except Exception as exc:  # BigQuery down, credentials expired, table missing
        raise HTTPException(status_code=503, detail=f"volatility data unavailable: {exc}") from exc


def _horizon(f: Frames, horizon: int) -> int:
    if horizon not in cv.HORIZONS:
        raise HTTPException(status_code=400, detail=f"horizon must be one of {list(cv.HORIZONS)}")
    return horizon


def _day(ts: Any) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


def overview(f: Frames, weights: dict[str, float], horizon: int = cv.DEFAULT_HORIZON) -> dict[str, Any]:
    v = f.view(horizon)
    champ = mon.champion_variant(v.forecasts)
    champ_rows = v.forecasts[v.forecasts["variant"] == champ]
    latest = champ_rows[champ_rows["as_of"] == champ_rows["as_of"].max()]
    live = mon.live_summary(v.live)
    models = []
    for name in sorted(v.backtest["model"].unique()) if len(v.backtest) else []:
        models.append({"name": name, "is_champion": name == champ, "is_baseline": name == mon.BASELINE,
                       "qlike_backtest": round(float(v.scores.loc["", name]), 4),
                       "live": live["by_variant"].get(name)})
    table = mon.universe_table(f.universe, v.real, v.forecasts, v.scores, weights, horizon=horizon)
    held = {s for s, w in weights.items() if s != "CASH" and w}
    return {
        "horizon": horizon, "lag": cv.LAG, "horizons": f.horizons(),
        "data_date": _day(v.real["date"].max()),
        "forecast_date": _day(latest["as_of"].max()) if not latest.empty else None,
        "loaded_at": f.loaded_at.isoformat(timespec="seconds"),
        "champion": None if latest.empty else {
            "variant": champ, "model_name": str(latest["model_name"].iloc[0]),
            "model_version": str(latest["model_version"].iloc[0])},
        "models": models,
        "backtest": {"run_id": str(v.backtest["run_id"].iloc[0]) if len(v.backtest) else None,
                     "start": _day(v.backtest["date"].min()) if len(v.backtest) else None,
                     "end": _day(v.backtest["date"].max()) if len(v.backtest) else None},
        "rows": mon.records(table),
        "held_outside_universe": sorted(held - set(f.universe["symbol"])),
        "live_daily": live["daily"],
        "live_window": live["window"],
    }


def ticker(f: Frames, symbol: str, horizon: int = cv.DEFAULT_HORIZON) -> dict[str, Any]:
    v = f.view(horizon)
    symbol = symbol.upper()
    meta = f.universe[f.universe["symbol"] == symbol]
    if meta.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} is not in the trading universe")
    series = mon.ticker_series(symbol, v.real, v.backtest, v.forecasts, horizon=horizon)
    scores = v.scores.loc[symbol].dropna() if symbol in v.scores.index else pd.Series(dtype=float)
    return {
        "symbol": symbol, "name": meta["name"].iloc[0], "sector": meta["sector"].iloc[0],
        "horizon": horizon, "lag": cv.LAG, "champion": mon.champion_variant(v.forecasts),
        "qlike": {k: round(float(x), 4) for k, x in scores.items()},
        "points": mon.records(series),
    }


def register(app: FastAPI, data: VolData, weights: Callable[[], dict[str, float]]) -> None:
    def safe_weights() -> dict[str, float]:
        try:
            return {k: float(v) for k, v in weights().items()}
        except Exception:  # no positions file: the tab still works, just without weights
            return {}

    @app.get("/api/vol/overview")
    def vol_overview(horizon: int = cv.DEFAULT_HORIZON) -> dict[str, Any]:
        f = _frames_or_503(data)
        return overview(f, safe_weights(), _horizon(f, horizon))

    @app.get("/api/vol/ticker/{symbol}")
    def vol_ticker(symbol: str, horizon: int = cv.DEFAULT_HORIZON) -> dict[str, Any]:
        f = _frames_or_503(data)
        return ticker(f, symbol, _horizon(f, horizon))

    @app.post("/api/vol/refresh")
    def vol_refresh() -> dict[str, Any]:
        data.refresh()
        return {"ok": True}
