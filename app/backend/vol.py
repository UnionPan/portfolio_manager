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
from dataclasses import dataclass
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from core import volmonitor as mon

CACHE_SECONDS = 30 * 60  # bars and forecasts change once a day; Refresh reloads on demand


@dataclass(frozen=True)
class Frames:
    universe: pd.DataFrame
    real: pd.DataFrame          # core.volmonitor.realized
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    scores: pd.DataFrame        # core.volmonitor.model_scores (backtest QLIKE)
    live: pd.DataFrame          # pm_ml.forecast_scores (published forecasts, graded)
    loaded_at: dt.datetime
    monotonic: float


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
        return Frames(universe=got["universe"], real=mon.realized(got["daily_bars"]),
                      forecasts=got["forecasts"], backtest=got["backtest"],
                      scores=mon.model_scores(got["backtest"]), live=got["forecast_scores"],
                      loaded_at=dt.datetime.now(dt.UTC), monotonic=self._clock())


def _frames_or_503(data: VolData) -> Frames:
    try:
        return data.frames()
    except Exception as exc:  # BigQuery down, credentials expired, table missing
        raise HTTPException(status_code=503, detail=f"volatility data unavailable: {exc}") from exc


def _day(ts: Any) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


def overview(f: Frames, weights: dict[str, float]) -> dict[str, Any]:
    champ = mon.champion_variant(f.forecasts)
    champ_rows = f.forecasts[f.forecasts["variant"] == champ]
    latest = champ_rows[champ_rows["as_of"] == champ_rows["as_of"].max()]
    live = mon.live_summary(f.live)
    models = []
    for name in sorted(f.backtest["model"].unique()):
        models.append({"name": name, "is_champion": name == champ, "is_baseline": name == mon.BASELINE,
                       "qlike_backtest": round(float(f.scores.loc["", name]), 4),
                       "live": live["by_variant"].get(name)})
    table = mon.universe_table(f.universe, f.real, f.forecasts, f.scores, weights)
    held = {s for s, w in weights.items() if s != "CASH" and w}
    return {
        "horizon": mon.HORIZON,
        "data_date": _day(f.real["date"].max()),
        "forecast_date": _day(latest["as_of"].max()) if not latest.empty else None,
        "loaded_at": f.loaded_at.isoformat(timespec="seconds"),
        "champion": None if latest.empty else {
            "variant": champ, "model_name": str(latest["model_name"].iloc[0]),
            "model_version": str(latest["model_version"].iloc[0])},
        "models": models,
        "backtest": {"run_id": str(f.backtest["run_id"].iloc[0]) if len(f.backtest) else None,
                     "start": _day(f.backtest["date"].min()), "end": _day(f.backtest["date"].max())},
        "rows": mon.records(table),
        "live_daily": live["daily"],
        "live_window": live["window"],
        "held_outside_universe": sorted(held - set(f.universe["symbol"])),
    }


def ticker(f: Frames, symbol: str) -> dict[str, Any]:
    symbol = symbol.upper()
    meta = f.universe[f.universe["symbol"] == symbol]
    if meta.empty:
        raise HTTPException(status_code=404, detail=f"{symbol} is not in the trading universe")
    series = mon.ticker_series(symbol, f.real, f.backtest, f.forecasts)
    scores = f.scores.loc[symbol].dropna() if symbol in f.scores.index else pd.Series(dtype=float)
    return {
        "symbol": symbol, "name": meta["name"].iloc[0], "sector": meta["sector"].iloc[0],
        "horizon": mon.HORIZON, "champion": mon.champion_variant(f.forecasts),
        "qlike": {k: round(float(v), 4) for k, v in scores.items()},
        "points": mon.records(series),
    }


def register(app: FastAPI, data: VolData, weights: Callable[[], dict[str, float]]) -> None:
    def safe_weights() -> dict[str, float]:
        try:
            return {k: float(v) for k, v in weights().items()}
        except Exception:  # no positions file: the tab still works, just without weights
            return {}

    @app.get("/api/vol/overview")
    def vol_overview() -> dict[str, Any]:
        return overview(_frames_or_503(data), safe_weights())

    @app.get("/api/vol/ticker/{symbol}")
    def vol_ticker(symbol: str) -> dict[str, Any]:
        return ticker(_frames_or_503(data), symbol)

    @app.post("/api/vol/refresh")
    def vol_refresh() -> dict[str, Any]:
        data.refresh()
        return {"ok": True}
