"""Volatility tab endpoints: forecast vs realized for the trading universe.

    GET  /api/vol/overview          universe table, model scores, data freshness
    GET  /api/vol/ticker/{symbol}   per-session series for one symbol
    POST /api/vol/refresh           drop the cache; the next call reloads

Daily bars and the universe catalog come from BigQuery (core.bq). The forecasts for
every horizon come from one registered model's @champion, served in this process
(app/backend/serving.py), next to the EWMA baseline; their history is the champion's
training-run backtest (walk-forward forecasts, every candidate model and horizon). Loading takes
a few seconds, so it is cached for CACHE_SECONDS. Everything here is read-only.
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

from app.backend.serving import ModelServer, ServingError
from core import conventions as cv
from core import volmodels as vm
from core import volmonitor as mon

CACHE_SECONDS = 30 * 60  # bars and forecasts change once a day; Refresh reloads on demand
MODEL_NAME = "vol-har"   # one registered model for every horizon (vol_pipeline.settings.MODEL_NAME)
BACKTEST_ARTIFACT = "backtest/predictions.parquet"
INPUT_SESSIONS = 60      # bars per symbol the model gets: the latest features need about a month


def ewma_forecasts(daily: pd.DataFrame, session: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """The RiskMetrics EWMA baseline's forecasts made at `session`'s close."""
    ds = vm.har_features(vm.daily_variance(daily), horizon)
    ds["forecast_var"] = vm.ewma_forecast(ds)
    last = ds[ds["date"] == session].dropna(subset=[*vm.FEATURES, "forecast_var"])
    out = last[["symbol", "date", *vm.FEATURES, "forecast_var"]].reset_index(drop=True)
    out["forecast_vol"] = vm.annualized_vol(out["forecast_var"], horizon)
    return out.assign(model_name="ewma", model_version="", variant="ewma")


class ServedSource:
    """What the tab reads: bars and the universe from BigQuery, forecasts and the backtest from the
    served champion. When it can't be served there are no forecasts (status() says why)."""

    def __init__(self, server: ModelServer | None = None, horizons: tuple[int, ...] = cv.HORIZONS) -> None:
        self.server = server or ModelServer()
        self.horizons = horizons

    def daily_bars(self) -> pd.DataFrame:
        from core import bq
        return bq.daily_bars()

    def universe(self) -> pd.DataFrame:
        from core import bq
        return bq.universe()

    def forecasts(self, daily: pd.DataFrame) -> pd.DataFrame:
        """The champion's forecast for each horizon at the latest session, next to EWMA's."""
        session = daily["date"].max()
        parts = []
        try:
            served = self.server.champion(MODEL_NAME)
        except ServingError:
            served = None
        days = pd.Series(daily["date"].unique()).nlargest(INPUT_SESSIONS)
        recent = daily[daily["date"].isin(days)].reset_index(drop=True)
        for h in self.horizons if served is not None else ():
            preds = served.model.predict(recent, params={"horizon": h}).drop(columns="horizon")
            champ = preds[(preds["date"] == session) & preds["forecast_var"].notna()]
            variant = f"har_{served.tags['pooling']}" if "pooling" in served.tags else served.name
            parts += [champ.assign(model_name=served.name, model_version=served.version, variant=variant, horizon=h),
                      ewma_forecasts(daily, session, h).assign(horizon=h)]
        if not parts:
            return pd.DataFrame(columns=["symbol", "as_of", "variant", "forecast_var", "horizon", "lag"])
        out = pd.concat(parts, ignore_index=True).rename(columns={"date": "as_of"})
        return out.assign(as_of=pd.to_datetime(out["as_of"]), lag=cv.LAG, created_at=pd.Timestamp.now(tz="UTC"))

    def backtest(self) -> pd.DataFrame:
        """The served champion's training-run backtest, every horizon (cached with the model version)."""
        try:
            bt = pd.read_parquet(self.server.run_artifact(MODEL_NAME, BACKTEST_ARTIFACT))
        except ServingError:
            return pd.DataFrame(columns=["symbol", "date", "model", "forecast_var", "target_var", "horizon", "lag"])
        return bt.assign(date=pd.to_datetime(bt["date"]).astype("datetime64[ns]"))

    def status(self) -> dict[str, Any]:
        return self.server.status()


@dataclass
class Frames:
    """Everything loaded from BigQuery, plus per-horizon views built on first use."""

    universe: pd.DataFrame
    daily: pd.DataFrame
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    serving: dict[str, Any]     # per model: version served, from mlflow or the local cache, last error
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
                    scores=mon.model_scores(bt) if len(bt) else pd.DataFrame())
            return self.views[horizon]


@dataclass(frozen=True)
class View:
    horizon: int
    real: pd.DataFrame          # core.volmonitor.realized for this horizon
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    scores: pd.DataFrame        # core.volmonitor.model_scores (backtest QLIKE)


class VolData:
    """Loads and caches what the Volatility tab shows. `loader` is anything with daily_bars(),
    universe(), forecasts(daily), backtest() and optionally status() (ServedSource by default)."""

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
        if self._loader is None:
            self._loader = ServedSource()
        loader = self._loader
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {name: pool.submit(getattr(loader, name)) for name in ("daily_bars", "universe", "backtest")}
            got = {name: job.result() for name, job in jobs.items()}
        status = getattr(loader, "status", dict)
        return Frames(universe=got["universe"], daily=got["daily_bars"], forecasts=loader.forecasts(got["daily_bars"]),
                      backtest=got["backtest"], serving=status(), loaded_at=dt.datetime.now(dt.UTC),
                      monotonic=self._clock())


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
    models = []
    for name in sorted(v.backtest["model"].unique()) if len(v.backtest) else []:
        models.append({"name": name, "is_champion": name == champ, "is_baseline": name == mon.BASELINE,
                       "qlike_backtest": round(float(v.scores.loc["", name]), 4)})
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
        "serving": f.serving.get(MODEL_NAME),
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
        "theme": meta["theme"].iloc[0] if "theme" in meta and pd.notna(meta["theme"].iloc[0]) else None,
        "horizon": horizon, "lag": cv.LAG, "champion": mon.champion_variant(v.forecasts),
        "qlike": {k: round(float(x), 4) for k, x in scores.items()},
        "points": mon.records(series),
    }


def champion_variance(data: VolData, horizon: int = 21) -> Callable[[str], float | None]:
    """symbol -> the served champion's forecast variance over the next `horizon` sessions at the
    latest session, or None (not served, not in the universe, or the data not loadable)."""
    def get(symbol: str) -> float | None:
        try:
            f = data.frames().forecasts
        except Exception:
            return None
        champ = mon.champion_variant(f) if len(f) else None
        rows = f[(f["symbol"] == symbol) & (f["horizon"] == horizon) & (f["variant"] == champ)]
        rows = rows[rows["forecast_var"].notna()]
        return float(rows.sort_values("as_of")["forecast_var"].iloc[-1]) if len(rows) else None

    return get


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
