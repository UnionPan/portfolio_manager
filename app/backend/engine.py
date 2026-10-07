"""Optimizer tab endpoints: the portfolio engine (core/engine) on the current book.

    GET  /api/engine/options    model registries, horizons, sectors and the default spec
    POST /api/engine/decide     a proposal for a spec, explained name by name
    POST /api/engine/refresh    drop the cached market data; the next call reloads

Proposals only: nothing here can place an order. Market data (bars, dividends,
universe, quotes) comes from BigQuery and is cached for CACHE_SECONDS together
with the Engine, so model fits are reused across requests. The live check of
the engine's reported risk (pm_ml.risk_scores) is read alongside, if present.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from core import conventions as cv
from core.engine import Engine, LongOnly, LongShort, MarketData, PortfolioSpec, Universe, options
from core.engine import backtest as bt
from core.engine.optimize import InfeasibleSpecError

CACHE_SECONDS = 30 * 60
NOTE = "Proposal only: nothing is sent to a broker. Review it, then trade it yourself if you agree."


class UniverseIn(BaseModel):
    mode: Literal["held", "sectors", "all"] = "held"
    sectors: list[str] = Field(default_factory=list)
    top_n: int | None = Field(default=None, ge=2, le=500)
    include_held: bool = True


class ConstraintsIn(BaseModel):
    kind: Literal["long_short", "long_only"] = "long_short"
    gross: float = Field(default=1.5, gt=0, le=5)
    net_min: float = Field(default=0.0, ge=-2, le=2)
    net_max: float = Field(default=1.0, ge=-2, le=2)
    max_weight: float = Field(default=0.15, gt=0, le=1)


class SpecIn(BaseModel):
    universe: UniverseIn = Field(default_factory=UniverseIn)
    horizon: int = cv.DEFAULT_HORIZON
    vol_model: str = "har_shrunk"
    corr_model: str = "qis"
    return_model: str = "implied_book"
    gamma: float = Field(default=5.0, gt=0, le=100)
    constraints: ConstraintsIn = Field(default_factory=ConstraintsIn)
    as_of: dt.date | None = None

    def to_spec(self) -> PortfolioSpec:
        u = self.universe
        universe = Universe(
            sectors=tuple(u.sectors) if u.mode == "sectors" else (),
            include_held=u.include_held or u.mode == "held", held_only=u.mode == "held",
            top_n=u.top_n if u.mode != "held" else None)
        c = self.constraints
        constraints = (LongOnly(max_weight=c.max_weight) if c.kind == "long_only" else
                       LongShort(gross=c.gross, net=(c.net_min, c.net_max), max_weight=c.max_weight))
        return PortfolioSpec(universe=universe, horizon=self.horizon, vol_model=self.vol_model,
                             corr_model=self.corr_model, return_model=self.return_model, gamma=self.gamma,
                             constraints=constraints)


@dataclass
class _Loaded:
    engine: Engine
    risk_scores: pd.DataFrame       # pm_ml.risk_scores, empty if the job has not run yet
    loaded_at: dt.datetime
    monotonic: float


def _scores_from_bq() -> pd.DataFrame:
    from core import bq

    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=400)
    return bq.risk_scores(start=start.date())


class EngineData:
    """Market data and the Engine built on it, loaded once and cached. `market` returns a
    MarketData (BigQuery by default); `scores` returns live risk scores."""

    def __init__(self, market: Callable[[], MarketData] | None = None,
                 scores: Callable[[], pd.DataFrame] | None = None, ttl: float = CACHE_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._market = market or MarketData.from_bigquery
        self._scores = scores or _scores_from_bq
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()
        self._loaded: _Loaded | None = None
        self.decide_lock = threading.Lock()     # model caches inside the Engine are not thread-safe

    def get(self) -> _Loaded:
        with self._lock:
            if self._loaded is None or self._clock() - self._loaded.monotonic > self._ttl:
                market = self._market()
                try:
                    scores = self._scores()
                except Exception:      # no live scores yet: proposals still work
                    scores = pd.DataFrame()
                self._loaded = _Loaded(Engine(market), scores, dt.datetime.now(dt.UTC), self._clock())
            return self._loaded

    def refresh(self) -> None:
        with self._lock:
            self._loaded = None


def _loaded_or_503(data: EngineData) -> _Loaded:
    try:
        return data.get()
    except Exception as exc:  # BigQuery down, credentials expired, table missing
        raise HTTPException(status_code=503, detail=f"market data unavailable: {exc}") from exc


def _num(x: Any, digits: int = 6) -> float | None:
    if x is None or (isinstance(x, float | np.floating) and not np.isfinite(x)):
        return None
    return round(float(x), digits)


def _rows(table: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for sym, r in table.iterrows():
        out.append({
            "symbol": sym, "sector": None if pd.isna(r["sector"]) else r["sector"],
            "prev": _num(r["prev"]), "target": _num(r["target"]), "trade": _num(r["trade"]),
            "risk_share": _num(r.get("risk_share")), "vol_ann": _num(r.get("vol_ann")),
            "mu": _num(r.get("mu")), "gain": _num(r.get("gain")), "spread": _num(r.get("spread")),
            "frozen": bool(r["frozen"]), "reason": r["reason"],
        })
    return out


def _risk_check(scores: pd.DataFrame, horizon: int) -> dict[str, Any]:
    """How the reported risk has held up: live (pm_ml.risk_scores) and in the backtest (docs)."""
    live = {}
    if len(scores):
        for p in ("book", "gmv_long_short"):
            c = bt.calibration(scores, horizon, p)
            if c is not None:
                live[p] = {"sessions": c.sessions, "bias": _num(c.bias, 3), "lo": _num(c.lo, 3),
                           "hi": _num(c.hi, 3)}
    return {"live": live, "backtest": BACKTEST_BIAS.get(horizon, {})}


# Realized / reported variance, 2020-01 to 2026-09, HAR shrunk x QIS (docs/portfolio-engine.md, section 9).
BACKTEST_BIAS = {
    1: {"book": 0.85, "gmv_long_only": 0.95, "gmv_long_short": 1.21},
    3: {"book": 0.82, "gmv_long_only": 1.08, "gmv_long_short": 1.54},
    5: {"book": 0.84, "gmv_long_only": 1.00, "gmv_long_short": 1.44},
    10: {"book": 0.90, "gmv_long_only": 1.17, "gmv_long_short": 1.80},
    21: {"book": 1.01, "gmv_long_only": 1.12, "gmv_long_short": 1.72},
}


def decision(loaded: _Loaded, body: SpecIn, weights: dict[str, float]) -> dict[str, Any]:
    try:
        spec = body.to_spec()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    prev = pd.Series(weights, dtype=float)
    try:
        d = loaded.engine.decide(spec, w_prev=prev, as_of=body.as_of)
    except (InfeasibleSpecError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    s = d.summary()
    h = d.inputs.horizon
    held = prev.drop(labels=["CASH"], errors="ignore")
    return {
        "note": NOTE,
        "spec": body.model_dump(mode="json"),
        "summary": {
            "as_of": s["as_of"], "horizon": h, "status": s["status"], "names": s["names"],
            "gross": _num(s["gross"], 4), "net": _num(s["net"], 4),
            "gross_before": _num(held.abs().sum(), 4), "net_before": _num(held.sum(), 4),
            "expected_return": _num(s["expected_return"]), "expected_return_ann": _num(s["expected_return_ann"], 4),
            "vol_ann": _num(s["vol_ann"], 4), "vol_ann_model": _num(s["vol_ann_model"], 4),
            "vol_ann_flat": _num(s["vol_ann_flat"], 4),
            "turnover": _num(s["turnover"], 4), "cost": _num(s["cost"]),
            "binding": s["binding"],
        },
        "rows": _rows(d.table()),
        "risk_by_sector": [{"sector": k, "share": _num(v, 4)}
                           for k, v in d.risk_by_sector.sort_values(ascending=False).items()],
        "provenance": s["provenance"], "dropped": s["dropped"], "frozen": s["frozen"],
        "risk_check": _risk_check(loaded.risk_scores, h),
        "loaded_at": loaded.loaded_at.isoformat(timespec="seconds"),
    }


def options_payload(loaded: _Loaded) -> dict[str, Any]:
    market = loaded.engine.market
    sectors = sorted(market.universe.loc[market.universe["asset_class"].isin(["stock", "etf"]), "sector"]
                     .dropna().unique())
    models = options()
    # Black-Litterman needs written views (notebooks and agents); without them it is implied_book
    models["returns"] = {k: v for k, v in models["returns"].items() if k != "black_litterman"}
    return {
        "models": models, "horizons": list(cv.HORIZONS), "sectors": sectors,
        "default": SpecIn().model_dump(mode="json"),
        "data_date": str(market.session().date()), "loaded_at": loaded.loaded_at.isoformat(timespec="seconds"),
        "note": NOTE,
    }


def register(app: FastAPI, data: EngineData, weights: Callable[[], dict[str, float]]) -> None:
    def book() -> dict[str, float]:
        try:
            return {k: float(v) for k, v in weights().items()}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"could not read the current book: {exc}") from exc

    @app.get("/api/engine/options")
    def engine_options() -> dict[str, Any]:
        return options_payload(_loaded_or_503(data))

    @app.post("/api/engine/decide")
    def engine_decide(body: SpecIn) -> dict[str, Any]:
        loaded = _loaded_or_503(data)
        w = book()
        with data.decide_lock:
            return decision(loaded, body, w)

    @app.post("/api/engine/refresh")
    def engine_refresh() -> dict[str, Any]:
        data.refresh()
        return {"ok": True}
