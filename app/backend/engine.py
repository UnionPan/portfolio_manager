"""Optimizer tab endpoints: the portfolio engine (core/engine) on the current book.

    GET  /api/engine/options    model registries, horizons, sectors and the default spec
    GET  /api/engine/book       the current book's forward risk: per name and per sector
    GET  /api/frontier          the efficient frontier of the held names (app/backend/frontier.py)
    POST /api/engine/decide     a proposal for a spec, explained name by name
    POST /api/engine/refresh    drop the cached market data; the next call reloads

Proposals only: nothing here can place an order. Market data (bars, dividends,
universe, quotes) comes from BigQuery and is cached for CACHE_SECONDS together
with the Engine, so model fits are reused across requests. The live check of
the engine's measured risk calibration (docs/portfolio-engine.md) comes with each proposal.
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
from fastapi import FastAPI, HTTPException, Query
from loguru import logger
from pydantic import BaseModel, Field

from app.backend import frontier as fr
from core import broker
from core import conventions as cv
from core.engine import (
    Engine,
    LongOnly,
    LongShort,
    MarketData,
    PortfolioSpec,
    Universe,
    limits,
    options,
)
from core.engine.optimize import InfeasibleSpecError, book_variance, risk_contributions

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
    vol_model: str = "champion"     # the served @champion (models.ChampionVol)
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
    loaded_at: dt.datetime
    monotonic: float
    risk_free: tuple[float, dt.date] | None = None   # 3-month Treasury yield (FRED DGS3MO) and its date
    earnings: pd.DataFrame | None = None             # symbol, report_date, timing (core.bq.earnings_events)


def _risk_free_from_bq() -> tuple[float, dt.date] | None:
    from core import bq

    return bq.latest_macro("DGS3MO")


def _earnings_from_bq() -> pd.DataFrame:
    from core import bq

    return bq.earnings_events()


class EngineData:
    """Market data and the Engine built on it, loaded once and cached. `market` returns a
    MarketData (BigQuery by default)."""

    def __init__(self, market: Callable[[], MarketData] | None = None,
                 ttl: float = CACHE_SECONDS,
                 clock: Callable[[], float] = time.monotonic,
                 risk_free: Callable[[], tuple[float, dt.date] | None] | None = None,
                 earnings: Callable[[], pd.DataFrame] | None = None,
                 champions: Callable[[MarketData], pd.DataFrame] | None = None,
                 maintenance: Callable[[list[str]], dict[str, float]] | None = None) -> None:
        self._market = market or MarketData.from_bigquery
        # the lake's T-bill yield with the real data; none with injected (test) data unless given
        self._risk_free = risk_free or (_risk_free_from_bq if market is None else (lambda: None))
        self._earnings = earnings or (_earnings_from_bq if market is None else pd.DataFrame)
        # the served champions' forecasts for the latest session (vol model "champion"); none in tests
        self._champions = champions
        # Robinhood's maintenance ratios (public data); none with injected (test) data unless given
        self._maintenance = maintenance or (broker.maintenance_ratios if market is None else (lambda symbols: {}))
        self._ratios: dict[str, float] = {}
        self._ratios_day: dt.date | None = None
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()
        self._loaded: _Loaded | None = None
        self.decide_lock = threading.Lock()     # model caches inside the Engine are not thread-safe

    def get(self) -> _Loaded:
        with self._lock:
            if self._loaded is None or self._clock() - self._loaded.monotonic > self._ttl:
                market = self._market()
                if self._champions is not None:
                    try:
                        market.forecasts = self._champions(market)
                    except Exception as exc:   # serving down: "champion" fits HAR here and says so
                        logger.warning(f"no served champion forecasts: {exc}")
                try:
                    risk_free = self._risk_free()
                except Exception:      # no macro table: the frontier falls back to the engine's cash rate
                    risk_free = None
                try:
                    earnings = self._earnings()
                except Exception:      # no calendar: the risk card just doesn't list reports
                    earnings = pd.DataFrame()
                self._loaded = _Loaded(Engine(market), dt.datetime.now(dt.UTC), self._clock(), risk_free,
                                       earnings)
            return self._loaded

    def refresh(self) -> None:
        with self._lock:
            self._loaded = None

    def maintenance_ratios(self, symbols: list[str]) -> dict[str, float] | None:
        """Robinhood's maintenance ratios for these symbols, read at most once a day per symbol;
        None when none could be read."""
        with self._lock:
            if self._ratios_day != dt.date.today():
                self._ratios, self._ratios_day = {}, dt.date.today()
            missing = [s for s in symbols if s not in self._ratios]
        got = self._maintenance(missing) if missing else {}     # network: outside the lock
        with self._lock:
            self._ratios.update(got)
            known = {s: self._ratios[s] for s in symbols if s in self._ratios}
        return known if known or not symbols else None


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


def _risk_check(horizon: int) -> dict[str, Any]:
    """How the reported risk held up in the backtest (docs/portfolio-engine.md, section 9)."""
    return {"backtest": BACKTEST_BIAS.get(horizon, {})}


# Realized / reported variance, 2020-01 to 2026-09, HAR shrunk x QIS (docs/portfolio-engine.md, section 9).
BACKTEST_BIAS = {
    1: {"book": 0.92, "gmv_long_only": 0.96, "gmv_long_short": 1.26},
    3: {"book": 0.92, "gmv_long_only": 1.10, "gmv_long_short": 1.55},
    5: {"book": 0.91, "gmv_long_only": 1.02, "gmv_long_short": 1.47},
    10: {"book": 1.02, "gmv_long_only": 1.18, "gmv_long_short": 1.79},
    21: {"book": 1.09, "gmv_long_only": 1.08, "gmv_long_short": 1.66},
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
        "risk_check": _risk_check(h),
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


def _earnings_in_window(events: pd.DataFrame | None, names: list[str], t: pd.Timestamp, horizon: int,
                        w: pd.Series) -> list[dict[str, Any]]:
    """Reports that land in the next `horizon` sessions: after the close of t ('pm' on t) up to the
    close of the last session (weekdays; holidays not excluded)."""
    if events is None or not len(events):
        return []
    end = (t + pd.offsets.BDay(horizon)).normalize()
    e = events[events["symbol"].isin(names)].copy()
    e["report_date"] = pd.to_datetime(e["report_date"])
    hit = e[((e["report_date"] > t) & (e["report_date"] <= end)) | ((e["report_date"] == t) & (e["timing"] == "pm"))]
    hit = hit[~((hit["report_date"] == end) & (hit["timing"] == "pm"))]       # after the window's last close
    return [{"symbol": r.symbol, "date": str(r.report_date.date()), "timing": r.timing, "weight": _num(w[r.symbol])}
            for r in hit.sort_values("report_date").itertuples()]


def book_risk(loaded: _Loaded, weights: dict[str, float], horizon: int) -> dict[str, Any]:
    """The current book's risk over the next `horizon` sessions with the engine's default models
    (HAR vols x QIS correlations): each name's forecast vol and share of the risk, by sector too.
    Weights are fractions of the account; names the models can't cover are listed, not dropped."""
    engine = loaded.engine
    w = pd.Series({k: v for k, v in weights.items() if k != "CASH" and abs(v) > 1e-9}, dtype=float)
    sectors = engine.market.universe.set_index("symbol")["sector"]
    spec = PortfolioSpec(universe=Universe(held_only=True), horizon=horizon, vol_model="champion", return_model="zero")
    inputs = engine.inputs(spec, held=set(w.index), book=w)
    modeled = w.reindex(inputs.symbols).fillna(0.0)
    variance = book_variance(modeled, inputs.cov)
    share = risk_contributions(modeled, inputs.cov)
    annualize = np.sqrt(cv.TRADING_DAYS / horizon)
    names = {s: {"sector": str(sectors.get(s, "Other")), "weight": _num(w[s]),
                 "vol_ann": _num(inputs.vol[s] * annualize) if s in inputs.vol.index else None,
                 "risk_share": _num(share[s]) if s in share.index else None} for s in w.index}
    by_sector: dict[str, dict[str, float]] = {}
    for row in names.values():
        agg = by_sector.setdefault(row["sector"], {"weight": 0.0, "gross": 0.0, "risk_share": 0.0})
        agg["weight"] += row["weight"] or 0.0
        agg["gross"] += abs(row["weight"] or 0.0)
        agg["risk_share"] += row["risk_share"] or 0.0
    betas = limits.betas(engine.market.total_returns.loc[: inputs.t], list(w.index))
    for s, b in betas.items():
        names[s]["beta"] = _num(b)
    return {"as_of": str(inputs.t.date()), "horizon": horizon, "sigma": _num(np.sqrt(variance)),
            "beta_adjusted_net": _num(sum(w[s] * b for s, b in betas.items())),
            "earnings": _earnings_in_window(loaded.earnings, list(w.index), inputs.t, horizon, w),
            "sigma_ann": _num(np.sqrt(variance) * annualize), "names": names,
            "by_sector": {k: {kk: _num(vv) for kk, vv in v.items()} for k, v in by_sector.items()},
            "not_modeled": {s: _num(w[s]) for s in w.index if s not in inputs.symbols},
            "models": inputs.provenance}


LIMIT_HORIZON = 21     # forecast vol for the limits: the next month of sessions (docs/risk.md)


def book_limits(loaded: _Loaded, weights: dict[str, float], maintenance: dict[str, float] | None) -> dict[str, Any]:
    """The live book against risk_limits.toml (docs/risk.md): one row per limit, with its value,
    levels, status and the room left to the hard level. `maintenance` is None when Robinhood's
    ratios could not be read (the margin cushion is then unmeasured)."""
    engine = loaded.engine
    w = pd.Series({k: v for k, v in weights.items() if k != "CASH" and abs(v) > 1e-9}, dtype=float)
    spec = PortfolioSpec(universe=Universe(held_only=True), horizon=LIMIT_HORIZON, vol_model="champion",
                         return_model="zero")
    inputs = engine.inputs(spec, held=set(w.index), book=w)
    listed = engine.market.universe.set_index("symbol").get("theme", pd.Series(dtype=object))
    themes = {s: t for s, t in listed.items() if isinstance(t, str) and t}
    beta = limits.betas(engine.market.total_returns.loc[: inputs.t], list(w.index))
    r = limits.readings(w, maintenance=maintenance, themes=themes or None, cov=inputs.cov, horizon=LIMIT_HORIZON,
                        beta=beta)
    if maintenance is None:
        r["margin_cushion"] = limits.Reading(None, "Robinhood's maintenance ratios could not be read")
    if not themes:
        r["largest_theme"] = limits.Reading(None, "the lake's universe has no themes yet")
    rows = [{"name": c.name, "label": c.label, "value": _num(c.value), "warn": c.warn, "hard": c.hard,
             "floor": c.floor, "status": c.status, "room": _num(c.room), "detail": c.detail}
            for c in limits.check(r, limits.load())]
    return {"as_of": str(inputs.t.date()), "horizon": LIMIT_HORIZON, "limits": rows}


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

    @app.get("/api/engine/book")
    def engine_book(horizon: int = cv.DEFAULT_HORIZON) -> dict[str, Any]:
        if horizon not in cv.HORIZONS:
            raise HTTPException(status_code=422, detail=f"horizon must be one of {list(cv.HORIZONS)}")
        loaded = _loaded_or_503(data)
        w = book()
        with data.decide_lock:
            return book_risk(loaded, w, horizon)

    @app.get("/api/engine/limits")
    def engine_limits() -> dict[str, Any]:
        loaded = _loaded_or_503(data)
        w = book()
        symbols = sorted(k for k, v in w.items() if k != "CASH" and abs(v) > 1e-9)
        with data.decide_lock:
            return book_limits(loaded, w, data.maintenance_ratios(symbols))

    @app.get("/api/frontier")
    def frontier_endpoint(returns: fr.Returns = "momentum", risk: fr.Risk = "forecast",
                          lookback: int = Query(252, ge=21, le=2520), max_weight: float = Query(1.0, gt=0, le=1),
                          rf: float | None = Query(None, ge=-0.05, le=0.25),
                          points: int = Query(80, ge=5, le=150)) -> dict[str, Any]:
        loaded = _loaded_or_503(data)
        w = book()
        if rf is None:
            rf, rf_source = ((loaded.risk_free[0] / 100, f"3-month T-bill (FRED DGS3MO), {loaded.risk_free[1]}")
                             if loaded.risk_free else (PortfolioSpec().cash_rate, "the engine's default cash rate"))
        else:
            rf_source = "set by you"
        try:
            with data.decide_lock:
                out = fr.frontier(loaded.engine, w, returns=returns, risk=risk, lookback=lookback,
                                  max_weight=max_weight, rf=rf, n_points=points)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {**out, "rf_source": rf_source}

    @app.post("/api/engine/refresh")
    def engine_refresh() -> dict[str, Any]:
        data.refresh()
        return {"ok": True}
