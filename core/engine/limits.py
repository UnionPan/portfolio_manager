"""Risk limits (docs/risk.md): the levels in risk_limits.toml, the book's measures, and the check.

    limits = load()                                                   # risk_limits.toml
    r = readings(w, maintenance=ratios, themes=themes, cov=cov, horizon=21, betas=b)
    for c in check(r, limits):
        print(c.label, c.value, c.status, c.room)

Weights are shares of the account's equity (negative = short), as everywhere in the engine,
without the CASH entry. Each measure is a plain function of the weights and what the caller
supplies (maintenance ratios, themes, a covariance, betas), so the dashboard, the weekly job
and the optimizer's constraints all compute the same number.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from core import conventions as cv
from core.engine.optimize import book_variance

LIMITS_PATH = Path(__file__).resolve().parents[2] / "risk_limits.toml"
UNKNOWN_MAINTENANCE = 1.0      # a name without a published ratio is assumed to carry no loan
UNKNOWN_BETA = 1.0
BENCHMARK = "SPY"
BETA_WINDOW = 252              # sessions of daily total returns
BETA_MIN_OBS = 60


@dataclass(frozen=True)
class Measure:
    label: str
    floor: bool = False        # the value must stay above its levels (the margin cushion)


MEASURES = {                   # in the order reports list them
    "margin_cushion": Measure("Margin cushion", floor=True),
    "gross": Measure("Gross exposure"),
    "largest_name": Measure("Largest name"),
    "largest_theme": Measure("Largest theme"),
    "forecast_vol": Measure("Forecast vol"),
    "expected_shortfall": Measure("Expected shortfall"),
    "drawdown": Measure("Drawdown"),
    "market_beta": Measure("Market beta"),
}


@dataclass(frozen=True)
class Limit:
    name: str
    warn: float
    hard: float


def load(path: Path = LIMITS_PATH) -> dict[str, Limit]:
    """The limits in the file; a measure left out is switched off. Raises on an unknown name, a
    missing level, or a warning level beyond its hard level."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    out = {}
    for name, levels in raw.items():
        if name not in MEASURES:
            raise ValueError(f"{path.name}: unknown limit {name!r} (known: {', '.join(MEASURES)})")
        if not isinstance(levels, dict) or set(levels) != {"warn", "hard"}:
            raise ValueError(f"{path.name}: [{name}] needs exactly a warn and a hard level")
        warn, hard = float(levels["warn"]), float(levels["hard"])
        if (warn < hard) if MEASURES[name].floor else (warn > hard):
            raise ValueError(f"{path.name}: {name} warns at {warn}, beyond its hard level {hard}")
        out[name] = Limit(name, warn, hard)
    return out


@dataclass(frozen=True)
class Reading:
    value: float | None
    detail: str | None = None  # what the number is about (the largest name), or why it is missing


# ---- The measures ----------------------------------------------------------- #

def gross(w: pd.Series) -> Reading:
    return Reading(float(w.abs().sum()))


def largest_name(w: pd.Series) -> Reading:
    if w.empty:
        return Reading(0.0)
    top = w.abs().idxmax()
    return Reading(float(abs(w[top])), str(top))


def largest_theme(w: pd.Series, themes: Mapping[str, str]) -> Reading:
    """The theme with the most gross exposure; names without a theme count as "Unclassified"."""
    if w.empty:
        return Reading(0.0)
    by = w.abs().groupby(lambda s: themes.get(s) or "Unclassified").sum()
    return Reading(float(by.max()), str(by.idxmax()))


def margin_cushion(w: pd.Series, maintenance: Mapping[str, float]) -> Reading:
    """The uniform fall in every stock price that brings equity down to Robinhood's maintenance
    requirement, between 0 (already there) and 1 (no loan: survives any fall).

    With the loan Σw - 1 and the requirement Σmᵢwᵢ, both per unit of equity, a fall x leaves the
    account in a call when (1 - x)·Σ(1 - mᵢ)wᵢ < Σw - 1 (docs/risk.md, section 1). Long books
    only: a short carries its own requirement, which this does not model.
    """
    if (w < 0).any():
        return Reading(None, "short positions are not modeled")
    unknown = sorted(s for s in w.index if s not in maintenance)
    m = pd.Series([maintenance.get(s, UNKNOWN_MAINTENANCE) for s in w.index], index=w.index, dtype=float)
    loan = float(w.sum()) - 1.0
    carried = float(((1.0 - m) * w).sum())      # what the positions can carry above their requirement
    if loan <= 0:
        cushion = 1.0
    elif carried <= 0:
        cushion = 0.0
    else:
        cushion = min(max(1.0 - loan / carried, 0.0), 1.0)
    notes = []
    if cushion == 0.0:
        notes.append("already at or below the maintenance requirement")
    if unknown:
        notes.append(f"no published ratio, assumed {UNKNOWN_MAINTENANCE:.0%}: {', '.join(unknown)}")
    return Reading(cushion, "; ".join(notes) or None)


def forecast_vol(w: pd.Series, cov: pd.DataFrame, horizon: int) -> Reading:
    """The book's annualized vol over the next `horizon` sessions (optimize.book_variance), with
    `cov` the covariance over that window."""
    missing = sorted(s for s in w.index if s not in cov.index and w[s] != 0)
    vol = math.sqrt(book_variance(w, cov) * cv.TRADING_DAYS / horizon)
    return Reading(vol, f"not modeled (under 3 months of history): {', '.join(missing)}" if missing else None)


def betas(returns: pd.DataFrame, names: list[str]) -> dict[str, float]:
    """Each name's beta to SPY over the last year of daily total returns (pairwise complete, at
    least BETA_MIN_OBS sessions)."""
    if BENCHMARK not in returns:
        return {}
    r = returns.tail(BETA_WINDOW)
    out = {}
    for s in names:
        if s in r:
            pair = pd.concat([r[s], r[BENCHMARK]], axis=1).dropna()
            if len(pair) >= BETA_MIN_OBS and pair.iloc[:, 1].var() > 0:
                out[s] = float(pair.cov().iloc[0, 1] / pair.iloc[:, 1].var())
    return out


def market_beta(w: pd.Series, beta: Mapping[str, float]) -> Reading:
    """Σ wᵢβᵢ; a name without a beta counts as UNKNOWN_BETA."""
    unknown = sorted(s for s in w.index if s not in beta)
    value = float(sum(w[s] * beta.get(s, UNKNOWN_BETA) for s in w.index))
    return Reading(value, f"beta assumed {UNKNOWN_BETA:g}: {', '.join(unknown)}" if unknown else None)


def readings(w: pd.Series, *, maintenance: Mapping[str, float] | None = None,
             themes: Mapping[str, str] | None = None, cov: pd.DataFrame | None = None,
             horizon: int = 21, beta: Mapping[str, float] | None = None) -> dict[str, Reading]:
    """Every measure the inputs allow; the rest are left out (and check() reports them unmeasured)."""
    w = w.drop("CASH", errors="ignore").astype(float)
    w = w[w != 0]
    out = {"gross": gross(w), "largest_name": largest_name(w)}
    if maintenance is not None:
        out["margin_cushion"] = margin_cushion(w, maintenance)
    if themes is not None:
        out["largest_theme"] = largest_theme(w, themes)
    if cov is not None:
        out["forecast_vol"] = forecast_vol(w, cov, horizon)
    if beta is not None:
        out["market_beta"] = market_beta(w, beta)
    return out


# ---- The check -------------------------------------------------------------- #

@dataclass(frozen=True)
class Check:
    name: str
    label: str
    value: float | None
    warn: float
    hard: float
    floor: bool
    status: str                # "ok", "warn", "hard" or "unmeasured"
    room: float | None         # distance to the hard level, positive while inside it
    detail: str | None


def check(readings: Mapping[str, Reading], limits: Mapping[str, Limit]) -> list[Check]:
    """One row per limit in the file, in MEASURES order."""
    out = []
    for name, measure in MEASURES.items():
        if name not in limits:
            continue
        lim, r = limits[name], readings.get(name, Reading(None, "not measured"))
        status, room = "unmeasured", None
        if r.value is not None:
            sign = -1.0 if measure.floor else 1.0     # positive past a level
            room = sign * (lim.hard - r.value)
            status = "hard" if sign * (r.value - lim.hard) > 0 else "warn" if sign * (r.value - lim.warn) > 0 else "ok"
        out.append(Check(name, measure.label, r.value, lim.warn, lim.hard, measure.floor, status, room, r.detail))
    return out
