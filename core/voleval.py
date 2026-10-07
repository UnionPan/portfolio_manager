"""Evaluating variance forecasts: is a model better, calibrated, and useful?

    losses = qlike_rows(y, f)                                   # per forecast
    diebold_mariano(loss_a, loss_b, dates, horizon=3)           # is a better than b?
    mincer_zarnowitz(y, f)                                      # calibration
    sizing_error(y, f)                                          # usefulness for vol-targeted sizing
    slice_labels(...)                                           # earnings / regime / young listings
    sanity_failures(fit, latest_forecast_var, horizon=3)        # refuse a broken model

Forecasts and targets are total variances over the next `horizon` sessions
(core.volmodels). Overlapping targets make consecutive losses correlated, so
the Diebold-Mariano test averages losses across symbols per session and uses
a Newey-West (HAC) variance with at least horizon - 1 lags.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from core import volmodels as vm

DM_ALPHA = 0.05         # significance level for promotion decisions
BREACH = 1.5            # realized vol this many times the forecast = a sizing breach


def qlike_rows(y: Any, f: Any) -> np.ndarray:
    """Per-forecast QLIKE loss: y/f - log(y/f) - 1 (0 = perfect)."""
    r = np.maximum(np.asarray(y, dtype=float), vm.VAR_FLOOR) / np.maximum(np.asarray(f, dtype=float), vm.VAR_FLOOR)
    return r - np.log(r) - 1.0


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def diebold_mariano(loss_a: Any, loss_b: Any, dates: Any, *, horizon: int = 3,
                    lags: int | None = None) -> dict[str, float]:
    """Test whether model a has lower expected loss than model b.

    Losses are averaged across symbols per session (so each session counts
    once and cross-sectional correlation is absorbed), then the mean
    differential d = a - b gets a Newey-West standard error. Returns the mean
    differential, the t-statistic, the one-sided p-value that a is better
    (d < 0), the number of sessions and the lags used.
    """
    d = pd.Series(np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)).groupby(
        np.asarray(dates)).mean().sort_index().to_numpy()
    n = len(d)
    if n < 3:
        return {"mean_diff": float(np.mean(d)) if n else float("nan"), "stat": float("nan"),
                "p_a_better": float("nan"), "sessions": float(n), "lags": float("nan")}
    if lags is None:  # overlap needs horizon - 1; Newey-West's rule of thumb for the rest
        lags = max(horizon - 1, int(4 * (n / 100) ** (2 / 9)))
    lags = min(lags, n - 1)
    x = d - d.mean()
    s = x @ x / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    se = math.sqrt(max(s, 1e-300) / n)
    stat = float(d.mean() / se)
    return {"mean_diff": float(d.mean()), "stat": stat, "p_a_better": _norm_cdf(stat),
            "sessions": float(n), "lags": float(lags)}


def mincer_zarnowitz(y: Any, f: Any) -> dict[str, float]:
    """Calibration: regress log realized on log forecast. A calibrated forecast
    has slope 1; the intercept absorbs the gap between mean and median of a
    skewed target. Also the mean realized/forecast ratio (1 = unbiased)."""
    y = np.maximum(np.asarray(y, dtype=float), vm.VAR_FLOOR)
    f = np.maximum(np.asarray(f, dtype=float), vm.VAR_FLOOR)
    lf, ly = np.log(f), np.log(y)
    slope, intercept = np.polyfit(lf, ly, 1)
    r2 = float(np.corrcoef(lf, ly)[0, 1] ** 2)
    return {"slope": float(slope), "intercept": float(intercept), "r2": r2,
            "mean_ratio": float(np.mean(y / f)), "median_ratio": float(np.median(y / f))}


def sizing_error(y: Any, f: Any) -> dict[str, float]:
    """If each position were sized to a vol target with this forecast, how far
    would realized risk land from the target? ratio = realized vol / forecast vol.
    rms_log: typical miss (0.3 = about +-35%); breach_rate: share of windows
    where realized vol exceeded the forecast by BREACH x or more."""
    ratio = np.sqrt(np.maximum(np.asarray(y, dtype=float), vm.VAR_FLOOR)
                    / np.maximum(np.asarray(f, dtype=float), vm.VAR_FLOOR))
    return {"rms_log": float(np.sqrt(np.mean(np.log(ratio) ** 2))),
            "median_ratio": float(np.median(ratio)),
            "breach_rate": float(np.mean(ratio >= BREACH))}


# ---------------------------------------------------------------------- #
# Slices
# ---------------------------------------------------------------------- #


def earnings_reaction_sessions(events: pd.DataFrame, sessions: Any) -> pd.DataFrame:
    """symbol, session of the market's first reaction to each report: the
    report day if released before the open ('am'), else the next session.
    Unknown timing marks both days."""
    sessions = np.sort(np.asarray(pd.to_datetime(pd.Series(sessions).unique())))
    rows = []
    for ev in events.itertuples(index=False):
        if pd.isna(ev.report_date):
            continue
        i = int(np.searchsorted(sessions, np.datetime64(pd.Timestamp(ev.report_date))))
        on_day = i < len(sessions) and sessions[i] == np.datetime64(pd.Timestamp(ev.report_date))
        timing = str(ev.timing).lower() if ev.timing is not None else ""
        picks = [i] if timing == "am" else [i + 1 if on_day else i] if timing == "pm" else [i, i + 1]
        rows += [(ev.symbol, sessions[j]) for j in picks if j < len(sessions)]
    return pd.DataFrame(rows, columns=["symbol", "session"]).drop_duplicates()


def earnings_window(symbols: pd.Series, dates: pd.Series, reactions: pd.DataFrame,
                    sessions: Any, horizon: int = 3, lag: int = 0) -> np.ndarray:
    """True where an earnings reaction falls in sessions t+1+lag .. t+lag+horizon."""
    sessions = np.sort(np.asarray(pd.to_datetime(pd.Series(sessions).unique())))
    pos = np.searchsorted(sessions, np.asarray(pd.to_datetime(dates), dtype="datetime64[ns]"))
    react = set(zip(reactions["symbol"], pd.to_datetime(reactions["session"]), strict=True))
    out = np.zeros(len(pos), dtype=bool)
    syms = np.asarray(symbols)
    for k in range(1 + lag, lag + horizon + 1):
        idx = pos + k
        ok = idx < len(sessions)
        nxt = np.where(ok, idx, 0)
        out |= ok & np.array([(s, pd.Timestamp(sessions[j])) in react for s, j in zip(syms, nxt, strict=True)])
    return out


def regime_labels(dates: pd.Series, var_m: pd.Series) -> pd.Series:
    """calm / normal / stressed: terciles of the cross-sectional median monthly
    variance per session (a market-wide vol regime, known at forecast time)."""
    level = pd.Series(np.asarray(var_m, dtype=float)).groupby(np.asarray(dates)).median()
    cuts = level.quantile([1 / 3, 2 / 3]).to_numpy()
    by_date = pd.Series(np.select([level <= cuts[0], level <= cuts[1]], ["calm", "normal"], "stressed"),
                        index=level.index)
    return pd.Series(by_date.reindex(np.asarray(dates)).to_numpy(), index=getattr(dates, "index", None))


def young_listing(symbols: pd.Series, dates: pd.Series, first_seen: pd.Series, sessions: int = 252) -> np.ndarray:
    """True for symbols with less than ~a year of history at the forecast date."""
    start = pd.to_datetime(pd.Series(np.asarray(symbols)).map(first_seen)).to_numpy()
    age = (np.asarray(pd.to_datetime(dates), dtype="datetime64[ns]") - start) / np.timedelta64(1, "D")
    return age < sessions * 365 / 252


# ---------------------------------------------------------------------- #
# Sanity
# ---------------------------------------------------------------------- #


def sanity_failures(fit: vm.HarFit, latest_forecast_var: pd.Series, horizon: int = 3) -> list[str]:
    """Reasons to refuse a fitted HAR model (empty list = fine)."""
    problems = []
    c = fit.coefs
    cols = ["b0", "b_d", "b_w", "b_m", "smear"]
    if not np.isfinite(c[cols].to_numpy(dtype=float)).all():
        problems.append("non-finite coefficients")
    persistence = c[["b_d", "b_w", "b_m"]].sum(axis=1)
    if not 0.2 <= persistence.median() <= 1.1:
        problems.append(f"median persistence {persistence.median():.2f} outside 0.2..1.1")
    if not c["smear"].between(0.8, 4.0).all():
        problems.append(f"smearing factor outside 0.8..4 for {int((~c['smear'].between(0.8, 4.0)).sum())} symbols")
    vol = vm.annualized_vol(latest_forecast_var.dropna(), horizon)
    if len(vol) == 0:
        problems.append("no forecasts for the latest session")
    elif not vol.between(0.005, 5.0).all():
        bad = vol[~vol.between(0.005, 5.0)]
        problems.append(f"implausible forecast vol for {', '.join(bad.index[:5].astype(str))}")
    return problems
