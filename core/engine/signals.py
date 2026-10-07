"""Return signals and their predictive power, point-in-time (docs/portfolio-engine.md, section 10).

    scores = signals.panel("momentum", tr)          # dates x symbols, each row uses data up to that date
    ic = signals.ic_series(scores, tr, horizon=5)   # rank IC with R over t+2 .. t+1+H, per date
    signals.ic_summary(ic, horizon=5)               # mean, HAC t-statistic, by period
    signals.usable_ic(ic, t, horizon=5)             # what a decision at t may use

A signal's score at t uses only total returns up to t. Its information
coefficient (IC) at t is the cross-sectional rank correlation between the score
and the simple return over the holding window, so it is known only once that
window has closed (t + 1 + H). A decision at t therefore uses IC observations
up to t - 1 - H, shrunk by the evidence: mean x max(0, 1 - 1/t_stat²), and zero
for a signal whose mean IC is not positive (signs are never flipped).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from core import conventions as cv

MIN_HISTORY = 252          # a name needs a year of returns before it is scored
MIN_IC_DATES = 252         # IC observations needed before a signal is trusted at all


def _log(tr: pd.DataFrame) -> pd.DataFrame:
    return np.log1p(tr)


def _window_sum(x: pd.DataFrame, length: int, skip: int) -> pd.DataFrame:
    """Sum over rows t-length+1 .. t-skip (the most recent `skip` rows left out)."""
    n = length - skip
    return x.rolling(n, min_periods=int(0.6 * n)).sum().shift(skip)


def momentum_12_1(tr: pd.DataFrame) -> pd.DataFrame:
    """Log return from 252 to 21 sessions ago (the last month skipped)."""
    return _window_sum(_log(tr), 252, 21)


def momentum_6_1(tr: pd.DataFrame) -> pd.DataFrame:
    return _window_sum(_log(tr), 126, 21)


def reversal_5(tr: pd.DataFrame) -> pd.DataFrame:
    """Minus the last 5 sessions' log return."""
    return -_window_sum(_log(tr), 5, 0)


def high_52w(tr: pd.DataFrame) -> pd.DataFrame:
    """Log distance of the price from its 52-week high (0 at the high)."""
    level = _log(tr).fillna(0.0).cumsum()
    return (level - level.rolling(252, min_periods=150).max()).where(tr.notna())


def low_vol(tr: pd.DataFrame) -> pd.DataFrame:
    return -tr.rolling(63, min_periods=40).std()


SIGNALS: dict[str, tuple[Callable[[pd.DataFrame], pd.DataFrame], str]] = {
    "momentum": (momentum_12_1, "12-1 month momentum"),
    "momentum_6_1": (momentum_6_1, "6-1 month momentum"),
    "reversal": (reversal_5, "5-day reversal"),
    "high_52w": (high_52w, "distance from the 52-week high"),
    "low_vol": (low_vol, "low 3-month volatility"),
}


def panel(name: str, tr: pd.DataFrame) -> pd.DataFrame:
    """Scores for every date and symbol; names with under MIN_HISTORY returns are left out."""
    fn, _ = SIGNALS[name]
    return fn(tr).where(tr.notna().cumsum() >= MIN_HISTORY)


def forward_returns(tr: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """R over sessions t+2 .. t+1+H, aligned at t (NaN if any day in it is unknown)."""
    growth = np.exp(_log(tr).rolling(horizon, min_periods=horizon).sum()) - 1
    return growth.shift(-(horizon + cv.LAG))


def ic_series(scores: pd.DataFrame, tr: pd.DataFrame, horizon: int, min_names: int = 20) -> pd.Series:
    """Rank IC per date between the scores at t and the returns over t's holding window."""
    fwd = forward_returns(tr, horizon).reindex_like(scores)
    both = scores.notna() & fwd.notna()
    a = scores.where(both).rank(axis=1)
    b = fwd.where(both).rank(axis=1)
    ic = a.corrwith(b, axis=1)
    return ic[both.sum(axis=1) >= min_names].dropna()


def hac_t(x: np.ndarray, lags: int) -> float:
    """Mean over its Newey-West standard error."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return float("nan")
    d = x - x.mean()
    s = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / math.sqrt(max(s, 1e-300) / n))


def _lags(horizon: int, n: int) -> int:
    # windows of consecutive dates overlap by H - 1 sessions; plus the usual rule of thumb
    return max(horizon - 1, 0) + int(4 * (n / 100) ** (2 / 9))


def ic_summary(ic: pd.Series, horizon: int) -> dict[str, float]:
    n = len(ic)
    out = {"ic": float(ic.mean()) if n else float("nan"), "t": hac_t(ic.to_numpy(), _lags(horizon, n)),
           "dates": float(n), "hit_rate": float((ic > 0).mean()) if n else float("nan")}
    for year, g in ic.groupby(ic.index.year):
        out[f"ic_{year}"] = float(g.mean())
    return out


def usable_ic(ic: pd.Series, t: pd.Timestamp, sessions: np.ndarray | pd.DatetimeIndex, horizon: int) -> float:
    """The IC a decision at t may use: observations whose window closed by t, shrunk by the evidence."""
    i = int(np.searchsorted(np.asarray(sessions), np.datetime64(pd.Timestamp(t)), side="right")) - 1
    last = i - 1 - horizon                         # the window of date `last` ends at session i
    if last < 0:
        return 0.0
    known = ic[ic.index <= pd.Timestamp(np.asarray(sessions)[last])]
    if len(known) < MIN_IC_DATES:
        return 0.0
    mean = float(known.mean())
    t_stat = hac_t(known.to_numpy(), _lags(horizon, len(known)))
    if not (mean > 0 and np.isfinite(t_stat)) or t_stat <= 1:
        return 0.0
    return mean * (1 - 1 / t_stat ** 2)
