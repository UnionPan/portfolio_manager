"""Every library strategy, entered weekly on SPY and QQQ since 2016 and marked to market daily.

    cal = calibrate(chain, rate=r, dividend=q)       # today's smile shape and spreads
    book = run(panel, "SPY", cal, forecast, zq)      # every strategy at every weekly entry
    book.trades                                      # per trade: strikes, cost, the outlook, the outcome
    book.daily(static(book, "iron_condor", calm))    # the daily P&L of a policy
    stats(daily)                                     # Sharpe, drawdown, CVaR, the stress windows

Stylized, because the lake has no option history:
- Prices: Black-Scholes on a smile whose shape is today's fit, scaled each day so that its
  30-day variance-swap vol equals the implied-vol index (VIX for SPY, VXN for QQQ): the
  index is exactly that replication, so the ratio of ATM vol to it follows from the shape.
- Costs: half the bid-ask spread on every leg to open, from a model fit to today's quotes
  (a share of the option's price plus a share of spot); expiry settles at intrinsic value.
- Schedule: a new trade every EVERY sessions at the close, expiring HORIZON sessions later;
  T counts calendar days / 365, as the vol indices do.
- Sizing: each trade commits one unit of capital (strategies.profile), so returns are on
  capital; a book holds about HORIZON / EVERY overlapping trades at a weight of EVERY / HORIZON,
  and its daily P&L adds up (no compounding: a fully committed short-premium book can lose
  more than its capital in a crash, which compounding cannot represent).

The outlook of each trade at entry (strategies.outlook under the walk-forward HAR-IV forecast
and the errors known by then) is stored next to its outcome. That is how the live screen's
probability of profit and tail loss are checked; its expected return turned out to rank trades
backwards (docs/options.md), so no policy here uses it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from core.options import forecast as fc
from core.options import pricing as px
from core.options import smile as sm
from core.options import strategies as st

EVERY = 5
HORIZON = fc.HORIZON
DIVIDEND = {"SPY": 0.013, "QQQ": 0.006}
VIX_TENOR = 30 / 365


@dataclass(frozen=True)
class Calibration:
    shape: sm.Smile          # slope and curve; atm is replaced by ratio * index each day
    ratio: float             # ATM vol / the shape's 30-day variance-swap vol
    spread_spot: float       # half-spread = spread_spot * S + spread_price * premium
    spread_price: float
    as_of: str = ""

    def smile(self, index_level: float) -> sm.Smile:
        return self.shape.scaled(self.ratio * index_level)

    def half_spread(self, S: object, premium: object) -> np.ndarray:
        return self.spread_spot * np.asarray(S, dtype=float) + self.spread_price * np.abs(np.asarray(premium, dtype=float))


def calibrate(chain: pd.DataFrame, *, rate: float, dividend: float, expiration: str | None = None,
              asof: pd.Timestamp | None = None) -> Calibration:
    """Today's smile (by default the expiry nearest 30 days after the quotes), the ratio of its
    ATM vol to its 30-day variance-swap vol, and a half-spread model fit by non-negative least
    squares."""
    asof = asof or pd.Timestamp(chain["quote_time"].max()).tz_convert(None).normalize()
    if expiration is None:
        listed = pd.to_datetime(pd.Series(chain["expiration"].unique()))
        expiration = str(listed[(listed - asof).dt.days.sub(30).abs().argmin()].date())
    g = chain[chain["expiration"] == expiration]
    S = float(g["spot"].iloc[0])
    T = (pd.Timestamp(expiration) - asof).days / 365.0
    shape = sm.fit(g, float(px.forward(S, T, rate, dividend)), T)
    ratio = shape.atm / sm.variance_swap_vol(shape, VIX_TENOR, rate, dividend)
    q = g[(g["bid"] > 0) & (g["ask"] > g["bid"]) & (g["delta"].abs().between(0.03, 0.55))]
    coef, _ = nnls(np.column_stack([np.full(len(q), S), q["mark"].to_numpy()]), ((q["ask"] - q["bid"]) / 2).to_numpy())
    return Calibration(shape, float(ratio), float(coef[0]), float(coef[1]), str(asof.date()))


@dataclass
class Book:
    symbol: str
    dates: pd.DatetimeIndex
    entries: np.ndarray                       # session index of each entry
    trades: pd.DataFrame
    paths: dict[str, np.ndarray] = field(default_factory=dict)   # strategy -> (E, HORIZON + 1) P&L on capital

    @property
    def entry_dates(self) -> pd.DatetimeIndex:
        return self.dates[self.entries]

    def daily(self, plan: str | pd.DataFrame, weight: float = EVERY / HORIZON) -> pd.Series:
        """Daily P&L of the book that follows `plan`: one strategy for every entry, or a
        DataFrame indexed by entry date with columns strategy (None = no trade) and size (a
        multiple of one unit of capital)."""
        if isinstance(plan, str):
            plan = pd.DataFrame({"strategy": plan, "size": 1.0}, index=self.entry_dates)
        plan = plan.reindex(self.entry_dates)
        out = np.zeros(len(self.dates))
        span = np.arange(HORIZON + 1)
        for name, rows in plan.dropna(subset=["strategy"]).groupby("strategy"):
            j = self.entry_dates.get_indexer(rows.index)
            increments = np.diff(self.paths[name][j], axis=1, prepend=0.0)
            np.add.at(out, self.entries[j][:, None] + span[None, :], weight * rows["size"].to_numpy()[:, None] * increments)
        return pd.Series(out, index=self.dates, name=self.symbol)


def run(panel: pd.DataFrame, symbol: str, cal: Calibration, forecast: pd.Series | None = None,
        zq: pd.DataFrame | None = None, *, start: str = "2016-03-01", every: int = EVERY) -> Book:
    """Price and mark every library strategy at every entry. `panel` is forecast.build_panel's
    (close, iv and rate per session). With `forecast` (date -> forecast variance over HORIZON
    sessions) and `zq` (date -> error quantiles), each trade also gets its outlook at entry."""
    g = panel[panel["symbol"] == symbol].sort_values("date").dropna(subset=["close", "iv", "rate"]).reset_index(drop=True)
    dates = pd.DatetimeIndex(g["date"])
    S, iv, r = (g[c].to_numpy(dtype=float) for c in ("close", "iv", "rate"))
    q = DIVIDEND.get(symbol, 0.0)
    first = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(start))))
    entries = np.arange(first, len(g) - HORIZON, every)
    days = entries[:, None] + np.arange(HORIZON + 1)[None, :]                     # (E, H+1) sessions alive
    expiry = dates[entries + HORIZON]
    T = ((expiry.to_numpy()[:, None] - dates.to_numpy()[days]) / np.timedelta64(1, "D")) / 365.0
    Sd, rd = S[days], r[days]
    F = px.forward(Sd, T, rd, q)
    atm = cal.ratio * iv[days]
    edate = dates[entries]
    f_var = forecast.reindex(edate).to_numpy() if forecast is not None else np.full(len(entries), np.nan)
    z = zq.reindex(edate).to_numpy() if zq is not None else np.full((len(entries), len(fc.LEVELS)), np.nan)
    rows, paths = [], {}
    for name, spec in st.LIBRARY.items():
        K = np.array([st.strikes_on_smile(spec, S[e], T[j, 0], r[e], q, cal.smile(iv[e]))
                      for j, e in enumerate(entries)])                             # (E, L)
        z_ = np.clip(np.log(K[:, None, :] / F[..., None]) / (atm[..., None] * np.sqrt(np.maximum(T, 1e-8))[..., None]),
                     -sm.Z_CLIP, sm.Z_CLIP)
        vol = atm[..., None] * np.maximum(sm.FLOOR, 1 + cal.shape.slope * z_ + cal.shape.curve * z_ ** 2)
        legs = px.price(spec.kinds, Sd[..., None], K[:, None, :], T[..., None], rd[..., None], q, vol)  # (E, H+1, L)
        value = np.sum(spec.sides * legs, axis=-1)
        cost0, spread0 = value[:, 0], np.sum(cal.half_spread(S[entries][:, None], legs[:, 0]), axis=-1)
        prof = [st.profile(spec, K[j], cost0[j], S[e]) for j, e in enumerate(entries)]
        capital = np.array([p.capital for p in prof])
        paths[name] = (value - cost0[:, None] - spread0[:, None]) / capital[:, None]
        look = st.outlook(spec, K, cost0 + spread0, capital, F[:, 0], np.sqrt(f_var), z)
        rows.append(pd.DataFrame({
            "symbol": symbol, "strategy": name, "entry": edate, "expiry": expiry, "spot": S[entries],
            "iv_index": iv[entries], "strikes": [tuple(np.round(k, 2)) for k in K], "cost": cost0,
            "spread": spread0, "capital": capital, "credit": cost0 < 0,
            **{f"exp_{k}": v for k, v in look.items()},
            "ret": paths[name][:, -1], "worst": paths[name].min(axis=1)}))
    return Book(symbol, dates, entries, pd.concat(rows, ignore_index=True), paths)


def static(book: Book, strategy: str, allow: pd.Series | None = None) -> pd.DataFrame:
    """The plan that enters `strategy` at every entry, or only where `allow` (entry date ->
    bool, such as no vol shock under way) holds."""
    ok = allow.reindex(book.entry_dates).fillna(False).to_numpy(dtype=bool) if allow is not None else True
    return pd.DataFrame({"strategy": np.where(ok, strategy, None), "size": 1.0}, index=book.entry_dates)


# ---- statistics ----------------------------------------------------------------- #

def stats(daily: pd.Series) -> dict[str, float]:
    """Arithmetic statistics of a daily P&L series (fractions of committed capital): annual
    mean, vol and Sharpe; the deepest drawdown of the cumulative P&L, also in units of the
    annual vol (the size-free view); the worst calendar month; the 5% daily CVaR in units of
    the daily vol; and each stress window's P&L in units of the annual vol."""
    r = daily.fillna(0.0)
    cum = r.cumsum()
    ann_ret, ann_vol, dvol = float(r.mean() * 252), float(r.std() * np.sqrt(252)), float(r.std())
    dd = float((cum - cum.cummax()).min())
    out = {"ann_return": ann_ret, "ann_vol": ann_vol, "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
           "max_drawdown": dd, "dd_vol": dd / ann_vol if ann_vol > 0 else np.nan,
           "worst_month": float(r.groupby(r.index.to_period("M")).sum().min()),
           "cvar_vol": float(r[r <= r.quantile(0.05)].mean() / dvol) if dvol > 0 else np.nan}
    for w, (a, b) in fc.STRESS_WINDOWS.items():
        seg = r[a:b]
        out[w] = float(seg.sum() / ann_vol) if len(seg) and ann_vol > 0 else np.nan
    return out


def sharpe_gap(a: pd.Series, b: pd.Series, *, block: int = 21, draws: int = 2000, seed: int = 0) -> dict[str, float]:
    """Sharpe(a) - Sharpe(b) on the same days, and a moving-block bootstrap probability that the
    gap is not positive (small = a is reliably better)."""
    x = np.column_stack([a.to_numpy(), b.to_numpy()])
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block, size=(draws, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]
    sample = x[idx]                                                          # (draws, n, 2)
    sharpe = sample.mean(axis=1) / np.maximum(sample.std(axis=1), 1e-12) * np.sqrt(252)
    gap = float((x.mean(axis=0) / np.maximum(x.std(axis=0), 1e-12) * np.sqrt(252)) @ [1, -1])
    return {"sharpe_gap": gap, "p_not_better": float(np.mean(sharpe[:, 0] - sharpe[:, 1] <= 0))}
