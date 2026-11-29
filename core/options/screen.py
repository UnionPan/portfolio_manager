"""Today's chain, every library strategy built from its listed strikes and scored under the
vol forecast, and the account's open options.

    ctx = context(daily, implied, "SPY")           # the forecast, its errors, the shock detector
    screen(chain, ctx, rate=r)                     # market summary, smile, one row per strategy
    positions(held, {"NBIS": ctx_nbis}, rate=r)     # open options: P&L, greeks, P(in the money)

The forecast is HAR-IV for underlyings with an implied-vol index (SPY, QQQ) and HAR otherwise,
or a forecast the caller passes (the dashboard passes the vol pipeline's served champion).
Each strategy's probability of profit and tail loss come from strategies.outlook: the forecast
vol times the quantiles of the model's own past errors on this underlying, so its fat left tail
is in. The shock detector pauses every strategy that collects premium (docs/options.md has
the backtest behind both).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.options import backtest as bt
from core.options import chain as ch
from core.options import forecast as fc
from core.options import pricing as px
from core.options import smile as sm
from core.options import strategies as st

MULTIPLIER = 100
LONG_RUN = 252          # sessions of history behind the variance beyond the forecast's horizon
ERRORS_START = "2017-03-01"
MIN_ERRORS = 120        # past forecast errors needed to draw the outlook (a young listing has fewer)
DELTA_SLACK = 0.35      # a leg's listed |delta| may miss its target by this share (0.03 at least)


@dataclass(frozen=True)
class Context:
    """What the vol model says about one underlying at its latest close."""
    symbol: str
    date: pd.Timestamp
    close: float
    model: str                  # "har_iv", "har" or the caller's label
    forecast_var: float         # total variance over the next fc.HORIZON sessions
    long_var: float             # mean daily variance over the last LONG_RUN sessions
    zq: np.ndarray              # quantiles of the model's standardized errors (fc.LEVELS)
    cusum: float
    iv_index: float | None      # VIX or VXN as a fraction, for SPY and QQQ

    @property
    def alarm(self) -> bool:
        return bool(self.cusum >= fc.SHOCK)

    def variance(self, sessions: int) -> float:
        """Variance to an expiry `sessions` away: the forecast, then the long-run level."""
        h = fc.HORIZON
        return self.forecast_var * min(sessions, h) / h + self.long_var * max(sessions - h, 0)


def context(daily: pd.DataFrame, implied: pd.DataFrame | None, symbol: str, *,
            forecast_var: float | None = None, model: str | None = None) -> Context:
    """The forecast (fit on the whole history, or `forecast_var`), the errors of the same model
    family walk-forward since ERRORS_START, and the shock detector, from daily bars."""
    symbol = symbol.upper()
    bars = daily[daily["symbol"] == symbol]
    if bars.empty:
        raise ValueError(f"{symbol}: no daily bars in the lake (pm_lake.bars_1d), so no vol forecast")
    panel = fc.build_panel(bars, implied)
    own = "har_iv" if panel["iv"].notna().any() else "har"
    if forecast_var is None:
        last = fc.latest(panel, own)
        if last.empty:
            raise ValueError(f"{symbol}: not enough history for a forecast")
        forecast_var, model = float(last["forecast"].iloc[0]), own
    z = fc.errors(panel, fc.walk_forward(panel, own, ERRORS_START))
    if len(z) < MIN_ERRORS:
        raise ValueError(f"{symbol}: {len(z)} past forecast errors, too few to draw the outlook (needs {MIN_ERRORS})")
    g = panel.sort_values("date")
    shock = fc.shock(panel)
    iv = g["iv"].iloc[-1]
    return Context(symbol, g["date"].iloc[-1], float(g["close"].iloc[-1]), model or own, float(forecast_var),
                   float(g["var"].tail(LONG_RUN).mean()), fc.quantiles(z, [g["date"].iloc[-1] + pd.Timedelta(days=1)], min_obs=MIN_ERRORS)[0],
                   float(shock["cusum"].iloc[-1]), None if pd.isna(iv) else float(iv))


def sessions_between(start: dt.date, end: dt.date) -> int:
    """Weekdays after `start` through `end` (exchange holidays are not taken out)."""
    return int(np.busday_count(start + dt.timedelta(days=1), end + dt.timedelta(days=1)))


def pick_strikes(spec: st.Strategy, quotes: pd.DataFrame, F: float) -> np.ndarray | None:
    """One listed strike per leg: the nearest |delta| to the leg's target (the strike nearest
    the forward for an ATM leg). None if a leg has no listed strike within DELTA_SLACK of its
    target, or if a long and a short leg of one type land on the same strike (no position)."""
    K = []
    for leg in spec.legs:
        side = quotes[(quotes["kind"] == leg.kind) & quotes["delta"].notna() & (quotes["mark"] > 0)]
        if side.empty:
            return None
        if leg.delta is None:
            K.append(float(side.loc[(side["strike"] - F).abs().idxmin(), "strike"]))
            continue
        miss = (side["delta"].abs() - leg.delta).abs()
        if miss.min() > max(0.03, DELTA_SLACK * leg.delta):
            return None
        K.append(float(side.loc[miss.idxmin(), "strike"]))
    legs = list(zip(spec.legs, K, strict=True))
    if any(a.kind == b.kind and a.side != b.side and ka == kb
           for i, (a, ka) in enumerate(legs) for b, kb in legs[i + 1:]):
        return None
    return np.array(K)


def _leg_quotes(quotes: pd.DataFrame, spec: st.Strategy, K: np.ndarray) -> pd.DataFrame:
    rows = [quotes[(quotes["kind"] == leg.kind) & (quotes["strike"] == k)].iloc[0] for leg, k in zip(spec.legs, K, strict=True)]
    return pd.DataFrame(rows).reset_index(drop=True)


def default_expiry(dates: list[str], today: dt.date) -> str | None:
    """The listed expiry nearest ch.TARGET_DTE days out, what the screen shows unless told."""
    ahead = [e for e in dates if dt.date.fromisoformat(e) > today]
    return min(ahead, key=lambda e: (abs((dt.date.fromisoformat(e) - today).days - ch.TARGET_DTE), e), default=None)


def screen(chain: pd.DataFrame, ctx: Context, *, rate: float, dividend: float | None = None,
           grid: int = 61, expiration: str | None = None, listed: list[str] | None = None) -> dict:
    """For one expiry of the chain (`expiration`, else the one nearest a month out): the expiries
    one can pick instead (`listed`, else the chain's own) with their days out, the market
    summary, the smile (quotes and fit), and per library strategy: listed strikes, the credit or
    debit at mid, the spread, max profit and loss, breakevens and the prices that profit,
    capital, greeks, the forecast's probability of profit and 5% tail loss, whether the shock
    gate pauses it, and its P&L at expiry over a grid of prices with the forecast's probability
    of each."""
    q = bt.DIVIDEND.get(ctx.symbol, 0.0) if dividend is None else dividend
    quoted = pd.Timestamp(chain["quote_time"].dropna().max()).tz_convert("America/New_York")
    today = quoted.date()
    quoted_expiries = sorted(chain["expiration"].astype(str).unique())
    expiration = expiration or default_expiry(quoted_expiries, today)
    if expiration not in quoted_expiries or dt.date.fromisoformat(expiration) <= today:
        raise ValueError(f"{ctx.symbol}: no quotes for a {expiration} expiry after {today}")
    g = chain[chain["expiration"] == expiration]
    S = float(g["spot"].iloc[0])
    days = (dt.date.fromisoformat(expiration) - today).days
    T = days / 365.0
    n = max(sessions_between(today, dt.date.fromisoformat(expiration)), 1)
    F = float(px.forward(S, T, rate, q))
    smile = sm.fit(g, F, T)
    var = ctx.variance(n)
    sd = float(np.sqrt(var))
    S_T = st.terminal_prices(F, sd, ctx.zq)                                  # the forecast's price quantiles
    lo, hi = np.quantile(S_T, [0.005, 0.995])
    prices = np.linspace(min(lo, S * 0.8), max(hi, S * 1.2), grid)
    density = np.histogram(S_T, bins=np.r_[prices - (prices[1] - prices[0]) / 2, prices[-1] + (prices[1] - prices[0]) / 2])[0] / len(S_T)
    rows = []
    for name, spec in st.LIBRARY.items():
        K = pick_strikes(spec, g, F)
        if K is None:
            continue
        legs = _leg_quotes(g, spec, K)
        mid = float(np.sum(spec.sides * legs["mark"].to_numpy()))
        half = float(np.sum((legs["ask"] - legs["bid"]).to_numpy() / 2))
        prof = st.profile(spec, K, mid, S)
        look = st.outlook(spec, K, mid + half, prof.capital, F, sd, ctx.zq)
        pnl = st.payoff(spec, K, prices) - mid
        greeks = {k: float(np.sum(spec.sides * legs[k].to_numpy()) * MULTIPLIER) for k in ("delta", "gamma", "theta", "vega")}
        rows.append({
            "name": name, "label": spec.label, "family": spec.family, "view": spec.view, "outlook": spec.outlook,
            "legs": [{"kind": "call" if leg.kind == px.CALL else "put", "side": "buy" if leg.side > 0 else "sell",
                      "strike": float(k), "bid": float(r["bid"]), "ask": float(r["ask"]), "mark": float(r["mark"]),
                      "iv": float(r["iv"]), "delta": float(r["delta"])}
                     for leg, k, (_, r) in zip(spec.legs, K, legs.iterrows(), strict=True)],
            "credit": mid < 0, "premium": abs(mid) * MULTIPLIER, "spread": half * MULTIPLIER,
            "max_profit": prof.max_profit * MULTIPLIER, "max_loss": prof.max_loss * MULTIPLIER,
            "breakevens": list(prof.breakevens), "profit_zones": [list(z) for z in prof.profit_zones],
            "capital": prof.capital * MULTIPLIER, "capital_basis": spec.capital,
            "return_on_capital": -mid / prof.capital if mid < 0 and np.isfinite(prof.capital) and prof.capital > 0 else None,
            "pop": float(look["pop"]), "tail_5": float(look["cvar"]), **greeks,
            "paused": bool(ctx.alarm and mid < 0),
            "pnl": (pnl * MULTIPLIER).round(2).tolist()})
    otm = g[((g["kind"] == px.PUT) & (g["strike"] <= F)) | ((g["kind"] == px.CALL) & (g["strike"] > F))]
    otm = otm[otm["iv"].notna()].sort_values("strike")
    # the fitted curve over the moneyness the fit used: beyond it the quotes are thin and the
    # three-parameter shape is not meant to follow them
    move = smile.atm * np.sqrt(T)
    lo, hi = max(otm["strike"].min(), F * np.exp(sm.Z_FIT[0] * move)), min(otm["strike"].max(), F * np.exp(sm.Z_FIT[1] * move))
    curve = np.linspace(lo, hi, 80) if len(otm) and lo < hi else np.array([])
    return {
        "symbol": ctx.symbol, "quoted_at": quoted.isoformat(timespec="minutes"), "spot": S, "expiration": expiration,
        "expirations": [{"date": e, "days": d} for e in sorted(listed or quoted_expiries)
                        if (d := (dt.date.fromisoformat(e) - today).days) >= 1],
        "days": days, "sessions": n, "forward": F, "rate": rate,
        "atm_iv": smile.atm, "forecast_vol": float(np.sqrt(var / n * fc.TRADING_DAYS)), "model": ctx.model,
        "forecast_date": str(ctx.date.date()), "iv_index": ctx.iv_index, "cusum": ctx.cusum, "alarm": ctx.alarm,
        "shock_threshold": fc.SHOCK,
        "smile": {"strike": otm["strike"].tolist(), "iv": otm["iv"].round(4).tolist(),
                  "fit_strike": curve.round(2).tolist(), "fit_iv": smile.iv(curve, F, T).round(4).tolist()},
        "prices": prices.round(2).tolist(), "density": density.round(4).tolist(),
        "strategies": rows,
    }


def positions(held: pd.DataFrame, contexts: dict[str, Context], *, rate: float, today: dt.date | None = None) -> list[dict]:
    """Each open option with its P&L since opening, position greeks, and the probability that it
    finishes in the money under the forecast (the variance beyond fc.HORIZON sessions is the
    long-run level). A short put's assignment would buy strike x 100 x contracts of stock."""
    today = today or dt.date.today()
    out = []
    for _, p in held.iterrows():
        ctx = contexts.get(p["symbol"])
        expiry = dt.date.fromisoformat(str(p["expiration"]))
        n = max(sessions_between(today, expiry), 1)
        T = (expiry - today).days / 365.0
        itm = None
        if ctx is not None:
            S_T = st.terminal_prices(float(px.forward(ctx.close, T, rate, 0.0)), np.sqrt(ctx.variance(n)), ctx.zq)
            itm = float(np.mean(p["kind"] * (S_T - p["strike"]) > 0))
        qty, mult = float(p["quantity"]), float(p.get("multiplier", MULTIPLIER))
        out.append({
            "symbol": p["symbol"], "expiration": str(p["expiration"]), "strike": float(p["strike"]),
            "kind": "call" if p["kind"] == px.CALL else "put", "quantity": qty, "days": (expiry - today).days,
            "average_price": float(p["average_price"]), "mark": float(p["mark"]),
            "pnl": float((p["mark"] - p["average_price"]) * qty * mult), "iv": float(p["iv"]),
            "delta": float(p["delta"] * qty * mult), "p_itm": itm, "spot": None if ctx is None else ctx.close,
            "assignment": float(p["strike"] * mult * abs(qty)) if qty < 0 and p["kind"] == px.PUT else None,
            "alarm": None if ctx is None else ctx.alarm})
    return out
