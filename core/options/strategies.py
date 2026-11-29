"""The library of stylized option strategies and their arithmetic.

Each strategy is a set of legs, each leg an option type, a side and a target |delta|
(None = at the money: the strike nearest the forward). A concrete position is the spec plus
one strike per leg, chosen on a smile (backtest) or from a listed chain (screen).

    spec = LIBRARY["iron_condor"]
    K = strikes_on_smile(spec, S, T, r, q, smile)
    cost = value(spec, K, S, T, r, q, smile)       # what opening costs; negative = a credit
    pnl = payoff(spec, K, S_T) - cost              # per share, held to expiry
    p = profile(spec, K, cost, S)                  # max profit and loss, breakevens, profit zones, capital
    outlook(spec, K, cost, capital, F, sd, zq)     # P&L on capital under the vol forecast

Capital is what the position ties up, the denominator of its return:
    "max_loss"  defined-risk spreads and long premium: the worst case at expiry
    "strike"    a cash-secured put: the cash set aside to buy the shares
    "margin"    naked short premium: a stylized 20% of the underlying (Reg T is close)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from core.options import pricing as px
from core.options.smile import Smile, strike_for_delta

NAKED_MARGIN = 0.20


@dataclass(frozen=True)
class Leg:
    kind: int                 # px.CALL or px.PUT
    side: int                 # +1 long, -1 short
    delta: float | None       # |delta| of the strike; None = at the money


@dataclass(frozen=True)
class Strategy:
    name: str
    label: str
    family: str               # "short vol", "long vol", "directional" or "hedge"
    view: str
    legs: tuple[Leg, ...]
    capital: str              # "max_loss", "strike" or "margin"

    @property
    def kinds(self) -> np.ndarray:
        return np.array([leg.kind for leg in self.legs])

    @property
    def sides(self) -> np.ndarray:
        return np.array([leg.side for leg in self.legs])

    @property
    def short_vol(self) -> bool:
        return self.family == "short vol"

    @property
    def outlook(self) -> str:
        """The view it pays on: "range" (short vol), "move" (long vol), else "up" or "down" by the
        sign of its delta (a call leg's delta counts +, a put's -)."""
        if self.family in ("short vol", "long vol"):
            return "range" if self.short_vol else "move"
        net = sum(leg.side * leg.kind * (0.5 if leg.delta is None else leg.delta) for leg in self.legs)
        return "up" if net > 0 else "down"

    @property
    def collects_premium(self) -> bool:
        """Opens for a credit: on a flat smile its short legs are worth more than its long legs."""
        smile = Smile(0.2)
        K = strikes_on_smile(self, 100.0, 30 / 365, 0.0, 0.0, smile)
        return bool(value(self, K, 100.0, 30 / 365, 0.0, 0.0, smile) < 0)


P, C = px.PUT, px.CALL
LIBRARY: dict[str, Strategy] = {s.name: s for s in (
    Strategy("iron_condor", "Iron condor", "short vol", "range-bound: sell the 16-delta strangle, buy 5-delta wings",
             (Leg(P, +1, 0.05), Leg(P, -1, 0.16), Leg(C, -1, 0.16), Leg(C, +1, 0.05)), "max_loss"),
    Strategy("iron_butterfly", "Iron butterfly", "short vol", "pinned near spot: sell the straddle, buy 10-delta wings",
             (Leg(P, +1, 0.10), Leg(P, -1, None), Leg(C, -1, None), Leg(C, +1, 0.10)), "max_loss"),
    Strategy("short_strangle", "Short strangle", "short vol", "range-bound, undefined risk: sell 16-delta put and call",
             (Leg(P, -1, 0.16), Leg(C, -1, 0.16)), "margin"),
    Strategy("short_straddle", "Short straddle", "short vol", "realized vol below implied: sell the ATM put and call",
             (Leg(P, -1, None), Leg(C, -1, None)), "margin"),
    Strategy("long_straddle", "Long straddle", "long vol", "a big move either way: buy the ATM put and call",
             (Leg(P, +1, None), Leg(C, +1, None)), "max_loss"),
    Strategy("long_strangle", "Long strangle", "long vol", "a large move either way, cheaper: buy 25-delta put and call",
             (Leg(P, +1, 0.25), Leg(C, +1, 0.25)), "max_loss"),
    Strategy("put_credit_spread", "Put credit spread", "directional", "mildly bullish: sell the 25-delta put, buy the 10-delta",
             (Leg(P, +1, 0.10), Leg(P, -1, 0.25)), "max_loss"),
    Strategy("call_credit_spread", "Call credit spread", "directional", "mildly bearish: sell the 25-delta call, buy the 10-delta",
             (Leg(C, -1, 0.25), Leg(C, +1, 0.10)), "max_loss"),
    Strategy("cash_secured_put", "Cash-secured put", "directional", "bullish, happy to own: sell the 25-delta put on cash",
             (Leg(P, -1, 0.25),), "strike"),
    Strategy("put_debit_spread", "Put debit spread", "hedge", "a fall: buy the 40-delta put, sell the 15-delta",
             (Leg(P, -1, 0.15), Leg(P, +1, 0.40)), "max_loss"),
)}


def strikes_on_smile(spec: Strategy, S: float, T: float, r: float, q: float, smile: Smile) -> np.ndarray:
    """One strike per leg: the target delta on the smile, or the forward for an ATM leg."""
    F = float(px.forward(S, T, r, q))
    return np.array([F if leg.delta is None else strike_for_delta(leg.kind, leg.delta, S, T, r, q, smile)
                     for leg in spec.legs])


def value(spec: Strategy, K: np.ndarray, S: object, T: object, r: object, q: object,
          smile: Smile | None = None, iv: object = None) -> np.ndarray:
    """Position value per share (long legs count +, short legs -), priced on `smile` or, for a
    chain, at each leg's own implied vol `iv`. K has the legs on its last axis."""
    K = np.asarray(K, dtype=float)
    S, T, r, q = (np.asarray(x, dtype=float)[..., None] for x in (S, T, r, q))
    if iv is None:
        if smile is None:
            raise ValueError("value needs a smile or per-leg implied vols")
        iv = smile.iv(K, px.forward(S, T, r, q), T)
    return np.sum(spec.sides * px.price(spec.kinds, S, K, T, r, q, iv), axis=-1)


def payoff(spec: Strategy, K: np.ndarray, S_T: object) -> np.ndarray:
    """Value at expiry per share, for each terminal price (broadcast against K's leading axes)."""
    S_T = np.asarray(S_T, dtype=float)[..., None]
    return np.sum(spec.sides * np.maximum(spec.kinds * (S_T - np.asarray(K, dtype=float)), 0.0), axis=-1)


@dataclass(frozen=True)
class Profile:
    cost: float               # premium paid to open; negative = credit received
    max_profit: float         # inf when unbounded
    max_loss: float           # positive; inf when unbounded
    breakevens: tuple[float, ...]
    profit_zones: tuple[tuple[float, float], ...]    # expiry prices that make money: (0, b) = below b, (a, inf) = above a
    capital: float


def profile(spec: Strategy, K: np.ndarray, cost: float, S: float) -> Profile:
    """Expiry P&L is piecewise linear in the terminal price, kinked at the strikes: evaluate it at
    zero, at every strike and far above, and read off the extremes and the sign changes."""
    K = np.asarray(K, dtype=float)
    grid = np.unique(np.concatenate([[0.0], K, [K.max() * 4]]))
    pnl = payoff(spec, K, grid) - cost
    up_slope = float(np.sum(spec.sides[spec.kinds == px.CALL]))   # P&L per $1 above the top strike
    max_profit = np.inf if up_slope > 0 else float(pnl.max())
    max_loss = np.inf if up_slope < 0 else float(max(0.0, -pnl.min()))
    crossings = []
    for a, b, pa, pb in zip(grid[:-1], grid[1:], pnl[:-1], pnl[1:], strict=True):
        if pa == 0:
            crossings.append(float(a))
        elif pa * pb < 0:
            crossings.append(float(a - pa * (b - a) / (pb - pa)))
    edges = [0.0, *crossings, np.inf]
    spans = list(pairwise(edges))                                     # the P&L keeps one sign inside each
    probe = np.array([(a + b) / 2 if np.isfinite(b) else max(a, K.max()) * 2 + 1 for a, b in spans])
    gains = payoff(spec, K, probe) - cost
    zones = tuple((float(a), float(b)) for (a, b), g in zip(spans, gains, strict=True) if g > 0)
    if spec.capital == "max_loss":
        capital = max_loss
    elif spec.capital == "strike":
        capital = float(K.max())
    else:
        capital = NAKED_MARGIN * S
    return Profile(float(cost), max_profit, max_loss, tuple(crossings), zones, float(capital))


def terminal_prices(F: object, sd: object, zq: np.ndarray) -> np.ndarray:
    """Prices at expiry, one per error quantile: F * exp(sd * z), rescaled so that their mean
    is the forward. `sd` is the forecast vol over the option's life (sqrt of the forecast
    variance) and zq the quantiles of the forecast's standardized errors (forecast.quantiles),
    so the tails are the ones the forecast has actually missed by, not a lognormal's."""
    F, sd, zq = np.asarray(F, dtype=float)[..., None], np.asarray(sd, dtype=float)[..., None], np.asarray(zq, dtype=float)
    growth = np.exp(sd * zq)
    return F * growth / growth.mean(axis=-1, keepdims=True)


def outlook(spec: Strategy, K: np.ndarray, cost: object, capital: object, F: object, sd: object,
            zq: np.ndarray, *, tail: float = 0.05) -> dict[str, np.ndarray]:
    """What holding to expiry earns on capital if the vol forecast is right in the way it has
    been right before: the mean, sd and `tail` CVaR of the return over the error quantiles,
    and the probability of a profit. `cost` includes the spread paid to open. Leading axes of
    K (legs last), cost, capital, F, sd and zq (quantiles last) broadcast."""
    S_T = terminal_prices(F, sd, zq)                                          # (..., Q)
    K = np.asarray(K, dtype=float)[..., None, :]                              # (..., 1, L)
    pnl = (payoff(spec, K, S_T) - np.asarray(cost, dtype=float)[..., None]) / np.asarray(capital, dtype=float)[..., None]
    worst = np.sort(pnl, axis=-1)[..., :max(1, round(tail * pnl.shape[-1]))]
    pop = np.where(np.isnan(pnl).any(axis=-1), np.nan, (pnl > 0).mean(axis=-1))   # no forecast: unknown, not 0
    return {"mean": pnl.mean(axis=-1), "sd": pnl.std(axis=-1), "cvar": worst.mean(axis=-1), "pop": pop}
