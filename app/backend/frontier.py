"""The Overview's efficient frontier, from the portfolio engine's forecasts.

Every point on the curve is one long-only, fully invested mix of the names you hold: for 25
target returns, the mix with the lowest forecast volatility. Expected returns and the
covariance come from the engine (core/engine), annualized from a one-month (21-session)
horizon, so they are forecasts, not last year replayed:

    returns   momentum      12-1 momentum, sized by its measured IC (the only signal with any)
              implied       what your current book implies you expect (Black-Litterman, gamma 5)
              historical    the plain trailing average over `lookback` sessions, for comparison
              zero          no view: every name earns the risk-free rate (only minimum variance)
    risk      forecast      HAR volatilities x QIS correlations (the engine's default)
              historical    trailing 1-year variance x Ledoit-Wolf correlations

Two points place you on it: the account as it is (weights against equity, so margin counts;
borrowed cash costs `borrow`), and the same positions scaled to 1x. The capital market line
runs from the risk-free rate through the max-Sharpe mix (lending) and on at the margin rate
(borrowing). Analysis only.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from core import conventions as cv
from core.engine import PortfolioSpec, Universe
from core.optimizer import Constraints, PortfolioOptimizer

HORIZON = 21
ANNUAL = cv.TRADING_DAYS / HORIZON
RETURN_MODELS = {"momentum": "momentum", "implied": "implied_book", "historical": "zero", "zero": "zero"}
RISK_MODELS = {"forecast": ("har_shrunk", "qis"), "historical": ("trailing", "ledoit_wolf")}
Returns = Literal["momentum", "implied", "historical", "zero"]
Risk = Literal["forecast", "historical"]


def _point(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, cash_return: float = 0.0) -> dict[str, float]:
    x = w.reindex(mu.index).fillna(0.0).to_numpy()
    return {"vol": float(np.sqrt(x @ cov.to_numpy() @ x)), "ret": float(x @ mu.to_numpy()) + cash_return}


def frontier(engine: Any, weights: dict[str, float], *, returns: Returns = "momentum", risk: Risk = "forecast",
             lookback: int = 252, max_weight: float = 1.0, rf: float = 0.04, borrow: float | None = None,
             n_points: int = 25) -> dict[str, Any]:
    borrow = rf if borrow is None else borrow
    book = pd.Series({k: v for k, v in weights.items() if k != "CASH" and abs(v) > 1e-9}, dtype=float)
    vol_model, corr_model = RISK_MODELS[risk]
    spec = PortfolioSpec(universe=Universe(held_only=True), horizon=HORIZON, vol_model=vol_model,
                         corr_model=corr_model, return_model=RETURN_MODELS[returns])
    inputs = engine.inputs(spec, held=set(book.index), book=book)
    names = inputs.symbols
    cov = inputs.cov * ANNUAL
    if returns == "historical":
        trailing = engine.market.total_returns.loc[: inputs.t, names].tail(lookback)
        mu = trailing.mean().fillna(0.0) * cv.TRADING_DAYS
    else:  # the engine's expected excess return over cash, plus cash
        mu = inputs.mu.reindex(names).fillna(0.0) * ANNUAL + rf
    if max_weight * len(names) < 1 - 1e-9:
        raise ValueError(f"a {max_weight:.0%} cap can't hold a fully invested book of {len(names)} names; "
                         f"raise it to at least {math.ceil(100 / len(names))}%")

    opt = PortfolioOptimizer.from_moments(mu, cov)
    limits = Constraints(long_only=True, weight_bounds=(0.0, max_weight))
    curve = opt.efficient_frontier(n_points=n_points, constraints=limits)
    min_var = opt.min_variance(constraints=limits)
    try:
        tangent = opt.max_sharpe(rf=rf, constraints=limits)
    except (ValueError, RuntimeError):  # no name is expected to beat the risk-free rate
        tangent = None

    held = book.reindex(names).fillna(0.0)
    cash = 1.0 - float(held.sum())                      # negative: borrowed on margin
    account = _point(held, mu, cov, cash * (rf if cash >= 0 else borrow))
    mix = _point(held / held.abs().sum(), mu, cov) if held.abs().sum() > 0 else None

    out: dict[str, Any] = {
        "as_of": str(inputs.t.date()), "horizon": HORIZON, "returns": returns, "risk": risk,
        "lookback": lookback, "max_weight": max_weight, "rf": rf, "borrow": borrow,
        "frontier": [{"vol": float(r.achieved_vol), "ret": float(r.achieved_return)} for r in curve.itertuples()],
        "min_variance": {**_point(min_var, mu, cov), "weights": _weights(min_var)},
        "max_sharpe": None, "cml": None,
        "account": {**account, "leverage": float(held.abs().sum()),
                    "sharpe": (account["ret"] - rf) / account["vol"] if account["vol"] > 0 else None},
        "mix": mix,
        "not_modeled": {s: float(book[s]) for s in book.index if s not in names},
        "models": inputs.provenance,
    }
    if tangent is not None:
        t = _point(tangent, mu, cov)
        sharpe = (t["ret"] - rf) / t["vol"]
        right = 1.15 * max([t["vol"], account["vol"]] + [p["vol"] for p in out["frontier"]])
        out["max_sharpe"] = {**t, "sharpe": sharpe, "weights": _weights(tangent)}
        out["cml"] = {"sharpe": sharpe,
                      "lend": [[0.0, rf], [t["vol"], t["ret"]]],
                      "borrow": [[t["vol"], t["ret"]], [right, t["ret"] + (right - t["vol"]) * (t["ret"] - borrow) / t["vol"]]]}
    return out


def _weights(w: pd.Series) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in w.sort_values(ascending=False).items() if v > 5e-4}
