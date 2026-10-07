"""Walk-forward decision backtests: what a policy earns net of costs (success criterion 3).

    res = decision_backtest(engine, spec, start="2020-01-02")         # rebalance every H sessions
    res.summary()                    # net return, vol, Sharpe, drawdown, turnover, cost, risk calibration
    compare(res, baseline)           # paired test of net returns window by window

Every H sessions, at decision date t, the policy sees data through t and the book
as it stood at the close of t (drifted since the last trade; the move during
t+1 is not known yet, docs/portfolio-engine.md section 3). It trades at the close
of t+1 from the book as it actually stands then, pays the half-spread on every
change and the spec's borrow rates on shorts (Engine.cost_model), and holds over
sessions t+2 .. t+1+H:

    net return = Σ w_i R_i + cash (1 - Σ w_i) - costs

then the book drifts with the realized returns into the next decision. A day
without a trade (a halt) counts as flat.

Policies are a PortfolioSpec (the engine decides) or a baseline from BASELINES
(equal weight, inverse vol) over the same universe. Caveats, which matter for
absolute numbers more than for comparisons between policies on the same data:
the universe is today's catalog (names are in it partly because they did well,
which flatters momentum and long books), and spreads are today's quotes applied
to all of history.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from core import conventions as cv
from core.engine.backtest import window_returns
from core.engine.engine import Engine
from core.engine.optimize import flat_covariance
from core.engine.signals import hac_t
from core.engine.spec import LongOnly, PortfolioSpec, Universe

# A baseline: (engine, t, spec) -> target weights over the spec's universe.
Baseline = Callable[[Engine, pd.Timestamp, PortfolioSpec], pd.Series]


def _equal_weight(engine: Engine, t: pd.Timestamp, spec: PortfolioSpec) -> pd.Series:
    symbols = engine.resolve_universe(spec, engine.market.view(t), set())[0]
    return pd.Series(1.0 / len(symbols), index=symbols)


def _inverse_vol(engine: Engine, t: pd.Timestamp, spec: PortfolioSpec) -> pd.Series:
    vol = engine.inputs(replace(spec, return_model="zero"), as_of=t).vol
    w = 1.0 / vol
    return w / w.sum()


BASELINES: dict[str, Baseline] = {"equal_weight": _equal_weight, "inverse_vol": _inverse_vol}


@dataclass
class DecisionBacktest:
    name: str
    horizon: int
    rows: pd.DataFrame   # t, gross_return, cost, cash_return, net_return, predicted, turnover, gross, net, names, flat
    meta: dict = field(default_factory=dict)
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)    # target book per decision date (t x symbol)

    def summary(self) -> dict[str, float]:
        r = self.rows
        per_year = cv.TRADING_DAYS / self.horizon
        nav = (1 + r["net_return"]).cumprod()
        excess = r["net_return"] - r["cash_return"]
        years = len(r) / per_year
        sd = float(excess.std())
        # risk calibration: realized squared excess return over the predicted variance
        active = r["predicted"] > 0
        return {
            "windows": float(len(r)),
            "ann_return": float(nav.iloc[-1] ** (1 / years) - 1) if len(r) else float("nan"),
            "ann_vol": sd * math.sqrt(per_year),
            "sharpe": float(excess.mean() / sd * math.sqrt(per_year)) if sd > 0 else float("nan"),
            "max_drawdown": float((nav / nav.cummax() - 1).min()),
            "turnover_ann": float(r["turnover"].mean() * per_year),
            "cost_ann": float(r["cost"].mean() * per_year),
            "avg_gross": float(r["gross"].mean()),
            "avg_net": float(r["net"].mean()),
            "risk_bias": float((excess[active] ** 2).mean() / r.loc[active, "predicted"].mean())
                         if active.any() else float("nan"),
            # is the return over cash distinguishable from zero? (HAC)
            "t_excess": hac_t(excess.to_numpy(), int(4 * (len(r) / 100) ** (2 / 9))),
        }

    def nav(self) -> pd.Series:
        return (1 + self.rows.set_index("t")["net_return"]).cumprod().rename(self.name)


def compare(a: DecisionBacktest, b: DecisionBacktest) -> dict[str, float]:
    """Is a's net return higher than b's, window by window? (paired, HAC t-statistic)"""
    x = a.rows.set_index("t")["net_return"]
    y = b.rows.set_index("t")["net_return"]
    d = (x - y).dropna()
    per_year = cv.TRADING_DAYS / a.horizon
    t = hac_t(d.to_numpy(), int(4 * (len(d) / 100) ** (2 / 9)))
    return {"diff_ann": float(d.mean() * per_year), "t": t, "windows": float(len(d)),
            # one-sided p-value of "a earns no more than b"
            "p_a_better": float(0.5 * math.erfc(t / math.sqrt(2))) if np.isfinite(t) else float("nan")}


def decision_backtest(engine: Engine, spec: PortfolioSpec, *, baseline: str | None = None,
                      start: str = "2020-01-02", end: str | None = None, name: str | None = None
                      ) -> DecisionBacktest:
    """Rebalance every spec.horizon sessions from `start`; `baseline` replaces the
    optimizer with a rule from BASELINES (weights over the spec's universe)."""
    h = spec.horizon
    sessions = engine.market.sessions
    lo = int(np.searchsorted(sessions, np.datetime64(pd.Timestamp(start))))
    hi = int(np.searchsorted(sessions, np.datetime64(pd.Timestamp(end)), side="right")) if end else len(sessions)
    daily_cash = spec.cash_rate / cv.TRADING_DAYS
    cash_return = daily_cash * h
    costs = engine.cost_model(spec)
    known = pd.Series(dtype=float)                  # the book at the close of the decision date (start in cash)
    actual = pd.Series(dtype=float)                 # the book at the trade, a session later
    rows: list[tuple[Any, ...]] = []
    targets: dict[pd.Timestamp, pd.Series] = {}
    for i in range(lo, hi - h - cv.LAG, h):
        t = pd.Timestamp(sessions[i])
        window = window_returns(engine, t, h)
        if window.empty:
            break
        if baseline is None:
            d = engine.decide(spec, w_prev=known, as_of=t)
            target, predicted = d.weights[d.weights.abs() > 1e-9], d.variance_reported
        else:
            target = BASELINES[baseline](engine, t, spec)
            cov = engine.inputs(replace(spec, return_model="zero"), as_of=t).cov
            x = target.reindex(cov.index).fillna(0.0).to_numpy()
            predicted = max(float(x @ cov.to_numpy() @ x), float(x @ flat_covariance(cov).to_numpy() @ x))
        trade_cost = costs.breakdown(target, actual, h)[["spread_cost", "borrow_cost"]].to_numpy().sum()
        daily = window.reindex(columns=target.index)
        flat = int(daily.isna().any().sum())
        daily = daily.fillna(0.0)
        invested = float(target.sum())
        r = (1 + daily).prod() - 1                          # over the window, sessions t+2 .. t+1+H
        r_known = (1 + daily.iloc[: h - 1]).prod() - 1      # up to the close of the next decision date
        gross_return = float(target @ r) + cash_return * (1 - invested)
        net_return = gross_return - trade_cost
        known_return = float(target @ r_known) + daily_cash * (h - 1) * (1 - invested) - trade_cost
        turnover = float(target.sub(actual, fill_value=0.0).abs().sum())
        rows.append((t, gross_return, trade_cost, cash_return, net_return, predicted, turnover,
                     float(target.abs().sum()), invested, int((target.abs() > 1e-6).sum()), flat))
        targets[t] = target
        # both as shares of the account: what the next decision knows, and what it actually trades from
        known = target * (1 + r_known) / (1 + known_return)
        actual = target * (1 + r) / (1 + net_return)
    df = pd.DataFrame(rows, columns=["t", "gross_return", "cost", "cash_return", "net_return", "predicted",
                                     "turnover", "gross", "net", "names", "flat"])
    label = name or baseline or f"{spec.return_model}_{spec.constraints.name}_g{spec.gamma:g}"
    return DecisionBacktest(label, h, df, {"start": start, "end": end, "baseline": baseline, "spec": repr(spec)},
                            pd.DataFrame(targets).T.fillna(0.0))


def stock_universe(top_n: int | None = 60) -> Universe:
    """The backtest universe: stocks with a year of history, the most liquid `top_n` at each date."""
    return Universe(asset_classes=("stock",), include_held=True, min_history=252, top_n=top_n)


def default_grid(horizon: int, top_n: int | None = 60) -> dict[str, tuple[PortfolioSpec, str | None]]:
    """Policies compared in docs/portfolio-engine.md, section 10: name -> (spec, baseline)."""
    from core.engine.spec import LongShort

    u = stock_universe(top_n)
    lo, ls = LongOnly(max_weight=0.10), LongShort(gross=1.5, net=(0.0, 1.0), max_weight=0.10)
    spec = lambda **kw: PortfolioSpec(universe=u, horizon=horizon, **kw)  # noqa: E731
    return {
        "equal_weight": (spec(constraints=lo, return_model="zero"), "equal_weight"),
        "inverse_vol": (spec(constraints=lo, return_model="zero"), "inverse_vol"),
        "min_variance": (spec(constraints=lo, return_model="zero"), None),
        "momentum_long_only": (spec(constraints=lo, return_model="momentum"), None),
        "momentum_long_short": (spec(constraints=ls, return_model="momentum"), None),
        "momentum_long_short_g2": (spec(constraints=ls, return_model="momentum", gamma=2.0), None),
        "reversal_long_short": (spec(constraints=ls, return_model="reversal"), None),
    }
