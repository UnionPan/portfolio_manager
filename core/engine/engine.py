"""The portfolio engine: inputs, decisions (and, in backtest.py, walk-forward tests).

    from core.engine import Engine, PortfolioSpec, Universe, LongShort
    eng = Engine.from_bigquery()
    spec = PortfolioSpec(universe=Universe(sectors=("Semiconductors",)), horizon=3)
    d = eng.decide(spec, w_prev=current_weights)     # weights as fractions of the account
    d.table()                                         # per name: weight, trade, risk share, why
    d.summary()

Proposals only: nothing here places an order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core import conventions as cv
from core.costs import CostModel
from core.engine import explain
from core.engine import models as reg
from core.engine.market import MarketData, MarketView
from core.engine.optimize import flat_covariance, risk_contributions, solve
from core.engine.spec import PortfolioSpec


@dataclass
class Inputs:
    """μ̂ and Σ̂ for one decision, with where they came from."""

    t: pd.Timestamp
    horizon: int
    symbols: list[str]
    mu: pd.Series                     # expected return over the holding window, in excess of cash
    cov: pd.DataFrame                 # covariance over the holding window
    vol: pd.Series                    # sqrt(diag(cov))
    corr: pd.DataFrame
    provenance: dict[str, str]
    dropped: dict[str, list[str]] = field(default_factory=dict)   # reason -> symbols
    cash: float = 0.0                 # cash return over the holding window


@dataclass
class Decision:
    spec: PortfolioSpec
    inputs: Inputs
    weights: pd.Series                # target (optimized + frozen)
    prev: pd.Series
    frozen: pd.Series                 # held names the optimizer could not trade
    marginal: pd.DataFrame            # per optimized name: mu, risk, risk_prev, gain, spread, borrow_rate
    risk_by_name: pd.Series
    risk_by_sector: pd.Series
    costs: pd.DataFrame               # per name: trade, spread_cost, borrow_cost
    expected_return: float            # over the window, incl. cash
    variance: float                   # the optimizer's model, modeled names only
    variance_flat: float              # every pair at the average correlation (optimize.flat_covariance)
    utility: float
    status: str
    binding: list[str]
    sectors: pd.Series                # symbol -> sector (catalog)

    @property
    def trades(self) -> pd.Series:
        names = sorted(set(self.weights.index) | set(self.prev.index))
        return (self.weights.reindex(names).fillna(0.0) - self.prev.reindex(names).fillna(0.0)).rename("trade")

    @property
    def variance_reported(self) -> float:
        """The risk to quote: the larger of the model and the flat-correlation check."""
        return max(self.variance, self.variance_flat)

    @property
    def vol_annualized(self) -> float:
        return self._annualize(self.variance_reported)

    def _annualize(self, variance: float) -> float:
        return float(np.sqrt(variance * cv.TRADING_DAYS / self.inputs.horizon))

    def table(self) -> pd.DataFrame:
        """One row per name with a position before or after, and the reason for its trade
        (core/engine/explain.py)."""
        names = sorted(set(self.weights.index[self.weights.abs() > 1e-6])
                       | set(self.prev.index[self.prev.abs() > 1e-6]))
        t = pd.DataFrame({"sector": self.sectors.reindex(names), "prev": self.prev.reindex(names).fillna(0.0),
                          "target": self.weights.reindex(names).fillna(0.0)})
        t["trade"] = t["target"] - t["prev"]
        t["risk_share"] = self.risk_by_name.reindex(names)
        t["vol_ann"] = (self.inputs.vol * np.sqrt(cv.TRADING_DAYS / self.inputs.horizon)).reindex(names)
        t = t.join(self.marginal, how="left")
        t["frozen"] = t.index.isin(self.frozen.index)
        t["reason"] = explain.reasons(t, cap=self.spec.constraints.max_weight, binding=self.binding,
                                      horizon=self.inputs.horizon, zero_view=self.spec.return_model == "zero",
                                      dropped=self.inputs.dropped)
        return t.sort_values("target", key=np.abs, ascending=False)

    def summary(self) -> dict[str, Any]:
        h = self.inputs.horizon
        return {
            "as_of": str(self.inputs.t.date()), "horizon": h, "status": self.status,
            "names": int((self.weights.abs() > 1e-6).sum()),
            "gross": float(self.weights.abs().sum()), "net": float(self.weights.sum()),
            "expected_return": self.expected_return,
            "expected_return_ann": self.expected_return * cv.TRADING_DAYS / h,
            "vol": float(np.sqrt(self.variance_reported)), "vol_ann": self.vol_annualized,
            "vol_ann_model": self._annualize(self.variance), "vol_ann_flat": self._annualize(self.variance_flat),
            "turnover": float(self.trades.abs().sum()), "cost": float(self.costs[["spread_cost", "borrow_cost"]].sum().sum()),
            "utility": self.utility, "binding": self.binding, "provenance": self.inputs.provenance,
            "dropped": self.inputs.dropped, "frozen": list(self.frozen.index),
        }


class Engine:
    def __init__(self, market: MarketData, costs: CostModel | None = None) -> None:
        self.market = market
        self.costs = costs or market.costs or CostModel()
        self._models: dict[tuple, Any] = {}

    @classmethod
    def from_bigquery(cls, **kw: Any) -> Engine:
        return cls(MarketData.from_bigquery(**kw))

    # ---- models ---------------------------------------------------------- #

    def model(self, kind: str, name: str, **params: Any) -> Any:
        registry = {"vol": reg.VOL_MODELS, "corr": reg.CORR_MODELS, "returns": reg.RETURN_MODELS}[kind]
        if name not in registry:
            raise ValueError(f"unknown {kind} model {name!r}; choose from {sorted(registry)}")
        key = (kind, name, repr(sorted(params.items())))
        if key not in self._models:
            self._models[key] = registry[name][0](**params)
        return self._models[key]

    def cost_model(self, spec: PortfolioSpec) -> CostModel:
        """The market's trading costs with the spec's borrow overrides (what decisions and backtests charge)."""
        return CostModel(self.costs.half_spread, {**self.costs.borrow, **spec.borrow},
                         self.costs.default_half_spread, self.costs.default_borrow)

    # ---- universe -------------------------------------------------------- #

    def resolve_universe(self, spec: PortfolioSpec, view: MarketView,
                         held: set[str]) -> tuple[list[str], dict[str, list[str]]]:
        u = spec.universe
        cat = view.universe[view.universe["asset_class"].isin(u.asset_classes)]
        cand = set(cat["symbol"])
        if u.symbols:
            cand &= set(u.symbols)
        if u.sectors:
            cand &= set(cat.loc[cat["sector"].isin(u.sectors), "symbol"])
        if u.held_only:
            cand &= held
        if u.include_held:
            cand |= held & set(cat["symbol"])
        dropped: dict[str, list[str]] = {}
        eligible = set(view.eligible(u.min_history))
        if short := sorted(cand - eligible):
            dropped[f"under {u.min_history} sessions of data or no bar on {view.t.date()}"] = short
        cand &= eligible
        if u.top_n is not None and len(cand) > u.top_n:
            liq = view.liquidity().reindex(sorted(cand)).fillna(0.0)
            keep = set(liq.sort_values(ascending=False).index[: u.top_n]) | (held & cand if u.include_held else set())
            if cut := sorted(cand - keep):
                dropped[f"outside the top {u.top_n} by dollar volume"] = cut
            cand = keep
        return sorted(cand), dropped

    # ---- inputs and decisions ------------------------------------------- #

    def inputs(self, spec: PortfolioSpec, as_of: Any = None, held: set[str] | None = None,
               book: pd.Series | None = None) -> Inputs:
        view = self.market.view(as_of)
        h = spec.horizon
        symbols, dropped = self.resolve_universe(spec, view, held or set())
        if len(symbols) < 2:
            raise ValueError(f"need at least 2 eligible tickers, got {symbols}")
        vol_model = self.model("vol", spec.vol_model)
        var = vol_model.forecast(view, symbols, h)
        provenance = {"vol": vol_model.describe(view, h)}
        if (missing := var[var.isna()].index.tolist()) and spec.vol_model != "ewma":
            ewma = self.model("vol", "ewma").forecast(view, missing, h)
            var = var.fillna(ewma)
            provenance["vol_fallback"] = f"EWMA for {', '.join(missing)}"
        if no_vol := var[var.isna() | (var <= 0)].index.tolist():
            dropped["no vol forecast"] = no_vol
            symbols = [s for s in symbols if s not in no_vol]
            var = var.reindex(symbols)
        corr_model = self.model("corr", spec.corr_model)
        corr = corr_model.correlation(view, symbols)
        provenance["corr"] = corr_model.describe(view)
        sd = np.sqrt(var.to_numpy())
        cov = pd.DataFrame(corr.to_numpy() * np.outer(sd, sd), index=symbols, columns=symbols)
        vol = pd.Series(sd, index=symbols)
        ret_model = self.model("returns", spec.return_model, **spec.return_params)
        cash = spec.cash_rate * h / cv.TRADING_DAYS
        mu = ret_model.expected(view, symbols, h, vol, cov, book=book, cash=cash).reindex(symbols).fillna(0.0)
        provenance["returns"] = ret_model.describe(view, h)
        provenance["data"] = f"through {view.t.date()} ({self.market.source})"
        return Inputs(view.t, h, symbols, mu, cov, vol, corr, provenance, dropped, cash)

    def decide(self, spec: PortfolioSpec, w_prev: pd.Series | None = None, as_of: Any = None) -> Decision:
        prev = (w_prev if w_prev is not None else pd.Series(dtype=float)).drop(labels=["CASH"], errors="ignore")
        prev = prev[prev.abs() > 1e-9].astype(float)
        inputs = self.inputs(spec, as_of, held=set(prev.index), book=prev)
        frozen = prev.drop(labels=inputs.symbols, errors="ignore")
        costs = self.cost_model(spec)
        sol = solve(inputs.mu, inputs.cov, prev, gamma=spec.gamma, constraints=spec.constraints,
                    spreads=costs.spreads(inputs.symbols), borrow=costs.borrow_rates(inputs.symbols),
                    horizon=spec.horizon, frozen=frozen)
        w = sol.weights
        target = pd.concat([w, frozen])
        x, s = w.to_numpy(), inputs.cov.to_numpy()
        variance = float(x @ s @ x)
        variance_flat = float(x @ flat_covariance(inputs.cov).to_numpy() @ x)
        expected = inputs.cash + float(inputs.mu @ w)       # cash on everything, plus the excess on w
        risk_prev = spec.gamma * (s @ prev.reindex(inputs.symbols).fillna(0.0).to_numpy())
        marginal = pd.DataFrame({"mu": inputs.mu, "risk": spec.gamma * (s @ x), "risk_prev": risk_prev,
                                 "gain": inputs.mu.to_numpy() - risk_prev,
                                 "spread": costs.spreads(inputs.symbols),
                                 "borrow_rate": costs.borrow_rates(inputs.symbols)}, index=inputs.symbols)
        sectors = self.market.universe.set_index("symbol")["sector"]
        rc = risk_contributions(w, inputs.cov)
        d = Decision(spec=spec, inputs=inputs, weights=target, prev=prev, frozen=frozen, marginal=marginal,
                     risk_by_name=rc, risk_by_sector=rc.groupby(sectors.reindex(rc.index).fillna("Other")).sum(),
                     costs=costs.breakdown(target, prev, spec.horizon), expected_return=expected,
                     variance=variance, variance_flat=variance_flat, utility=sol.objective,
                     status=sol.status, binding=sol.binding, sectors=sectors)
        return d
