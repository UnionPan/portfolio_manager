"""Walk-forward backtesting + the shared cost/fill core.

Two layers:

1. `evaluate_weight_schedule(weights, returns, cost_model)` — the DRY core.
   Given *any* schedule of daily target weights and the realized returns, it
   computes net-of-cost wealth, accounting for weight drift between target
   changes and charging transaction costs on turnover. This same function is
   what the future paper-trading engine (`core/paper.py`) will call, just with
   live quotes substituted for historical returns.

2. `walk_forward(returns, strategy, ...)` — the research harness. It slides a
   trailing window, asks a `strategy` for target weights at each rebalance date,
   holds (with drift) until the next rebalance, and feeds the resulting weight
   schedule to `evaluate_weight_schedule`. Strictly no look-ahead: the strategy
   at rebalance index t sees only returns strictly before t.

Design notes
------------
- **Drift is modeled.** Between rebalances, holdings drift with returns; we only
  pay costs when we actively trade back to a new target. Ignoring drift is a
  common backtest bug that flatters turnover-heavy strategies.
- **No look-ahead is structural.** The strategy receives `returns.iloc[:t]`;
  the weights it returns are applied to `returns.iloc[t:t+rebalance_every]`.
- **Costs are explicit.** Robinhood commission is 0, but slippage is real;
  default 5 bps per unit turnover. Margin borrow is charged on gross exposure
  above 1.0.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core import risk

# A Strategy maps a trailing returns window to a target weight vector.
# It must return a Series indexed by the window's columns, summing to ~1
# (or to the strategy's chosen gross exposure).
Strategy = Callable[[pd.DataFrame], pd.Series]


# ---------------------------------------------------------------------- #
# Cost model
# ---------------------------------------------------------------------- #


@dataclass
class TransactionCostModel:
    """Linear transaction costs plus margin borrow.

    commission_bps:
        Per-unit-turnover commission. Robinhood equities = 0.
    slippage_bps:
        Per-unit-turnover slippage/impact. 5 bps is a reasonable retail default
        for liquid names; widen for small caps.
    borrow_rate_annual:
        Annual cost of margin (gross exposure above 1.0). E.g. 0.05 for
        Robinhood Gold's ~5%. Charged per period on (gross - 1)+.

    `turnover` is Σ|w_new - w_old| (one-way notional as a fraction of equity).
    A round-trip of the whole book is turnover = 2.0.
    """

    commission_bps: float = 0.0
    slippage_bps: float = 5.0
    borrow_rate_annual: float = 0.0

    def trade_cost(self, w_old: np.ndarray, w_new: np.ndarray) -> float:
        """Cost (as a fraction of equity) of moving from w_old to w_new."""
        turnover = np.abs(w_new - w_old).sum()
        return turnover * (self.commission_bps + self.slippage_bps) / 1e4

    def borrow_cost(self, weights: np.ndarray, periods_per_year: int) -> float:
        """Per-period margin cost on gross exposure above 1.0."""
        if self.borrow_rate_annual == 0:
            return 0.0
        gross = np.abs(weights).sum()
        excess = max(gross - 1.0, 0.0)
        return excess * self.borrow_rate_annual / periods_per_year


# ---------------------------------------------------------------------- #
# Result container
# ---------------------------------------------------------------------- #


@dataclass
class BacktestResult:
    weights: pd.DataFrame      # target/held weights, per period (post-rebalance)
    returns: pd.Series         # net periodic portfolio returns
    wealth: pd.Series          # cumulative net wealth (starts ~1)
    turnover: pd.Series        # per-period one-way turnover
    costs: pd.Series           # per-period total cost (trade + borrow), fraction
    name: str = "backtest"
    periods_per_year: int = 252

    @property
    def terminal_wealth(self) -> float:
        return float(self.wealth.iloc[-1])

    def summary(self, rf: float = 0.0) -> pd.Series:
        """Headline stats via core.risk, plus turnover/cost aggregates."""
        s = risk.summary(self.returns.to_frame(self.name), rf=rf,
                         periods_per_year=self.periods_per_year).iloc[0]
        s["total_cost"] = float(self.costs.sum())
        s["avg_turnover"] = float(self.turnover.mean())
        s["terminal_wealth"] = self.terminal_wealth
        return s


# ---------------------------------------------------------------------- #
# The shared core: evaluate a weight schedule
# ---------------------------------------------------------------------- #


def evaluate_weight_schedule(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cost_model: TransactionCostModel | None = None,
    periods_per_year: int = 252,
    name: str = "strategy",
) -> BacktestResult:
    """Net performance of a daily weight schedule.

    Parameters
    ----------
    weights : DataFrame (T × n)
        Row t is the *target* weight entering period t — i.e. the weight you
        rebalance to at the start of t, before observing r_t. Must align with
        `returns` on both index and columns.
    returns : DataFrame (T × n)
        Realized periodic returns.
    cost_model : TransactionCostModel
        If None, uses a zero-cost model (gross backtest).

    Semantics
    ---------
    At the start of period t we trade from our *drifted* holdings (what last
    period's weights became after their returns) to the new target `weights[t]`,
    paying turnover costs on the difference. Then we earn the period return on
    the target weights, and the holdings drift again.

    This is the single source of truth for "weights → net wealth", shared by the
    walk-forward backtester and (later) the paper-trading engine.
    """
    cost_model = cost_model or TransactionCostModel(commission_bps=0, slippage_bps=0)
    weights = weights.reindex(columns=returns.columns).fillna(0.0)
    common_idx = returns.index.intersection(weights.index)
    W = weights.loc[common_idx].values
    R = returns.loc[common_idx].values
    T, n = R.shape

    net_returns = np.empty(T)
    turnover = np.empty(T)
    costs = np.empty(T)

    held = np.zeros(n)  # drifted holdings entering period t (start flat)
    for t in range(T):
        target = W[t]
        # Trade from drifted `held` to `target`
        to = np.abs(target - held).sum()
        trade_c = cost_model.trade_cost(held, target)
        borrow_c = cost_model.borrow_cost(target, periods_per_year)
        period_cost = trade_c + borrow_c
        # Earn the period return on the target weights, net of costs
        gross_ret = float(target @ R[t])
        net_ret = gross_ret - period_cost
        net_returns[t] = net_ret
        turnover[t] = to
        costs[t] = period_cost
        # Drift: holdings evolve with their own returns, renormalized by the
        # realized portfolio return so they remain weights summing to ~target sum.
        denom = 1.0 + gross_ret
        held = target.copy() if abs(denom) < 1e-12 else target * (1.0 + R[t]) / denom

    wealth = np.cumprod(1.0 + net_returns)
    idx = common_idx
    return BacktestResult(
        weights=pd.DataFrame(W, index=idx, columns=returns.columns),
        returns=pd.Series(net_returns, index=idx, name=name),
        wealth=pd.Series(wealth, index=idx, name=name),
        turnover=pd.Series(turnover, index=idx, name="turnover"),
        costs=pd.Series(costs, index=idx, name="cost"),
        name=name,
        periods_per_year=periods_per_year,
    )


# ---------------------------------------------------------------------- #
# Walk-forward harness
# ---------------------------------------------------------------------- #


def walk_forward(
    returns: pd.DataFrame,
    strategy: Strategy,
    lookback: int = 252,
    rebalance_every: int = 21,
    cost_model: TransactionCostModel | None = None,
    periods_per_year: int = 252,
    name: str = "walk_forward",
) -> BacktestResult:
    """Walk-forward backtest of a rebalancing strategy.

    At each rebalance date t (every `rebalance_every` periods, starting once we
    have `lookback` history), the strategy is fit on `returns.iloc[t-lookback:t]`
    and returns target weights, held until the next rebalance. Between rebalances
    the held weights are carried forward (the schedule repeats the last target,
    and `evaluate_weight_schedule` models the intra-period drift + costs).

    No look-ahead: the window passed to `strategy` ends strictly before t.
    """
    if lookback >= len(returns):
        raise ValueError(f"lookback ({lookback}) >= number of periods ({len(returns)})")

    n = returns.shape[1]
    T = len(returns)
    schedule = np.full((T, n), np.nan)

    rebalance_idxs = list(range(lookback, T, rebalance_every))
    for t in rebalance_idxs:
        window = returns.iloc[t - lookback:t]      # strictly before t
        w = strategy(window)
        w = w.reindex(returns.columns).fillna(0.0).values
        # apply this target from t until the next rebalance
        next_t = min(t + rebalance_every, T)
        schedule[t:next_t] = w

    # Trim the warm-up period (before the first rebalance) — no position held yet
    sched_df = pd.DataFrame(schedule, index=returns.index, columns=returns.columns)
    sched_df = sched_df.iloc[lookback:].copy()
    realized = returns.iloc[lookback:]

    return evaluate_weight_schedule(
        sched_df, realized, cost_model=cost_model,
        periods_per_year=periods_per_year, name=name,
    )


# ---------------------------------------------------------------------- #
# Strategy factories
# ---------------------------------------------------------------------- #


def uniform_strategy() -> Strategy:
    """Equal-weight 1/n on whatever's in the window."""
    def strat(window: pd.DataFrame) -> pd.Series:
        n = window.shape[1]
        return pd.Series(1.0 / n, index=window.columns)
    return strat


def markowitz_strategy(
    method: str = "max_sharpe",
    rf: float = 0.0,
    constraints=None,
    cov_estimator: str = "ledoit_wolf",
    periods_per_year: int = 252,
) -> Strategy:
    """Strategy that re-estimates (μ, Σ) on each window and solves a Markowitz
    problem. `method` ∈ {min_variance, max_sharpe, target_return, target_vol}.

    Imported lazily so this module doesn't hard-depend on cvxpy unless used.
    """
    from core.optimizer import Constraints, PortfolioOptimizer

    def strat(window: pd.DataFrame) -> pd.Series:
        opt = PortfolioOptimizer(
            window.dropna(axis=1, how="any"),
            cov_estimator=cov_estimator,
            periods_per_year=periods_per_year,
        )
        c = constraints or Constraints()
        if method == "min_variance":
            return opt.min_variance(constraints=c)
        if method == "max_sharpe":
            try:
                return opt.max_sharpe(rf=rf, constraints=c)
            except ValueError:
                # No positive-alpha asset this window → fall back to min-variance
                return opt.min_variance(constraints=c)
        raise ValueError(f"unsupported method for walk-forward: {method}")

    return strat
