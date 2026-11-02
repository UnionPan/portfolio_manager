"""The decision problem (docs/portfolio-engine.md, section 3):

    maximize   wᵀμ - (gamma/2) wᵀΣw - Σᵢ sᵢ|wᵢ - w⁻ᵢ| - Σᵢ bᵢ (H/252) max(-wᵢ, 0)
    subject to w in the constraint preset (LongOnly or LongShort)

μ is the expected return in excess of cash and Σ the covariance, both per
holding window. (With total returns μ + c and cash earning c on 1 - 1ᵀw, the
objective differs only by the constant c, so the solution is the same.) `frozen` weights are
held names the optimizer may not trade (not eligible: too little data); they
count toward the budget and the gross exposure but contribute no modeled risk.
Solved with cvxpy (Clarabel): convex, so the optimum is global.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from core import conventions as cv
from core.engine.spec import LongOnly, LongShort


@dataclass(frozen=True)
class Solution:
    weights: pd.Series                  # target weights of the optimized names
    status: str
    objective: float
    binding: list[str]                  # constraints at their limit


def solve(mu: pd.Series, cov: pd.DataFrame, w_prev: pd.Series, *, gamma: float,
          constraints: LongOnly | LongShort, spreads: np.ndarray, borrow: np.ndarray,
          horizon: int, frozen: pd.Series | None = None) -> Solution:
    names = list(mu.index)
    n = len(names)
    frozen = frozen if frozen is not None else pd.Series(dtype=float)
    f_sum, f_gross = float(frozen.sum()), float(frozen.abs().sum())
    check_feasible(n, constraints, f_sum, f_gross)
    w = cp.Variable(n)
    prev = w_prev.reindex(names).fillna(0.0).to_numpy()
    sigma = cov.loc[names, names].to_numpy()
    sigma = (sigma + sigma.T) / 2
    objective = (mu.to_numpy() @ w
                 - gamma / 2 * cp.quad_form(w, cp.psd_wrap(sigma))
                 - spreads @ cp.abs(w - prev)
                 - (borrow * horizon / cv.TRADING_DAYS) @ cp.pos(-w))
    cons: list[cp.Constraint] = []
    labels: list[str] = []
    if isinstance(constraints, LongOnly):
        cons += [cp.sum(w) + f_sum == 1, w >= 0, w <= constraints.max_weight]
        labels += ["fully invested", "no shorts", f"max weight {constraints.max_weight:.0%}"]
    else:
        lo, hi = constraints.net
        cons += [cp.norm1(w) + f_gross <= constraints.gross, cp.sum(w) + f_sum >= lo,
                 cp.sum(w) + f_sum <= hi, cp.abs(w) <= constraints.max_weight]
        labels += [f"gross <= {constraints.gross:.0%}", f"net >= {lo:.0%}", f"net <= {hi:.0%}",
                   f"|weight| <= {constraints.max_weight:.0%}"]
    prob = cp.Problem(cp.Maximize(objective), cons)
    prob.solve(solver=cp.CLARABEL)
    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"optimizer failed: {prob.status}")
    x = np.where(np.abs(w.value) < 1e-7, 0.0, w.value)
    binding = []
    for c, label in zip(cons, labels, strict=True):
        dual = np.atleast_1d(c.dual_value) if c.dual_value is not None else np.array([0.0])
        if np.any(np.abs(dual) > 1e-6):
            binding.append(label)
    return Solution(pd.Series(x, index=names), prob.status, float(prob.value), binding)


class InfeasibleSpecError(ValueError):
    """The constraints cannot all hold for this universe; the message says which."""


def check_feasible(n: int, constraints: LongOnly | LongShort, f_sum: float = 0.0, f_gross: float = 0.0) -> None:
    cap = n * constraints.max_weight
    if isinstance(constraints, LongOnly):
        if cap + f_sum < 1 - 1e-9:
            raise InfeasibleSpecError(f"fully invested needs 100%, but {n} tickers x max weight "
                                 f"{constraints.max_weight:.0%} = {cap:.0%} (+ {f_sum:.0%} frozen)")
        return
    lo, hi = constraints.net
    if lo > hi:
        raise InfeasibleSpecError(f"net range {lo:.0%}..{hi:.0%} is empty")
    if cap + f_sum < lo - 1e-9:
        raise InfeasibleSpecError(f"net >= {lo:.0%} needs more than {n} tickers x max weight "
                             f"{constraints.max_weight:.0%} = {cap:.0%} (+ {f_sum:.0%} frozen)")
    if -cap + f_sum > hi + 1e-9:
        raise InfeasibleSpecError(f"net <= {hi:.0%} is out of reach with {f_sum:.0%} frozen")
    if f_gross + max(0.0, lo - f_sum, f_sum - hi) > constraints.gross + 1e-9:
        raise InfeasibleSpecError(f"gross <= {constraints.gross:.0%} leaves no room: frozen tickers already use "
                             f"{f_gross:.0%} and the net range needs {max(0.0, lo - f_sum, f_sum - hi):.0%} more")


def flat_covariance(cov: pd.DataFrame) -> pd.DataFrame:
    """The same vols with every pair at the average pairwise correlation (floored at 0).

    The optimizer exploits estimation error in Σ̂: it favors names whose vol is
    under-forecast and hedges that look better than they turn out to be, so the
    model understates the risk of the books it builds (docs/portfolio-engine.md,
    section 9). This check credits a hedge only with the average correlation, so
    it cannot be exploited the same way; reported risk is the larger of the two.
    """
    s = cov.to_numpy()
    sd = np.sqrt(np.diag(s))
    n = len(sd)
    corr = s / np.outer(sd, sd)
    avg = max(0.0, float((corr.sum() - n) / (n * (n - 1)))) if n > 1 else 0.0
    flat = np.full((n, n), avg)
    np.fill_diagonal(flat, 1.0)
    return pd.DataFrame(flat * np.outer(sd, sd), index=cov.index, columns=cov.columns)


def book_variance(w: pd.Series, cov: pd.DataFrame) -> float:
    """The reported variance of a book: wᵀΣw or, if larger, the same with flat_covariance.
    Names outside `cov` count as zero; callers list them."""
    x = w.reindex(cov.index).fillna(0.0).to_numpy()
    return max(float(x @ cov.to_numpy() @ x), float(x @ flat_covariance(cov).to_numpy() @ x))


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Euler decomposition: each name's share of portfolio variance (sums to 1)."""
    names = list(w.index)
    s = cov.loc[names, names].to_numpy()
    x = w.to_numpy()
    var = float(x @ s @ x)
    if var <= 0:
        return pd.Series(0.0, index=names)
    return pd.Series(x * (s @ x) / var, index=names)
