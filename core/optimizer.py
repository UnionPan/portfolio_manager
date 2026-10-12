"""Portfolio optimization (Markowitz family).

This module contains the classical mean-variance machinery, done carefully:

- **Inputs are *estimates*, not facts.** Sample means are notoriously noisy;
  optimizers happily allocate 80% to whatever ticker had a lucky run. The
  remedies built in here:
    - `ledoit_wolf_covariance` shrinks the sample covariance toward a
      structured target, reducing the impact of estimation noise on the
      eigenvectors.
    - The optimizer can take any estimator of (mu, covariance); bring your own.
    - `james_stein_mean` shrinks noisy sample means toward the min-variance
      target; `mean_estimator="james_stein"` switches it on.
    - `resampled_frontier` (Michaud) averages frontier weights over Monte-Carlo
      resamples to damp estimation-error sensitivity.
    - `PortfolioOptimizer.from_moments(mu, cov)` optimizes on externally-supplied
      moments — e.g. a Black-Litterman posterior (see `core.black_litterman`).

- **Solver: cvxpy.** Every method below is a convex problem (or has a convex
  reformulation), so cvxpy + ECOS/SCS gives globally optimal solutions without
  any "did the gradient descent converge" anxiety. The price is a heavier
  dependency, which we already accept for Phase 2.

- **Constraints are first-class.** Long-only vs long-short, per-name weight
  bounds, max gross leverage (margin support), and turnover penalty against a
  previous portfolio are all options on every method.

Typical flow:

    >>> returns = get_returns(['AAPL', 'MSFT', 'SPY'], start='2024-01-01')
    >>> opt = PortfolioOptimizer(returns, cov_estimator='ledoit_wolf')
    >>> w_minvar  = opt.min_variance()
    >>> w_sharpe  = opt.max_sharpe(rf=0.045)
    >>> frontier  = opt.efficient_frontier(n_points=30)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

CovEstimator = Literal["sample", "ledoit_wolf"]
MeanEstimator = Literal["sample", "zero", "james_stein"]


# ---------------------------------------------------------------------- #
# Estimators
# ---------------------------------------------------------------------- #


def sample_mean(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.Series:
    """Annualized sample mean. Noisy on its own; consider `james_stein_mean`."""
    return returns.mean() * periods_per_year


def james_stein_mean(
    returns: pd.DataFrame,
    cov: pd.DataFrame,
    periods_per_year: int = 252,
) -> pd.Series:
    """Jorion (1986) Bayes-Stein shrinkage of the sample mean.

    Sample means are the weakest link in Markowitz: their estimation error
    dwarfs that of the covariance, and the optimizer amplifies it. James-Stein
    shrinks each asset's sample mean toward a common target — here the return of
    the global minimum-variance portfolio, μ₀ = (1ᵀΣ⁻¹μ̂)/(1ᵀΣ⁻¹1) — by a data-
    driven intensity:

        φ = (N + 2) / ((N + 2) + T · (μ̂ − μ₀1)ᵀ Σ⁻¹ (μ̂ − μ₀1))
        μ_BS = (1 − φ) μ̂ + φ μ₀ 1

    φ → 1 (shrink hard) when the cross-sectional spread of means is small
    relative to estimation noise; φ → 0 when the means are well-separated. The
    estimator is admissible-dominant over the raw sample mean for N ≥ 3.

    `cov` must be the *annualized* covariance (as produced by the estimators in
    this module); it's converted to per-period internally to keep T-scaling
    correct.
    """
    tickers = list(returns.columns)
    n_obs = len(returns)
    n_assets = len(tickers)
    mu_pp = returns.mean().to_numpy(dtype=float)
    cov_pp = (cov.to_numpy(dtype=float)) / periods_per_year
    precision = np.linalg.pinv(cov_pp)
    ones = np.ones(n_assets)

    denom = float(ones @ precision @ ones)
    mu0 = float(ones @ precision @ mu_pp) / denom if denom != 0 else float(mu_pp.mean())
    diff = mu_pp - mu0
    quad = float(diff @ precision @ diff)
    phi = (n_assets + 2) / ((n_assets + 2) + n_obs * quad) if quad > 0 else 1.0
    phi = min(max(phi, 0.0), 1.0)

    mu_bs_pp = (1.0 - phi) * mu_pp + phi * mu0
    return pd.Series(mu_bs_pp * periods_per_year, index=tickers, name="mu")


def sample_covariance(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Annualized sample covariance. Singular if n < p (fewer obs than assets)."""
    return returns.cov() * periods_per_year


def ledoit_wolf_covariance(
    returns: pd.DataFrame, periods_per_year: int = 252
) -> tuple[pd.DataFrame, float]:
    """Ledoit-Wolf shrunk covariance.

    Shrinks the sample covariance toward a structured target. The shrinkage
    intensity is chosen optimally to minimize the Frobenius distance to the true
    covariance under their model.

    A shrinkage value near 0 means "sample covariance was already fine"; near 1 means
    "estimation was so noisy that the prior won". Most equity panels land in
    the 0.1-0.5 range.
    """
    lw = LedoitWolf().fit(returns.values)
    cov = pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)
    return cov * periods_per_year, float(lw.shrinkage_)


# ---------------------------------------------------------------------- #
# Constraint container
# ---------------------------------------------------------------------- #


@dataclass
class Constraints:
    """Knobs the optimizer respects across every method.

    long_only:
        If True, weights >= 0 (no shorts). Default True.

    weight_bounds:
        Per-name (min, max). If a single tuple is given, applies to all assets.
        Default (-inf, +inf) but bounded by `long_only` if set.

    max_gross_leverage:
        Upper bound on sum(abs(w_i)). 1.0 = no leverage. 1.20 = up to 20% margin.
        None = unconstrained (still bounded by sum-to-one or weight bounds).

    sum_to:
        Constraint on sum(w_i). Usually 1.0 (fully invested). Set to <1 to leave
        cash, or to None to let the optimizer choose (long-short with
        leverage budget).

    previous_weights:
        If set, the optimizer adds a turnover penalty `turnover_penalty * sum(abs(w - w_prev))`
        to the objective. Use for rebalancing where trading costs matter.

    turnover_penalty:
        Coefficient on Σ|w - w_prev|. Same units as the objective. For a
        max-Sharpe objective (in annual return units), turnover_penalty = 0.001
        means "willing to give up 10bps of annual return per 1.0 unit of
        turnover" (very mild).
    """

    long_only: bool = True
    weight_bounds: tuple[float, float] | None = None
    max_gross_leverage: float | None = None
    sum_to: float | None = 1.0
    previous_weights: pd.Series | None = None
    turnover_penalty: float = 0.0

    def cvxpy_constraints(self, w: cp.Variable, tickers: list[str]) -> list:
        cons: list = []
        if self.sum_to is not None:
            cons.append(cp.sum(w) == self.sum_to)
        if self.long_only:
            cons.append(w >= 0)
        if self.weight_bounds is not None:
            lo, hi = self.weight_bounds
            if np.isfinite(lo):
                cons.append(w >= lo)
            if np.isfinite(hi):
                cons.append(w <= hi)
        if self.max_gross_leverage is not None:
            cons.append(cp.norm1(w) <= self.max_gross_leverage)
        return cons

    def turnover_term(self, w: cp.Variable, tickers: list[str]) -> cp.Expression | float:
        if self.previous_weights is None or self.turnover_penalty == 0:
            return 0.0
        prev = np.array([float(self.previous_weights.get(t, 0.0)) for t in tickers])
        return self.turnover_penalty * cp.norm1(w - prev)


# ---------------------------------------------------------------------- #
# Optimizer
# ---------------------------------------------------------------------- #


@dataclass
class PortfolioOptimizer:
    """Mean-variance optimizer over a fixed asset universe.

    Build once per (returns, estimator choice); call methods many times with
    different constraints / risk targets / etc.
    """

    returns: pd.DataFrame
    cov_estimator: CovEstimator = "ledoit_wolf"
    mean_estimator: MeanEstimator = "sample"
    periods_per_year: int = 252

    # Computed after __post_init__:
    mu: pd.Series = field(init=False)
    cov: pd.DataFrame = field(init=False)
    shrinkage: float | None = field(init=False, default=None)
    tickers: list[str] = field(init=False)

    def __post_init__(self) -> None:
        if self.returns.isna().any().any():
            raise ValueError(
                "returns has NaNs. Drop or fill them before constructing the optimizer "
                "— silent imputation here would be a footgun."
            )
        self.tickers = list(self.returns.columns)

        # Covariance first — the James-Stein mean needs it.
        if self.cov_estimator == "sample":
            self.cov = sample_covariance(self.returns, self.periods_per_year)
        elif self.cov_estimator == "ledoit_wolf":
            self.cov, self.shrinkage = ledoit_wolf_covariance(self.returns, self.periods_per_year)
        else:
            raise ValueError(f"unknown cov_estimator: {self.cov_estimator}")

        if self.mean_estimator == "sample":
            self.mu = sample_mean(self.returns, self.periods_per_year)
        elif self.mean_estimator == "zero":
            self.mu = pd.Series(0.0, index=self.tickers)
        elif self.mean_estimator == "james_stein":
            self.mu = james_stein_mean(self.returns, self.cov, self.periods_per_year)
        else:
            raise ValueError(f"unknown mean_estimator: {self.mean_estimator}")

    @classmethod
    def from_moments(
        cls,
        mu: pd.Series,
        cov: pd.DataFrame,
        periods_per_year: int = 252,
    ) -> PortfolioOptimizer:
        """Build an optimizer directly from a mean vector and covariance matrix.

        Bypasses estimation from a returns panel — use this to optimize on
        Black-Litterman posteriors or any externally-supplied moments. `mu` and
        `cov` must share the same ticker index/columns.
        """
        if list(mu.index) != list(cov.index) or list(cov.index) != list(cov.columns):
            raise ValueError("mu.index, cov.index and cov.columns must match")
        obj = cls.__new__(cls)
        obj.returns = pd.DataFrame(columns=list(mu.index))
        obj.cov_estimator = "sample"
        obj.mean_estimator = "sample"
        obj.periods_per_year = periods_per_year
        obj.mu = mu.astype(float).copy()
        obj.cov = cov.astype(float).copy()
        obj.shrinkage = None
        obj.tickers = list(mu.index)
        return obj

    # ---- Core problems ---------------------------------------------- #

    def min_variance(self, constraints: Constraints | None = None) -> pd.Series:
        """Minimum variance portfolio. Risk-averse extreme of the frontier."""
        c = constraints or Constraints()
        w = cp.Variable(len(self.tickers))
        objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(self.cov.values))
                                + c.turnover_term(w, self.tickers))
        prob = cp.Problem(objective, c.cvxpy_constraints(w, self.tickers))
        prob.solve()
        self._check_status(prob, "min_variance")
        return pd.Series(np.asarray(w.value).ravel(), index=self.tickers, name="weight")

    def target_return(
        self, target: float, constraints: Constraints | None = None
    ) -> pd.Series:
        """Minimum variance subject to portfolio return ≥ target (annualized)."""
        c = constraints or Constraints()
        w = cp.Variable(len(self.tickers))
        ret = self.mu.values @ w
        objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(self.cov.values))
                                + c.turnover_term(w, self.tickers))
        cons = [*c.cvxpy_constraints(w, self.tickers), ret >= target]
        prob = cp.Problem(objective, cons)
        prob.solve()
        self._check_status(prob, f"target_return({target})")
        return pd.Series(np.asarray(w.value).ravel(), index=self.tickers, name="weight")

    def target_volatility(
        self, target: float, constraints: Constraints | None = None
    ) -> pd.Series:
        """Maximize expected return subject to annualized vol ≤ target.

        Useful when you have a vol budget (e.g. "I want at most 12% annualized
        portfolio vol") and want the highest-return portfolio under that cap.
        """
        c = constraints or Constraints()
        w = cp.Variable(len(self.tickers))
        objective = cp.Maximize(self.mu.values @ w - c.turnover_term(w, self.tickers))
        cons = [
            *c.cvxpy_constraints(w, self.tickers),
            cp.quad_form(w, cp.psd_wrap(self.cov.values)) <= target**2
        ]
        prob = cp.Problem(objective, cons)
        prob.solve()
        self._check_status(prob, f"target_volatility({target})")
        return pd.Series(np.asarray(w.value).ravel(), index=self.tickers, name="weight")

    def max_sharpe(
        self,
        rf: float = 0.0,
        constraints: Constraints | None = None,
    ) -> pd.Series:
        """Tangency portfolio (max Sharpe ratio).

        Implemented via a convex reformulation. For fully invested portfolios,
        maximizing (mu - rf)' w / sqrt(w' Sigma w) is equivalent to

            minimize   y' Sigma y
            subject to (mu - rf)' y = 1
                       sum(y) = k
                       weight constraints expressed as bounds on y / k
                       y >= 0 if long-only

        Then w = y / k. This requires that some asset has mu > rf
        (otherwise the constraint is infeasible — no positive-Sharpe portfolio
        exists in the universe).

        Turnover penalties are rejected instead of silently ignored; they do
        not transform cleanly under this scale-free objective. If turnover is
        part of the objective, use `target_volatility` or `target_return`.
        """
        c = constraints or Constraints()
        if c.previous_weights is not None and c.turnover_penalty != 0:
            raise ValueError("max_sharpe does not support turnover penalties")
        if c.sum_to is not None and not np.isclose(c.sum_to, 1.0):
            raise ValueError("max_sharpe requires sum_to=1.0 or None")

        excess = self.mu.values - rf
        if (excess <= 0).all():
            raise ValueError(
                f"max_sharpe infeasible: no asset has mu > rf={rf:.4f}. "
                f"max(mu) = {self.mu.max():.4f}"
            )
        y = cp.Variable(len(self.tickers))
        scale = cp.Variable(nonneg=True)
        objective = cp.Minimize(cp.quad_form(y, cp.psd_wrap(self.cov.values)))
        cons = [excess @ y == 1, cp.sum(y) == scale, scale >= 1e-12]
        if c.long_only:
            cons.append(y >= 0)
        if c.weight_bounds is not None:
            lo, hi = c.weight_bounds
            if np.isfinite(lo):
                cons.append(y >= lo * scale)
            if np.isfinite(hi):
                cons.append(y <= hi * scale)
        if c.max_gross_leverage is not None:
            cons.append(cp.norm1(y) <= c.max_gross_leverage * scale)
        prob = cp.Problem(objective, cons)
        prob.solve()
        self._check_status(prob, "max_sharpe")
        y_val = np.asarray(y.value).ravel()
        scale_val = float(scale.value)
        if scale_val <= 0:
            raise RuntimeError("cvxpy solve failed for max_sharpe: non-positive scale")
        w_val = y_val / scale_val
        return pd.Series(w_val, index=self.tickers, name="weight")

    # ---- Frontier --------------------------------------------------- #

    def efficient_frontier(
        self,
        n_points: int = 50,
        constraints: Constraints | None = None,
        dense_at_min: bool = False,
    ) -> pd.DataFrame:
        """Trace the efficient frontier.

        Returns a DataFrame with columns:
            target_return  - the return constraint level
            achieved_return
            achieved_vol
            sharpe         - achieved_return / achieved_vol, rf=0
            <ticker_1>, <ticker_2>, ... - the weights at this point

        Endpoints of the frontier are the min-variance portfolio and the
        max-return portfolio (the highest-mu asset, or 100% in the highest-mu
        feasible combination).

        Target returns are evenly spaced, or with `dense_at_min` packed toward the
        min-variance end (quadratically), where the curve bends the most.
        """
        c = constraints or Constraints()
        # Lower end: minimum-variance portfolio
        w_minvar = self.min_variance(constraints=c)
        r_min = float(self.mu @ w_minvar)
        # Upper end: maximize mu' w under constraints (linear program)
        w = cp.Variable(len(self.tickers))
        prob = cp.Problem(cp.Maximize(self.mu.values @ w), c.cvxpy_constraints(w, self.tickers))
        prob.solve()
        self._check_status(prob, "efficient_frontier upper bound")
        w_maxret = pd.Series(np.asarray(w.value).ravel(), index=self.tickers, name="weight")
        r_max = float(self.mu.values @ w_maxret.values)

        rows = []
        steps = np.linspace(0.0, 1.0, n_points)
        targets = r_min + (r_max - r_min) * (steps**2 if dense_at_min else steps)
        for i, target in enumerate(targets):
            is_top_corner = i == len(targets) - 1
            if is_top_corner:
                # At the very top, `ret >= r_max` can read as infeasible by
                # solver tolerance. The max-return corner is exactly the LP
                # solution computed above, so fall back to it there — but ONLY
                # there. Interior solver failures still propagate.
                try:
                    w_t = self.target_return(target=target, constraints=c)
                except RuntimeError:
                    w_t = w_maxret
            else:
                w_t = self.target_return(target=target, constraints=c)
            achieved_r = float(self.mu @ w_t)
            achieved_v = float(np.sqrt(w_t.values @ self.cov.values @ w_t.values))
            row = {
                "target_return": target,
                "achieved_return": achieved_r,
                "achieved_vol": achieved_v,
                "sharpe": achieved_r / achieved_v if achieved_v > 0 else np.nan,
            }
            row.update(w_t.to_dict())
            rows.append(row)
        return pd.DataFrame(rows)

    # ---- Internals -------------------------------------------------- #

    def _check_status(self, prob: cp.Problem, label: str) -> None:
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(
                f"cvxpy solve failed for {label}: status={prob.status}. "
                f"This usually means infeasible constraints — check long_only, "
                f"sum_to, and weight_bounds."
            )


# ---------------------------------------------------------------------- #
# Resampled efficient frontier (Michaud)
# ---------------------------------------------------------------------- #


def resampled_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_obs: int,
    n_points: int = 20,
    n_resamples: int = 100,
    constraints: Constraints | None = None,
    periods_per_year: int = 252,
    seed: int = 0,
) -> pd.DataFrame:
    """Michaud-style resampled efficient frontier.

    The classical frontier treats (mu, cov) as if they were known exactly, so
    its weights swing wildly under small input changes. Resampling acknowledges
    the estimation error: it repeatedly (1) simulates `n_obs` returns from the
    estimated moments, (2) re-estimates moments and solves the frontier, then
    (3) **averages the weights at each frontier rank** across all resamples.
    The averaging damps the corner solutions, yielding more diversified and
    far more stable allocations.

    Parameters
    ----------
    mu, cov : the *base* estimated moments (annualized), shared ticker index.
    n_obs : sample size to draw per resample (use the real lookback length).
        Must exceed the number of assets for a non-singular sample covariance.
    n_points : frontier points (ranks) to average over.
    n_resamples : number of Monte-Carlo resamples.
    constraints : applied inside every resample's frontier solve.

    Returns a DataFrame with columns: frontier_rank, achieved_return,
    achieved_vol, sharpe (all computed on the *original* moments), plus the
    averaged weight per ticker.
    """
    tickers = list(mu.index)
    n_assets = len(tickers)
    if n_obs <= n_assets:
        raise ValueError(f"n_obs ({n_obs}) must exceed n_assets ({n_assets})")

    rng = np.random.default_rng(seed)
    mu_pp = mu.to_numpy(dtype=float) / periods_per_year
    cov_pp = cov.to_numpy(dtype=float) / periods_per_year

    accum = np.zeros((n_points, n_assets))
    n_ok = 0
    for _ in range(n_resamples):
        sample = rng.multivariate_normal(mu_pp, cov_pp, size=n_obs)
        sdf = pd.DataFrame(sample, columns=tickers)
        opt = PortfolioOptimizer(
            sdf, cov_estimator="sample", mean_estimator="sample",
            periods_per_year=periods_per_year,
        )
        try:
            fr = opt.efficient_frontier(n_points=n_points, constraints=constraints)
        except RuntimeError:
            continue  # a degenerate resample; skip it
        accum += fr[tickers].to_numpy()
        n_ok += 1

    if n_ok == 0:
        raise RuntimeError("all resamples failed to solve — check constraints / n_obs")
    avg = accum / n_ok
    # Renormalize each averaged frontier point to the budget.
    sum_to = 1.0 if (constraints is None or constraints.sum_to is None) else constraints.sum_to
    row_sums = avg.sum(axis=1, keepdims=True)
    avg = np.where(row_sums != 0, avg / row_sums * sum_to, avg)

    mu_v, cov_v = mu.to_numpy(dtype=float), cov.to_numpy(dtype=float)
    rows = []
    for i in range(n_points):
        w = avg[i]
        r = float(mu_v @ w)
        v = float(np.sqrt(w @ cov_v @ w))
        row = {
            "frontier_rank": i,
            "achieved_return": r,
            "achieved_vol": v,
            "sharpe": r / v if v > 0 else np.nan,
        }
        row.update(dict(zip(tickers, w, strict=True)))
        rows.append(row)
    return pd.DataFrame(rows)
