"""Online portfolio selection.

The bandits/online-learning view of portfolio choice. Where Markowitz estimates
(μ, Σ) and solves a one-shot optimization, these algorithms make a *sequence* of
allocation decisions and come with worst-case regret guarantees against the best
constant-rebalanced portfolio (BCRP) chosen in hindsight — no distributional
assumptions required.

Setup and notation
-------------------
At each period t we hold a weight vector b_t on the simplex (b_t ≥ 0, Σb_t = 1),
chosen *before* observing the period's price relatives

    x_t = (p_t / p_{t-1})    (elementwise; x_{t,i} = 1 + r_{t,i})

The wealth multiple over the period is the dot product b_t · x_t, and terminal
wealth is the product

    W_T = ∏_{t=1}^T  b_t · x_t.

No look-ahead is structural: every algorithm here picks b_t using only
x_1, …, x_{t-1}.

Algorithms
----------
- **CRP** (constant rebalanced portfolio): fixed b every period.
- **uniform CRP**: b = (1/n, …, 1/n). The "1/n" benchmark, which is famously
  hard to beat out of sample (DeMiguel-Garlappi-Uppal 2009).
- **BCRP** (best CRP in hindsight): the b maximizing Σ log(b·x_t). A *cheating*
  benchmark — it sees all data — used to measure regret, not to trade.
- **EG** (exponentiated gradient; Helmbold-Schapire-Singer-Warmuth 1998):
  multiplicative-weights update. Regret O(√(T log n)).
- **Universal Portfolio** (Cover 1991): wealth-weighted average over all CRPs.
  Regret O((n-1)/2 · log T) — logarithmic in T, the strongest guarantee here.
  Computed by Monte Carlo over Dirichlet samples from the simplex.

References
----------
- T. Cover, "Universal Portfolios", Math. Finance 1991.
- Helmbold, Schapire, Singer, Warmuth, "On-line Portfolio Selection Using
  Multiplicative Updates", Math. Finance 1998.
- Hazan, "Introduction to Online Convex Optimization", ch. on portfolio selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------- #
# Result container
# ---------------------------------------------------------------------- #


@dataclass
class OnlineResult:
    """Output of an online portfolio algorithm.

    weights:
        T × n DataFrame. Row t is the weight vector *used* during period t
        (i.e. decided before x_t was revealed). Indexed by the returns index.
    wealth:
        Length-T Series of cumulative wealth, starting from the first period's
        b_1 · x_1 and compounding. wealth.iloc[-1] is terminal wealth W_T.
    name:
        Human-readable algorithm label, for plotting / comparison tables.
    """

    weights: pd.DataFrame
    wealth: pd.Series
    name: str

    @property
    def terminal_wealth(self) -> float:
        return float(self.wealth.iloc[-1])

    @property
    def log_growth_rate(self) -> float:
        """Average per-period log growth = (1/T) log W_T. The quantity all these
        algorithms are implicitly maximizing."""
        return float(np.log(self.terminal_wealth) / len(self.wealth))


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #


def price_relatives(returns: pd.DataFrame) -> pd.DataFrame:
    """Convert arithmetic returns to price relatives x_t = 1 + r_t."""
    return 1.0 + returns


def _wealth_from_weights(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative wealth given a weight schedule and price relatives.

    weights[t] is used during period t. Returns the length-T cumulative wealth.
    """
    period_mult = np.einsum("ti,ti->t", weights, x)  # b_t · x_t for each t
    return np.cumprod(period_mult)


# ---------------------------------------------------------------------- #
# Constant rebalanced portfolios
# ---------------------------------------------------------------------- #


def run_crp(returns: pd.DataFrame, weights: pd.Series | np.ndarray, name: str = "CRP") -> OnlineResult:
    """Constant rebalanced portfolio: hold fixed `weights`, rebalanced each period."""
    x = price_relatives(returns).values
    b = np.asarray(weights, dtype=float)
    if not np.isclose(b.sum(), 1.0):
        raise ValueError(f"CRP weights must sum to 1, got {b.sum():.6f}")
    w_sched = np.tile(b, (len(x), 1))
    wealth = _wealth_from_weights(w_sched, x)
    return OnlineResult(
        weights=pd.DataFrame(w_sched, index=returns.index, columns=returns.columns),
        wealth=pd.Series(wealth, index=returns.index, name=name),
        name=name,
    )


def run_uniform_crp(returns: pd.DataFrame) -> OnlineResult:
    """The 1/n portfolio. Deceptively strong out-of-sample benchmark."""
    n = returns.shape[1]
    return run_crp(returns, np.full(n, 1.0 / n), name="Uniform CRP (1/n)")


def best_crp_weights(returns: pd.DataFrame) -> pd.Series:
    """The best constant rebalanced portfolio *in hindsight*.

    Solves   max_b  Σ_t log(b · x_t)   s.t.  b ≥ 0, Σb = 1.
    Concave program (log of a linear function), solved with cvxpy. This uses the
    entire return history, so it is a hindsight benchmark only — never tradeable.
    """
    x = price_relatives(returns).values
    n = returns.shape[1]
    b = cp.Variable(n, nonneg=True)
    objective = cp.Maximize(cp.sum(cp.log(x @ b)))
    prob = cp.Problem(objective, [cp.sum(b) == 1])
    prob.solve()
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"BCRP solve failed: status={prob.status}")
    return pd.Series(np.asarray(b.value).ravel(), index=returns.columns, name="BCRP")


def run_best_crp(returns: pd.DataFrame) -> OnlineResult:
    """Wealth of the hindsight-optimal CRP. The regret yardstick."""
    b = best_crp_weights(returns)
    return run_crp(returns, b, name="Best CRP (hindsight)")


# ---------------------------------------------------------------------- #
# Exponentiated gradient (Helmbold-Schapire-Singer-Warmuth)
# ---------------------------------------------------------------------- #


def run_eg(returns: pd.DataFrame, eta: float = 0.05) -> OnlineResult:
    """Exponentiated gradient online portfolio.

    Update after observing x_t:

        b_{t+1,i}  ∝  b_{t,i} · exp( η · x_{t,i} / (b_t · x_t) )

    renormalized to the simplex. Intuition: assets whose realized relative
    exceeded the portfolio's exceed-weighted average get their weight bumped
    multiplicatively. η trades off responsiveness vs. stability; ~0.05 is a
    common default. b_1 is uniform.
    """
    x = price_relatives(returns).values
    T, n = x.shape
    b = np.full(n, 1.0 / n)
    w_sched = np.empty((T, n))
    for t in range(T):
        w_sched[t] = b  # decided before seeing x[t]
        port = b @ x[t]
        # multiplicative update using this period's observation
        b = b * np.exp(eta * x[t] / port)
        b = b / b.sum()
    wealth = _wealth_from_weights(w_sched, x)
    return OnlineResult(
        weights=pd.DataFrame(w_sched, index=returns.index, columns=returns.columns),
        wealth=pd.Series(wealth, index=returns.index, name=f"EG (η={eta})"),
        name=f"EG (η={eta})",
    )


# ---------------------------------------------------------------------- #
# Cover's Universal Portfolio (Monte Carlo)
# ---------------------------------------------------------------------- #


def run_universal(
    returns: pd.DataFrame,
    n_samples: int = 2000,
    alpha: float = 1.0,
    seed: int | None = 0,
) -> OnlineResult:
    """Cover's Universal Portfolio, approximated by Monte Carlo.

    The exact universal portfolio is the wealth-weighted average of *all* CRPs:

        b_{t+1} = ∫ b · S_t(b) db / ∫ S_t(b) db ,   S_t(b) = ∏_{s≤t} b · x_s

    where the integral is over the simplex. We approximate it by drawing
    `n_samples` fixed CRPs b^(j) ~ Dirichlet(alpha) and reweighting them by their
    realized wealth up to t-1:

        b_t ≈ Σ_j b^(j) S_{t-1}(b^(j)) / Σ_j S_{t-1}(b^(j))

    Wealth tracking is done in log space (log-sum-exp) to avoid overflow, since
    S_t grows/decays exponentially. alpha=1 gives the uniform (Dirichlet) prior
    Cover used; alpha<1 concentrates samples toward the simplex corners
    (more single-asset-like CRPs), alpha>1 toward the center.

    With enough samples this converges to the exact universal portfolio, whose
    regret vs. BCRP is O((n-1)/2 · log T) — logarithmic in horizon.
    """
    x = price_relatives(returns).values
    T, n = x.shape
    rng = np.random.default_rng(seed)
    # Fixed bank of CRPs sampled once from the simplex
    B = rng.dirichlet(np.full(n, alpha), size=n_samples)  # (M, n)

    w_sched = np.empty((T, n))
    log_S = np.zeros(n_samples)  # log wealth of each sampled CRP, up to t-1
    for t in range(T):
        # Weight CRPs by their wealth so far (log-sum-exp for stability)
        m = log_S.max()
        wts = np.exp(log_S - m)
        wts_sum = wts.sum()
        b_t = (B * wts[:, None]).sum(axis=0) / wts_sum  # wealth-weighted average CRP
        w_sched[t] = b_t
        # Now observe x[t]: update each sampled CRP's cumulative log wealth
        log_S += np.log(B @ x[t])
    wealth = _wealth_from_weights(w_sched, x)
    return OnlineResult(
        weights=pd.DataFrame(w_sched, index=returns.index, columns=returns.columns),
        wealth=pd.Series(wealth, index=returns.index, name="Universal Portfolio"),
        name="Universal Portfolio",
    )
