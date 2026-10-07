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

from collections.abc import Callable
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


def run_crp(
    returns: pd.DataFrame, weights: pd.Series | np.ndarray, name: str = "CRP"
) -> OnlineResult:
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
    # average log growth (same argmax as the sum): keeps the objective O(1), which the
    # interior-point solver needs to reach full accuracy when the optimum is a corner
    objective = cp.Maximize(cp.sum(cp.log(x @ b)) / len(x))
    prob = cp.Problem(objective, [cp.sum(b) == 1])
    prob.solve(solver=cp.CLARABEL)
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


# ---------------------------------------------------------------------- #
# Simplex projections (shared by the second-order / mean-reversion family)
# ---------------------------------------------------------------------- #


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of `v` onto the probability simplex.

    Solves  min_w ||w - v||²  s.t.  w ≥ 0, Σw = 1  via the exact O(n log n)
    threshold algorithm of Duchi, Shalev-Shwartz, Singer & Chandra (2008).
    Used by PAMR / OLMAR / Anticor to map an unconstrained update back onto
    the long-only fully-invested simplex.
    """
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def _project_simplex_in_norm(y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Projection of `y` onto the simplex in the ‖·‖_A norm (used by ONS):

        argmin_{w ∈ Δ}  (w - y)ᵀ A (w - y).

    A is symmetric PSD. Solved as a small QP with cvxpy — n is the number of
    assets, so this is cheap. Falls back to the Euclidean projection if the
    solver hiccups on a near-degenerate matrix.
    """
    n = y.size
    A = np.asarray(A, dtype=float)
    A = 0.5 * (A + A.T)  # symmetrize for the PSD wrapper
    w = cp.Variable(n)
    obj = cp.Minimize(cp.quad_form(w - y, cp.psd_wrap(A)))
    prob = cp.Problem(obj, [cp.sum(w) == 1, w >= 0])
    try:
        prob.solve()
        if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
            return _project_simplex(np.asarray(w.value).ravel())
    except (cp.error.SolverError, ValueError):
        pass
    return _project_simplex(y)


# ---------------------------------------------------------------------- #
# Online Newton Step (Agarwal, Hazan, Kale, Schapire 2006)
# ---------------------------------------------------------------------- #


def run_ons(
    returns: pd.DataFrame,
    beta: float = 1.0,
    delta: float = 0.125,
    eta: float = 0.0,
) -> OnlineResult:
    """Online Newton Step for portfolio selection.

    A *follow-the-regularized-leader* method that, unlike EG, uses second-order
    (Newton) information about the log-wealth losses f_t(b) = -log(b · x_t).
    Exploiting that these losses are exp-concave, ONS attains O(log T) regret
    against BCRP — the same logarithmic order as Cover's Universal Portfolio,
    but with a cheap incremental update instead of an integral over the simplex.

    Incremental form (Agarwal-Hazan-Kale-Schapire / Hazan OCO ch. 4). With the
    loss gradient ∇_t = −x_t / (b_t · x_t):

        A_t  = A_{t-1} + ∇_t ∇_tᵀ                  (A_0 = δ · I_n)
        b_{t+1} = Π^{A_t}_Δ ( b_t − (1/β) A_t⁻¹ ∇_t )

    where Π^{A_t}_Δ is the projection onto the simplex in the ‖·‖_{A_t} norm.
    `beta` is the Newton step (smaller β = larger, more aggressive step); `delta`
    regularizes A_0; `eta` optionally mixes the result toward uniform (1/n) for
    stability, with eta=1 collapsing to the 1/n portfolio. b_1 is uniform.

    References: Agarwal-Hazan-Kale-Schapire, "Algorithms for Portfolio
    Management based on the Newton Method", ICML 2006; Hazan, OCO book, ch. 4.
    """
    x = price_relatives(returns).values
    T, n = x.shape
    b = np.full(n, 1.0 / n)
    A = delta * np.eye(n)
    uniform = np.full(n, 1.0 / n)

    w_sched = np.empty((T, n))
    for t in range(T):
        w_sched[t] = b  # decided before seeing x[t]
        grad = -x[t] / (b @ x[t])  # gradient of the loss -log(b·x)
        A = A + np.outer(grad, grad)
        y = b - (1.0 / beta) * np.linalg.solve(A, grad)
        proj = _project_simplex_in_norm(y, A)
        b = (1.0 - eta) * proj + eta * uniform
    wealth = _wealth_from_weights(w_sched, x)
    return OnlineResult(
        weights=pd.DataFrame(w_sched, index=returns.index, columns=returns.columns),
        wealth=pd.Series(wealth, index=returns.index, name="ONS"),
        name="ONS",
    )


# ---------------------------------------------------------------------- #
# Passive-Aggressive Mean Reversion (Li, Zhao, Hoi, Gopalkrishnan 2012)
# ---------------------------------------------------------------------- #


def run_pamr(
    returns: pd.DataFrame,
    eps: float = 0.5,
    C: float = 500.0,
    variant: int = 0,
) -> OnlineResult:
    """Passive-Aggressive Mean Reversion (PAMR).

    A *follow-the-loser* method. It bets single-period returns mean-revert: an
    asset that just outperformed the portfolio is expected to underperform next
    period, so weight is shifted away from it. After observing the realized
    relative x_t it minimally adjusts b to keep the next-period return at or
    below the reversion threshold ε, trading off against staying close to b_t.

    With portfolio return r = b_t · x_t and mean relative x̄_t = mean(x_t), the
    PAMR update is the closed-form passive-aggressive step

        b_{t+1} = Π_Δ ( b_t − τ_t (x_t − x̄_t 1) ),
        τ_t     = loss / ‖x_t − x̄_t 1‖²        (hinge loss = max(0, r − ε))

    `variant` selects the aggressiveness cap: 0 = PAMR (uncapped), 1 = PAMR-1
    (τ capped at C), 2 = PAMR-2 (soft cap via +1/(2C) in the denominator). C is
    ignored for variant 0. b_1 is uniform; Π_Δ is the Euclidean simplex
    projection, so the book stays long-only and fully invested.

    Reference: Li, Zhao, Hoi & Gopalkrishnan, "PAMR: Passive Aggressive Mean
    Reversion Strategy for Portfolio Selection", Machine Learning 2012.
    """
    x = price_relatives(returns).values
    T, n = x.shape
    b = np.full(n, 1.0 / n)

    w_sched = np.empty((T, n))
    for t in range(T):
        w_sched[t] = b
        xt = x[t]
        loss = max(0.0, b @ xt - eps)
        if loss > 0.0:
            centered = xt - xt.mean()
            denom = centered @ centered
            if denom > 1e-12:
                if variant == 2:
                    tau = loss / (denom + 1.0 / (2.0 * C))
                else:
                    tau = loss / denom
                    if variant == 1:
                        tau = min(C, tau)
                b = _project_simplex(b - tau * centered)
    wealth = _wealth_from_weights(w_sched, x)
    return OnlineResult(
        weights=pd.DataFrame(w_sched, index=returns.index, columns=returns.columns),
        wealth=pd.Series(wealth, index=returns.index, name="PAMR"),
        name="PAMR",
    )


# ---------------------------------------------------------------------- #
# On-Line Moving Average Reversion (Li, Hoi 2012)
# ---------------------------------------------------------------------- #


def run_olmar(
    returns: pd.DataFrame,
    window: int = 5,
    eps: float = 10.0,
) -> OnlineResult:
    """On-Line Moving Average Reversion (OLMAR-1, SMA predictor).

    PAMR reverts off a *single* lagged relative, which is fragile when one
    period is a noisy outlier. OLMAR instead reverts toward a `window`-day
    simple moving average of price, predicting the next price relative as

        x̃_{t+1} = MA_w(p_t) / p_t
                 = (1/w) (1 + 1/x_t + 1/(x_t x_{t-1}) + … )   (per asset),

    then takes the same passive-aggressive step as PAMR but in the direction of
    the *predicted* relative (mean-reversion toward the MA):

        b_{t+1} = Π_Δ ( b_t + λ_t (x̃_{t+1} − x̃̄_{t+1} 1) ),
        λ_t     = max(0, (ε − b_t · x̃_{t+1}) / ‖x̃_{t+1} − x̃̄_{t+1} 1‖² ).

    ε is the mean-reversion threshold (>1; default 10). Before `window`
    relatives are available the predictor uses whatever history exists, so the
    book stays uniform until there is signal. b_1 is uniform.

    Reference: Li & Hoi, "On-Line Portfolio Selection with Moving Average
    Reversion", ICML 2012.
    """
    if window < 2:
        raise ValueError(f"OLMAR window must be >= 2, got {window}")
    x = price_relatives(returns).values
    T, n = x.shape
    b = np.full(n, 1.0 / n)

    w_sched = np.empty((T, n))
    for t in range(T):
        w_sched[t] = b
        # Predict next relative from the SMA of the last `window` prices.
        # p_{t-k}/p_t = prod_{j=0}^{k-1} 1/x_{t-j}; the k=0 term is 1.
        eff = min(window, t + 1)
        ratio = np.ones(n)
        pred = np.ones(n)  # k=0 term
        for k in range(1, eff):
            ratio = ratio / x[t - k + 1]
            pred = pred + ratio
        x_pred = pred / eff
        centered = x_pred - x_pred.mean()
        denom = centered @ centered
        if denom > 1e-12:
            lam = max(0.0, (eps - b @ x_pred) / denom)
            if lam > 0.0:
                b = _project_simplex(b + lam * centered)
    wealth = _wealth_from_weights(w_sched, x)
    return OnlineResult(
        weights=pd.DataFrame(w_sched, index=returns.index, columns=returns.columns),
        wealth=pd.Series(wealth, index=returns.index, name=f"OLMAR (w={window})"),
        name=f"OLMAR (w={window})",
    )


# ---------------------------------------------------------------------- #
# Anticor (Borodin, El-Yaniv, Gogan 2004)
# ---------------------------------------------------------------------- #


def run_anticor(returns: pd.DataFrame, window: int = 30) -> OnlineResult:
    """Anticor: exploit cross-asset anti-correlation across adjacent windows.

    A statistically-motivated follow-the-loser heuristic. Over two consecutive
    `window`-length blocks of log returns it estimates the cross-correlation of
    each asset's *previous* block with every asset's *most recent* block. When
    asset i outperformed asset j last block and the two are positively
    correlated across the lag, Anticor transfers weight from i to j, betting the
    relationship reverses — additionally crediting transfers out of
    self-anti-correlated assets.

    Needs 2·`window` observations to form both blocks, so the book is held
    uniform during that warm-up. b_1 is uniform.

    Reference: Borodin, El-Yaniv & Gogan, "Can We Learn to Beat the Best Stock",
    JAIR 2004.
    """
    x = price_relatives(returns).values
    T, n = x.shape
    logx = np.log(x)
    b = np.full(n, 1.0 / n)

    w_sched = np.empty((T, n))
    for t in range(T):
        w_sched[t] = b
        # Need two full windows ending at t to update the weight for t+1.
        if t + 1 >= 2 * window:
            lx1 = logx[t + 1 - 2 * window : t + 1 - window]  # older block
            lx2 = logx[t + 1 - window : t + 1]  # recent block
            b = _anticor_update(b, lx1, lx2)
    wealth = _wealth_from_weights(w_sched, x)
    return OnlineResult(
        weights=pd.DataFrame(w_sched, index=returns.index, columns=returns.columns),
        wealth=pd.Series(wealth, index=returns.index, name=f"Anticor (w={window})"),
        name=f"Anticor (w={window})",
    )


def _anticor_update(b: np.ndarray, lx1: np.ndarray, lx2: np.ndarray) -> np.ndarray:
    """One Anticor weight transfer from two adjacent log-return blocks."""
    n = b.shape[0]
    mu1, mu2 = lx1.mean(axis=0), lx2.mean(axis=0)
    sd1, sd2 = lx1.std(axis=0, ddof=1), lx2.std(axis=0, ddof=1)
    # Cross-correlation between block-1 columns and block-2 columns.
    cov = (lx1 - mu1).T @ (lx2 - mu2) / (lx1.shape[0] - 1)
    denom = np.outer(sd1, sd2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cor = np.where(denom > 0, cov / denom, 0.0)

    claim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and mu2[j] >= mu2[i] and cor[i, j] > 0:
                claim[i, j] = cor[i, j]
                if cor[i, i] < 0:
                    claim[i, j] += -cor[i, i]
                if cor[j, j] < 0:
                    claim[i, j] += -cor[j, j]

    new_b = b.astype(float).copy()
    for i in range(n):
        total = claim[i].sum()
        if total > 0:
            for j in range(n):
                if claim[i, j] > 0:
                    transfer = b[i] * claim[i, j] / total
                    new_b[i] -= transfer
                    new_b[j] += transfer
    # Numerical hygiene: clip and renormalize back to the simplex.
    new_b = np.clip(new_b, 0.0, None)
    s = new_b.sum()
    return new_b / s if s > 0 else np.full(n, 1.0 / n)


# ---------------------------------------------------------------------- #
# Registry + comparison
# ---------------------------------------------------------------------- #

# The *tradeable* online algorithms, keyed by short name. BCRP is deliberately
# excluded — it peeks at the whole history, so it's a hindsight yardstick, not a
# strategy you can run forward. Each value runs on a returns frame with sensible
# defaults; pass your own configured callable to override a parameter.
ONLINE_STRATEGIES: dict[str, Callable[[pd.DataFrame], OnlineResult]] = {
    "uniform_crp": run_uniform_crp,
    "eg": run_eg,
    "ons": run_ons,
    "pamr": run_pamr,
    "olmar": run_olmar,
    "anticor": run_anticor,
    "universal": run_universal,
}


def run_all(
    returns: pd.DataFrame,
    strategies: dict[str, Callable[[pd.DataFrame], OnlineResult]] | None = None,
) -> dict[str, OnlineResult]:
    """Run every registered online strategy on the same returns slice.

    Returns a name → OnlineResult map. Pass a custom `strategies` dict (e.g. a
    subset, or callables with tuned hyperparameters via functools.partial) to
    override the default registry.
    """
    registry = ONLINE_STRATEGIES if strategies is None else strategies
    return {name: fn(returns) for name, fn in registry.items()}


def summarize_strategies(results: dict[str, OnlineResult]) -> pd.DataFrame:
    """A leaderboard frame: terminal wealth and per-period log growth per
    strategy, sorted by terminal wealth (descending)."""
    rows = {
        name: {
            "terminal_wealth": res.terminal_wealth,
            "log_growth_rate": res.log_growth_rate,
        }
        for name, res in results.items()
    }
    df = pd.DataFrame(rows).T
    return df.sort_values("terminal_wealth", ascending=False)
