"""Black-Litterman: blend market equilibrium with subjective views.

The plain-Markowitz failure mode is that sample expected returns are noisy, and
the optimizer responds by making huge, unstable bets. Black-Litterman fixes the
*inputs*: it starts from the returns the market is already implying (reverse-
optimized from market-cap weights), and nudges them toward your views only as
far as your stated confidence justifies. The output is a posterior mean (and
covariance) that you feed into the ordinary mean-variance optimizer — typically
producing far more diversified, stable allocations.

Pipeline:

    Π   = δ Σ w_mkt                              (implied equilibrium excess returns)
    μ_BL = Π + τΣ Pᵀ (P τΣ Pᵀ + Ω)⁻¹ (Q − P Π)   (posterior mean)
    M    = τΣ − τΣ Pᵀ (P τΣ Pᵀ + Ω)⁻¹ P τΣ       (posterior parameter covariance)
    Σ_BL = Σ + M                                  (covariance for optimization)

where δ is risk aversion, τ scales the prior uncertainty, P/Q encode the views,
and Ω is the view-uncertainty matrix. With no views, μ_BL = Π and Σ_BL = Σ.

This is the bridge from the research agent's qualitative calls ("I think NVDA
outperforms AMD by 5%") to quantitative optimizer tilts: each view becomes a row
of (P, Q), and the agent's stated confidence sets Ω.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class View:
    """One investor view on (a combination of) assets.

    Absolute view ("NVDA will return 20%"):
        View(assets=("NVDA",), weights=(1.0,), view_return=0.20)

    Relative view ("NVDA outperforms AMD by 5%"):
        View(assets=("NVDA", "AMD"), weights=(1.0, -1.0), view_return=0.05)

    `confidence` is optional in (0, 1]; 1.0 = certain (Ω→0), small = vague
    (Ω large). If None, the view's uncertainty defaults to its prior variance
    pᵀτΣp (He-Litterman convention).
    """

    assets: tuple[str, ...]
    weights: tuple[float, ...]
    view_return: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        if len(self.assets) != len(self.weights):
            raise ValueError("View.assets and View.weights must be the same length")
        if self.confidence is not None and not (0.0 < self.confidence <= 1.0):
            raise ValueError("View.confidence must be in (0, 1]")


@dataclass
class BlackLittermanResult:
    posterior_mean: pd.Series      # μ_BL, annualized (excess + rf)
    posterior_cov: pd.DataFrame    # Σ_BL = Σ + M
    pi: pd.Series                  # equilibrium implied returns (excess + rf)
    P: pd.DataFrame = field(repr=False)  # k × n pick matrix
    Q: pd.Series = field(repr=False)     # k view returns
    omega: pd.DataFrame = field(repr=False)  # k × k view-uncertainty matrix


def implied_equilibrium_returns(
    cov: pd.DataFrame,
    market_weights: pd.Series,
    risk_aversion: float = 2.5,
) -> pd.Series:
    """Reverse-optimized equilibrium excess returns Π = δ Σ w_mkt.

    These are the returns that make the (cap-weighted) market portfolio
    mean-variance optimal — the CAPM prior we tilt away from.
    """
    tickers = list(cov.index)
    w = market_weights.reindex(tickers).fillna(0.0).to_numpy(dtype=float)
    pi = risk_aversion * cov.to_numpy(dtype=float) @ w
    return pd.Series(pi, index=tickers, name="pi")


def implied_risk_aversion(
    market_excess_return: float, market_variance: float
) -> float:
    """δ = E[r_mkt − r_f] / σ²_mkt — recover risk aversion from the market."""
    if market_variance <= 0:
        raise ValueError("market_variance must be positive")
    return market_excess_return / market_variance


def build_pq(views: list[View], tickers: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Assemble the (P, Q) pick matrix and view-return vector from views."""
    index = {t: i for i, t in enumerate(tickers)}
    P = np.zeros((len(views), len(tickers)))
    Q = np.zeros(len(views))
    for k, v in enumerate(views):
        for asset, weight in zip(v.assets, v.weights, strict=True):
            if asset not in index:
                raise ValueError(f"view references {asset!r} not in universe {tickers}")
            P[k, index[asset]] = weight
        Q[k] = v.view_return
    view_labels = [f"view_{k}" for k in range(len(views))]
    return (
        pd.DataFrame(P, index=view_labels, columns=tickers),
        pd.Series(Q, index=view_labels, name="Q"),
    )


def _build_omega(
    views: list[View], P: np.ndarray, tau_sigma: np.ndarray
) -> np.ndarray:
    """View-uncertainty matrix Ω (diagonal).

    Base uncertainty for view k is its prior variance pₖ τΣ pₖᵀ. With a stated
    confidence c, we scale it by (1−c)/c (Idzorek-style): c→1 gives Ω→0 (the
    view dominates), c→0 gives Ω→∞ (the view is ignored).
    """
    diag = np.zeros(len(views))
    for k, v in enumerate(views):
        base = float(P[k] @ tau_sigma @ P[k].T)
        base = max(base, 1e-12)
        if v.confidence is None:
            diag[k] = base
        else:
            c = min(max(v.confidence, 1e-6), 1.0 - 1e-9)
            diag[k] = base * (1.0 - c) / c
    return np.diag(diag)


def black_litterman(
    cov: pd.DataFrame,
    market_weights: pd.Series,
    views: list[View] | None = None,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    rf: float = 0.0,
    omega: pd.DataFrame | None = None,
) -> BlackLittermanResult:
    """Black-Litterman posterior mean and covariance.

    Parameters
    ----------
    cov : annualized covariance (n × n), index/columns = tickers.
    market_weights : prior (e.g. cap-weighted) portfolio weights.
    views : list of `View`; None or [] returns the pure equilibrium.
    risk_aversion : δ in Π = δ Σ w_mkt.
    tau : scales prior uncertainty on the mean (0.01-0.05 typical).
    rf : risk-free rate added back so the posterior is a *total* return.
    omega : override the view-uncertainty matrix; default derived from views.

    Returns
    -------
    BlackLittermanResult with `posterior_mean` and `posterior_cov` ready to feed
    `PortfolioOptimizer.from_moments`.
    """
    tickers = list(cov.index)
    Sigma = cov.to_numpy(dtype=float)
    pi = implied_equilibrium_returns(cov, market_weights, risk_aversion).to_numpy()

    if not views:
        pi_total = pd.Series(pi + rf, index=tickers, name="pi")
        empty_p = pd.DataFrame(np.zeros((0, len(tickers))), columns=tickers)
        return BlackLittermanResult(
            posterior_mean=pd.Series(pi + rf, index=tickers, name="mu_bl"),
            posterior_cov=cov.copy(),
            pi=pi_total,
            P=empty_p,
            Q=pd.Series(dtype=float, name="Q"),
            omega=pd.DataFrame(np.zeros((0, 0))),
        )

    P_df, Q_ser = build_pq(views, tickers)
    P, Q = P_df.to_numpy(), Q_ser.to_numpy()
    tau_sigma = tau * Sigma
    Omega = omega.to_numpy(dtype=float) if omega is not None else _build_omega(views, P, tau_sigma)

    # A = P τΣ Pᵀ + Ω  (k × k, solved rather than inverted for stability)
    A = P @ tau_sigma @ P.T + Omega
    mid = np.linalg.solve(A, (Q - P @ pi))
    posterior_mean = pi + tau_sigma @ P.T @ mid

    M = tau_sigma - tau_sigma @ P.T @ np.linalg.solve(A, P @ tau_sigma)
    posterior_cov = Sigma + M

    return BlackLittermanResult(
        posterior_mean=pd.Series(posterior_mean + rf, index=tickers, name="mu_bl"),
        posterior_cov=pd.DataFrame(posterior_cov, index=tickers, columns=tickers),
        pi=pd.Series(pi + rf, index=tickers, name="pi"),
        P=P_df,
        Q=Q_ser,
        omega=pd.DataFrame(Omega, index=Q_ser.index, columns=Q_ser.index),
    )
