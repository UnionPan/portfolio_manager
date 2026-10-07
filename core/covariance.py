"""Covariance estimators for daily returns (docs/covariance-options.md).

    cov = qis(returns)                 # nonlinear shrinkage (Ledoit & Wolf 2022)
    cov = ledoit_wolf(returns)         # linear shrinkage toward scaled identity
    cov = sample(returns)
    cov = sector_factor(returns, sectors)   # market + own-sector factors + specific variance
    corr = to_correlation(cov)

`returns` is a (sessions x symbols) array or DataFrame without NaN; callers
decide how to handle missing data (the engine demeans and fills with 0,
which shrinks a sparse name's correlations toward zero).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def _array(y: np.ndarray | pd.DataFrame) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        raise ValueError("returns contain NaN")
    return y


def sample(y: np.ndarray | pd.DataFrame) -> np.ndarray:
    return np.cov(_array(y), rowvar=False)


def ledoit_wolf(y: np.ndarray | pd.DataFrame) -> np.ndarray:
    return LedoitWolf().fit(_array(y)).covariance_


def qis(y: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Quadratic-inverse nonlinear shrinkage (Ledoit & Wolf 2022, Bernoulli 28(3)).

    Shrinks each sample eigenvalue toward a smoothed estimate computed from all
    of them (a kernel density and its Hilbert transform over the inverse
    eigenvalues, averaged over the sample points), then rescales to keep the
    trace. Validated on simulated data in tests/test_covariance.py.
    """
    y = _array(y)
    y = y - y.mean(0)
    n_obs, p = y.shape
    n = n_obs - 1                                   # one degree of freedom used by demeaning
    c = p / n
    s = y.T @ y / n
    s = (s + s.T) / 2
    lam, u = np.linalg.eigh(s)
    lam = np.clip(lam, 0, None)
    h = min(c ** 2, 1 / c ** 2) ** 0.35 / p ** 0.35  # smoothing bandwidth
    inv = 1 / lam[max(1, p - n + 1) - 1:]           # inverse of the non-null eigenvalues
    lj = np.tile(inv, (len(inv), 1)).T              # lj[r, c] = 1/lambda_r: the sample points
    d = lj - lj.T                                   # 1/lambda_r - 1/lambda_c
    denom = d ** 2 + h ** 2 * lj ** 2
    theta = np.mean(lj * d / denom, axis=0)         # Hilbert transform at each 1/lambda_c
    htheta = np.mean(lj * (h * lj) / denom, axis=0)  # smoothed density at each 1/lambda_c
    a2 = theta ** 2 + htheta ** 2
    if p <= n:
        delta = 1 / ((1 - c) ** 2 * inv + 2 * c * (1 - c) * inv * theta + c ** 2 * inv * a2)
    else:
        delta0 = 1 / ((c - 1) * np.mean(inv))
        delta = np.r_[np.full(p - n, delta0), 1 / (inv * a2)]
    delta = delta * lam.sum() / delta.sum()
    return (u * delta) @ u.T


def sector_factor(y: np.ndarray | pd.DataFrame, sectors: list[str] | np.ndarray) -> np.ndarray:
    """Each stock on the market (equal-weight) return and its own sector's excess return:
    Σ = B F Bᵀ + D with F the factor covariance and D the specific variances."""
    y = _array(y)
    sectors = np.asarray(sectors)
    mkt = y.mean(1)
    names = np.unique(sectors)
    fac = np.column_stack([mkt] + [y[:, sectors == s].mean(1) - mkt for s in names])
    b = np.zeros((y.shape[1], fac.shape[1]))
    resid = np.zeros(y.shape[1])
    ones = np.ones(len(y))
    for j in range(y.shape[1]):
        cols = [0, 1 + int(np.searchsorted(names, sectors[j]))]
        x = np.column_stack([ones, fac[:, cols]])
        coef, *_ = np.linalg.lstsq(x, y[:, j], rcond=None)
        b[j, cols] = coef[1:]
        resid[j] = np.var(y[:, j] - x @ coef, ddof=1)
    return b @ np.cov(fac, rowvar=False) @ b.T + np.diag(resid)


def to_correlation(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    corr = cov / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    return corr


ESTIMATORS = {"qis": qis, "ledoit_wolf": ledoit_wolf, "sample": sample}
