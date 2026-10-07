"""Tests for core.covariance on simulated data with a known covariance."""

from __future__ import annotations

import numpy as np
import pytest

from core import covariance as cov


def _world(p: int = 60, n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.random.Generator]:
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(p, 3)) * np.array([2.0, 1.0, 0.6])
    true = f @ f.T * 1e-4 + np.diag(rng.uniform(1, 9, p) * 1e-4)
    return true, rng


def _gmv_loss(est: np.ndarray, true: np.ndarray) -> float:
    w = np.linalg.solve(est, np.ones(len(true)))
    w /= w.sum()
    best = 1 / (np.ones(len(true)) @ np.linalg.solve(true, np.ones(len(true))))
    return float(w @ true @ w / best)


def test_shrinkage_beats_the_sample_covariance() -> None:
    true, rng = _world()
    chol = np.linalg.cholesky(true)
    losses = {"sample": [], "ledoit_wolf": [], "qis": []}
    for _ in range(20):
        y = rng.normal(size=(120, 60)) @ chol.T
        for name, fn in cov.ESTIMATORS.items():
            losses[name].append(_gmv_loss(fn(y), true))
    m = {k: np.mean(v) for k, v in losses.items()}
    assert m["qis"] < m["ledoit_wolf"] < m["sample"]          # the order seen on real data too
    assert m["qis"] < 1.6


def test_qis_preserves_the_trace_and_is_positive_definite() -> None:
    true, rng = _world(p=30, n=80)
    y = rng.normal(size=(80, 30)) @ np.linalg.cholesky(true).T
    s = cov.qis(y)
    assert np.trace(s) == pytest.approx(np.trace(np.cov(y, rowvar=False)), rel=1e-6)
    assert np.linalg.eigvalsh(s).min() > 0 and np.allclose(s, s.T)


def test_qis_with_more_symbols_than_sessions() -> None:
    _, rng = _world()
    y = rng.normal(size=(40, 60)) * 0.01
    s = cov.qis(y)
    assert np.linalg.eigvalsh(s).min() > 0                     # the sample covariance is singular here


def test_sector_factor_and_correlation() -> None:
    rng = np.random.default_rng(3)
    mkt = rng.normal(0, 0.01, 300)
    semis = rng.normal(0, 0.008, 300)
    y = np.column_stack([mkt + semis + rng.normal(0, 0.005, 300) for _ in range(3)]
                        + [mkt + rng.normal(0, 0.005, 300) for _ in range(3)])
    sectors = ["Semis"] * 3 + ["Software"] * 3
    c = cov.to_correlation(cov.sector_factor(y, sectors))
    assert np.allclose(np.diag(c), 1.0)
    assert c[0, 1] > c[0, 4] > 0                                # same sector closer than across sectors
    with pytest.raises(ValueError):
        cov.qis(np.array([[np.nan, 1.0], [0.0, 1.0]]))
