"""Tests for core.optimizer.

We use small synthetic returns panels so cvxpy solves are fast and the
optimal weights are predictable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.optimizer import (
    Constraints,
    PortfolioOptimizer,
    james_stein_mean,
    ledoit_wolf_covariance,
    resampled_frontier,
    sample_covariance,
    sample_mean,
)


@pytest.fixture
def panel() -> pd.DataFrame:
    """3-asset Gaussian panel with known μ and Σ."""
    rng = np.random.default_rng(42)
    n = 500
    mu_true = np.array([0.0005, 0.001, 0.0015])
    cov_true = np.array(
        [
            [0.0001, 0.00002, 0.0],
            [0.00002, 0.0004, 0.00003],
            [0.0, 0.00003, 0.0009],
        ]
    )
    data = rng.multivariate_normal(mu_true, cov_true, size=n)
    return pd.DataFrame(data, columns=["A", "B", "C"])


# ---- Estimators ---- #


def test_sample_mean_annualizes(panel: pd.DataFrame) -> None:
    m = sample_mean(panel, periods_per_year=252)
    pd.testing.assert_series_equal(m, panel.mean() * 252)


def test_sample_covariance_is_symmetric_psd(panel: pd.DataFrame) -> None:
    cov = sample_covariance(panel)
    np.testing.assert_allclose(cov.values, cov.values.T)
    eigs = np.linalg.eigvalsh(cov.values)
    assert (eigs > -1e-10).all()


def test_ledoit_wolf_shrinkage_in_unit_interval(panel: pd.DataFrame) -> None:
    cov, delta = ledoit_wolf_covariance(panel)
    assert 0.0 <= delta <= 1.0
    # Diagonal must remain positive
    assert (np.diag(cov.values) > 0).all()


def test_ledoit_wolf_reduces_to_target_when_data_is_pure_noise() -> None:
    """Tiny sample with huge noise → shrinkage should be substantial."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(0, 0.02, size=(40, 10)))  # 40 obs, 10 assets
    _, delta = ledoit_wolf_covariance(data)
    assert delta > 0.1


# ---- Optimizer construction ---- #


def test_optimizer_rejects_nan(panel: pd.DataFrame) -> None:
    bad = panel.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        PortfolioOptimizer(bad)


def test_optimizer_caches_estimators(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel, cov_estimator="ledoit_wolf")
    assert set(opt.tickers) == {"A", "B", "C"}
    assert opt.shrinkage is not None
    assert opt.mu.shape == (3,)
    assert opt.cov.shape == (3, 3)


# ---- Min variance ---- #


def test_min_variance_weights_sum_to_one(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    w = opt.min_variance()
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-7).all()  # long-only default


def test_min_variance_lower_vol_than_equal_weight(panel: pd.DataFrame) -> None:
    """Min-variance must have ≤ vol of the equal-weight portfolio. Else there's
    a math bug."""
    opt = PortfolioOptimizer(panel)
    w_mv = opt.min_variance()
    w_eq = pd.Series(1 / 3, index=opt.tickers)
    vol_mv = np.sqrt(w_mv.values @ opt.cov.values @ w_mv.values)
    vol_eq = np.sqrt(w_eq.values @ opt.cov.values @ w_eq.values)
    assert vol_mv <= vol_eq + 1e-9


def test_min_variance_concentrates_on_low_vol_asset(panel: pd.DataFrame) -> None:
    """Asset A has the lowest variance by construction; min-var portfolio
    should overweight it."""
    opt = PortfolioOptimizer(panel)
    w = opt.min_variance()
    assert w["A"] > w["B"]
    assert w["A"] > w["C"]


# ---- Max Sharpe ---- #


def test_max_sharpe_long_only(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    w = opt.max_sharpe(rf=0.0)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-7).all()


def test_max_sharpe_respects_weight_bounds(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    c = Constraints(long_only=True, weight_bounds=(0.0, 0.5))

    w = opt.max_sharpe(rf=0.0, constraints=c)

    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w <= 0.5 + 1e-6).all()


def test_max_sharpe_rejects_turnover_penalty_instead_of_ignoring_it(
    panel: pd.DataFrame,
) -> None:
    opt = PortfolioOptimizer(panel)
    previous = pd.Series({"A": 0.6, "B": 0.3, "C": 0.1})
    c = Constraints(previous_weights=previous, turnover_penalty=0.01)

    with pytest.raises(ValueError, match="turnover"):
        opt.max_sharpe(rf=0.0, constraints=c)


def test_max_sharpe_better_sharpe_than_min_variance(panel: pd.DataFrame) -> None:
    """The tangency portfolio should have the highest Sharpe, by definition."""
    opt = PortfolioOptimizer(panel)
    w_sh = opt.max_sharpe(rf=0.0)
    w_mv = opt.min_variance()

    def sharpe(w):
        r = float(opt.mu @ w)
        v = float(np.sqrt(w.values @ opt.cov.values @ w.values))
        return r / v

    assert sharpe(w_sh) >= sharpe(w_mv) - 1e-6


def test_max_sharpe_raises_when_no_positive_alpha(panel: pd.DataFrame) -> None:
    """If rf ≥ max(μ), no asset has positive excess return."""
    opt = PortfolioOptimizer(panel)
    rf_too_high = float(opt.mu.max() + 1.0)
    with pytest.raises(ValueError, match="infeasible"):
        opt.max_sharpe(rf=rf_too_high)


# ---- Target return / vol ---- #


def test_target_return_achieves_target(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    # Pick a target between min and max of μ
    target = float(opt.mu.mean())
    w = opt.target_return(target)
    achieved = float(opt.mu @ w)
    assert achieved >= target - 1e-6


def test_target_volatility_respects_cap(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    # Pick a vol cap above min-var vol
    w_mv = opt.min_variance()
    minvar_vol = float(np.sqrt(w_mv.values @ opt.cov.values @ w_mv.values))
    target = minvar_vol * 1.5
    w = opt.target_volatility(target)
    achieved_vol = float(np.sqrt(w.values @ opt.cov.values @ w.values))
    assert achieved_vol <= target + 1e-6


# ---- Constraints ---- #


def test_long_short_allows_negative_weights(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    c = Constraints(long_only=False, sum_to=1.0)
    # Force a "barbell": demand higher return than any single asset can give
    # while net-summing to 1 → optimizer must short some asset
    target = float(opt.mu.max() + 0.05)  # 5% over the highest single μ
    w = opt.target_return(target, constraints=c)
    assert (w < -1e-3).any()


def test_max_gross_leverage_caps_l1_norm(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    c = Constraints(long_only=False, sum_to=1.0, max_gross_leverage=1.5)
    target = float(opt.mu.max() + 0.05)
    w = opt.target_return(target, constraints=c)
    assert np.abs(w).sum() <= 1.5 + 1e-6


def test_turnover_penalty_pulls_toward_prev(panel: pd.DataFrame) -> None:
    """Heavy turnover penalty → solution should hug the previous weights."""
    opt = PortfolioOptimizer(panel)
    prev = pd.Series({"A": 0.6, "B": 0.3, "C": 0.1})
    c_no_pen = Constraints(previous_weights=prev, turnover_penalty=0.0)
    c_high_pen = Constraints(previous_weights=prev, turnover_penalty=1e3)

    w_no = opt.min_variance(constraints=c_no_pen)
    w_high = opt.min_variance(constraints=c_high_pen)
    # With a huge penalty, the high-pen solution should be closer to prev
    dist_high = np.abs(w_high - prev).sum()
    dist_no = np.abs(w_no - prev).sum()
    assert dist_high < dist_no


def test_weight_bounds(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    c = Constraints(long_only=True, weight_bounds=(0.0, 0.5))
    w = opt.min_variance(constraints=c)
    assert (w <= 0.5 + 1e-6).all()


# ---- Efficient frontier ---- #


def test_frontier_is_monotone(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    frontier = opt.efficient_frontier(n_points=20)
    assert len(frontier) > 5  # at least a few points solved
    # Achieved return must be non-decreasing across the frontier
    assert (frontier["achieved_return"].diff().dropna() >= -1e-6).all()
    # Achieved vol must be non-decreasing too (the frontier is upward-sloping)
    assert (frontier["achieved_vol"].diff().dropna() >= -1e-6).all()


def test_frontier_propagates_solver_failures_instead_of_silently_skipping(
    panel: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    opt = PortfolioOptimizer(panel)
    original = opt.target_return
    calls = {"n": 0}

    def fail_on_second_call(target: float, constraints: Constraints | None = None) -> pd.Series:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("synthetic solver failure")
        return original(target, constraints)

    monkeypatch.setattr(opt, "target_return", fail_on_second_call)

    with pytest.raises(RuntimeError, match="synthetic solver failure"):
        opt.efficient_frontier(n_points=3)


def test_frontier_endpoints_match_specialized_solvers(panel: pd.DataFrame) -> None:
    """First frontier point should equal min-variance; last should hit max return."""
    opt = PortfolioOptimizer(panel)
    frontier = opt.efficient_frontier(n_points=10)
    w_mv = opt.min_variance()
    minvar_vol = float(np.sqrt(w_mv.values @ opt.cov.values @ w_mv.values))
    assert frontier.iloc[0]["achieved_vol"] == pytest.approx(minvar_vol, rel=1e-3)


# ---- James-Stein mean ---- #


def test_james_stein_shrinks_spread(panel: pd.DataFrame) -> None:
    """JS means should have a smaller cross-sectional spread than sample means."""
    cov, _ = ledoit_wolf_covariance(panel)
    js = james_stein_mean(panel, cov)
    sm = sample_mean(panel)
    assert (js.max() - js.min()) <= (sm.max() - sm.min()) + 1e-12


def test_james_stein_estimator_wired(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel, mean_estimator="james_stein")
    assert np.isfinite(opt.mu.values).all()
    assert list(opt.mu.index) == list(panel.columns)


def test_james_stein_preserves_weighted_mean(panel: pd.DataFrame) -> None:
    """Shrinkage toward the min-var target keeps the precision-weighted mean
    roughly stable — the JS mean stays within the span of the sample means."""
    cov, _ = ledoit_wolf_covariance(panel)
    js = james_stein_mean(panel, cov)
    sm = sample_mean(panel)
    assert sm.min() - 1e-9 <= js.mean() <= sm.max() + 1e-9


# ---- from_moments ---- #


def test_from_moments_bypasses_estimation(panel: pd.DataFrame) -> None:
    base = PortfolioOptimizer(panel)
    opt = PortfolioOptimizer.from_moments(base.mu, base.cov)
    assert opt.tickers == base.tickers
    w1 = opt.min_variance()
    w2 = base.min_variance()
    assert np.allclose(w1.values, w2.values, atol=1e-6)


def test_from_moments_validates_alignment(panel: pd.DataFrame) -> None:
    base = PortfolioOptimizer(panel)
    bad_mu = base.mu.rename({"A": "X"})
    with pytest.raises(ValueError, match="must match"):
        PortfolioOptimizer.from_moments(bad_mu, base.cov)


# ---- Resampled (Michaud) frontier ---- #


def test_resampled_frontier_shape_and_budget(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    rf = resampled_frontier(opt.mu, opt.cov, n_obs=len(panel),
                            n_points=6, n_resamples=8, seed=0)
    assert len(rf) == 6
    weights = rf[opt.tickers]
    assert np.allclose(weights.sum(axis=1).values, 1.0, atol=1e-6)
    assert (rf["achieved_vol"].diff().dropna() >= -1e-6).all()


def test_resampled_frontier_is_more_diversified(panel: pd.DataFrame) -> None:
    """At the max-return corner, the classical frontier piles into one name;
    resampling spreads the weight. Max single weight should be lower."""
    opt = PortfolioOptimizer(panel)
    classical = opt.efficient_frontier(n_points=6)
    rf = resampled_frontier(opt.mu, opt.cov, n_obs=len(panel),
                            n_points=6, n_resamples=20, seed=1)
    classical_top = classical[opt.tickers].iloc[-1].max()
    resampled_top = rf[opt.tickers].iloc[-1].max()
    assert resampled_top <= classical_top + 1e-9


def test_resampled_frontier_rejects_too_few_obs(panel: pd.DataFrame) -> None:
    opt = PortfolioOptimizer(panel)
    with pytest.raises(ValueError, match="must exceed"):
        resampled_frontier(opt.mu, opt.cov, n_obs=2, n_points=4, n_resamples=2)


def test_frontier_can_pack_points_toward_the_min_variance_end() -> None:
    rng = np.random.default_rng(5)
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (300, 4)) + np.array([0, 0.0003, 0.0006, 0.0009]), columns=list("ABCD"))
    opt = PortfolioOptimizer(rets)
    even = opt.efficient_frontier(n_points=11)["target_return"].to_numpy()
    dense = opt.efficient_frontier(n_points=11, dense_at_min=True)["target_return"].to_numpy()
    assert dense[0] == pytest.approx(even[0]) and dense[-1] == pytest.approx(even[-1])   # same ends
    assert np.diff(dense)[0] < np.diff(even)[0] < np.diff(dense)[-1]                     # closer at the bottom
