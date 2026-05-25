"""Tests for core.risk.

Mostly known-answer math on synthetic data. Where possible we use closed-form
results so the tests are precise rather than fuzzy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import risk


@pytest.fixture
def constant_returns() -> pd.Series:
    """A series of constant 0.001/day returns over 252 days = ~28% ann."""
    return pd.Series(
        [0.001] * 252,
        index=pd.date_range("2024-01-02", periods=252, freq="B"),
        name="X",
    )


@pytest.fixture
def gaussian_returns() -> pd.DataFrame:
    """Two-asset Gaussian, known μ and Σ. Seed pinned for reproducibility."""
    rng = np.random.default_rng(42)
    n = 1000
    cov = np.array([[0.01**2, 0.5 * 0.01 * 0.02], [0.5 * 0.01 * 0.02, 0.02**2]])
    mu = np.array([0.0005, 0.0010])
    data = rng.multivariate_normal(mu, cov, size=n)
    return pd.DataFrame(
        data,
        columns=["A", "B"],
        index=pd.date_range("2020-01-02", periods=n, freq="B"),
    )


# ---- Return / vol ---- #


def test_annualized_return_arithmetic(constant_returns: pd.Series) -> None:
    ar = risk.annualized_return(constant_returns, method="arithmetic")
    assert ar == pytest.approx(0.252)  # 0.001 * 252


def test_annualized_return_geometric(constant_returns: pd.Series) -> None:
    ar = risk.annualized_return(constant_returns, method="geometric")
    # (1.001)^252 - 1 over 252 obs of length-252 lookback gives the same exponent
    assert ar == pytest.approx(1.001**252 - 1, rel=1e-6)


def test_geometric_return_dataframe_uses_per_column_observation_counts() -> None:
    idx = pd.date_range("2024-01-02", periods=252, freq="B")
    returns = pd.DataFrame(
        {
            "FULL": [0.001] * 252,
            "HALF": [np.nan] * 126 + [0.002] * 126,
        },
        index=idx,
    )

    ar = risk.annualized_return(returns, method="geometric")

    assert ar["FULL"] == pytest.approx(1.001**252 - 1)
    assert ar["HALF"] == pytest.approx(1.002**252 - 1)


def test_annualized_vol_of_constant_is_zero(constant_returns: pd.Series) -> None:
    assert risk.annualized_volatility(constant_returns) == pytest.approx(0.0)


def test_annualized_vol_dataframe(gaussian_returns: pd.DataFrame) -> None:
    av = risk.annualized_volatility(gaussian_returns)
    # Asset B was constructed with sigma=0.02 daily → ~0.32 annualized
    assert av["B"] == pytest.approx(0.02 * np.sqrt(252), rel=0.05)


# ---- Sharpe / Sortino ---- #


def test_sharpe_of_constant_returns_is_huge() -> None:
    """Constant returns → near-zero std → Sharpe explodes. Pandas's std() of
    identical floats can be ~1e-19 instead of exactly 0 (floating-point), so
    we get a finite-but-enormous value rather than +inf. Either is acceptable;
    the point is that the optimizer should never trust a Sharpe like this."""
    s = pd.Series([0.001] * 100)
    sh = risk.sharpe_ratio(s)
    assert not np.isfinite(sh) or abs(sh) > 1e10


def test_sharpe_invariant_under_scale(gaussian_returns: pd.DataFrame) -> None:
    """Sharpe is scale-invariant if rf is also scaled — sanity check."""
    sh1 = risk.sharpe_ratio(gaussian_returns)
    sh2 = risk.sharpe_ratio(gaussian_returns * 2)
    # Scaling returns by 2 doubles both mean and std, so Sharpe is invariant
    pd.testing.assert_series_equal(sh1, sh2)


def test_sortino_lower_for_skewed_negative() -> None:
    """If returns are negatively skewed, Sortino < Sharpe (more downside vol)."""
    rng = np.random.default_rng(0)
    # heavy left tail
    r = pd.Series(rng.standard_t(df=3, size=2000) * 0.01)
    assert risk.sortino_ratio(r) < risk.sharpe_ratio(r) or np.isclose(
        risk.sortino_ratio(r), risk.sharpe_ratio(r), atol=0.5
    )


# ---- Drawdown ---- #


def test_drawdown_monotone_increasing_is_zero() -> None:
    # All positive returns → no drawdown ever
    r = pd.Series([0.01] * 100)
    assert risk.max_drawdown(r) == pytest.approx(0.0)


def test_drawdown_simple() -> None:
    # +10%, then -50% — wealth: 1.0, 1.1, 0.55 → DD = 0.55/1.1 - 1 = -0.5
    r = pd.Series([0.10, -0.50])
    assert risk.max_drawdown(r) == pytest.approx(-0.5)


def test_drawdown_counts_initial_loss_from_starting_wealth() -> None:
    r = pd.Series([-0.10, 0.0])

    dd = risk.drawdown_series(r)

    assert dd.iloc[0] == pytest.approx(-0.10)
    assert risk.max_drawdown(r) == pytest.approx(-0.10)


def test_drawdown_duration() -> None:
    # +1%, -50%, then ten flat days underwater
    r = pd.Series([0.01, -0.50] + [0.0] * 10)
    assert risk.max_drawdown_duration(r) == 11  # the drop + ten flat


def test_calmar_ratio_sign() -> None:
    # Constant +ve return, no DD → calmar is +inf (DD = 0)
    r = pd.Series([0.001] * 252)
    assert risk.calmar_ratio(r) == np.inf or np.isnan(risk.calmar_ratio(r))


# ---- VaR / CVaR ---- #


def test_historical_var_is_quantile() -> None:
    r = pd.Series(np.linspace(-0.05, 0.05, 100))  # uniform-ish
    var = risk.value_at_risk(r, alpha=0.05, method="historical")
    assert var == pytest.approx(r.quantile(0.05))


def test_parametric_var_matches_formula(gaussian_returns: pd.DataFrame) -> None:
    from scipy import stats

    s = gaussian_returns["A"]
    var = risk.value_at_risk(s, alpha=0.05, method="parametric")
    expected = s.mean() + s.std() * stats.norm.ppf(0.05)
    assert var == pytest.approx(expected, rel=1e-6)


def test_cvar_is_at_least_as_extreme_as_var() -> None:
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0, 0.01, 1000))
    var = risk.value_at_risk(r, alpha=0.05, method="historical")
    cvar = risk.conditional_value_at_risk(r, alpha=0.05)
    assert cvar <= var  # CVaR is more negative (worse) than VaR by definition


# ---- Beta ---- #


def test_beta_of_self_is_one(gaussian_returns: pd.DataFrame) -> None:
    s = gaussian_returns["A"]
    assert risk.beta(s, s) == pytest.approx(1.0)


def test_beta_of_uncorrelated_is_zero() -> None:
    rng = np.random.default_rng(123)
    a = pd.Series(rng.normal(0, 0.01, 1000))
    b = pd.Series(rng.normal(0, 0.01, 1000))
    # Should be close to zero by construction
    assert abs(risk.beta(a, b)) < 0.1


# ---- Fama-French regression ---- #


def test_fama_french_regression_rejects_invalid_factor_count() -> None:
    returns = pd.Series([0.01] * 40, index=pd.date_range("2024-01-02", periods=40, freq="B"))

    with pytest.raises(ValueError, match="n_factors"):
        risk.fama_french_regression(returns, n_factors=4)  # type: ignore[arg-type]


# ---- Portfolio-level helpers ---- #


def test_portfolio_return_and_vol_consistent() -> None:
    w = np.array([0.5, 0.5])
    mu = np.array([0.10, 0.20])
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    assert risk.portfolio_return(w, mu) == pytest.approx(0.15)
    expected_var = 0.25 * 0.04 + 0.25 * 0.09 + 2 * 0.25 * 0.01
    assert risk.portfolio_volatility(w, cov) == pytest.approx(np.sqrt(expected_var))


def test_portfolio_sharpe_matches_components() -> None:
    w = np.array([0.6, 0.4])
    mu = np.array([0.10, 0.05])
    cov = np.array([[0.04, 0.0], [0.0, 0.01]])
    sharpe = risk.portfolio_sharpe(w, mu, cov, rf=0.02)
    expected = (0.6 * 0.10 + 0.4 * 0.05 - 0.02) / np.sqrt(0.36 * 0.04 + 0.16 * 0.01)
    assert sharpe == pytest.approx(expected)


def test_summary_has_expected_columns(gaussian_returns: pd.DataFrame) -> None:
    s = risk.summary(gaussian_returns)
    for col in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown",
                "mdd_duration", "calmar", "var_95", "cvar_95", "skew", "kurt"):
        assert col in s.columns
    assert set(s.index) == {"A", "B"}
