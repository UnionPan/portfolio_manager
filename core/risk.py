"""Risk analytics.

Functions in this module operate on a `returns` argument, which is either:

- a `pd.Series` of periodic returns (single asset / single portfolio) returns a scalar
- a `pd.DataFrame` of periodic returns (one column per asset) returns a Series
  indexed by asset

`periods_per_year` controls annualization. Default is 252 (daily business days).
For weekly returns pass 52, for monthly pass 12.

There are also a few *portfolio-level* helpers at the bottom (`portfolio_return`,
`portfolio_volatility`, `portfolio_sharpe`) that operate on (weights, mu, cov)
triples; these are what the optimizer in `core/optimizer.py` consumes.

What this module deliberately does NOT do
-----------------------------------------
- It does not optimize anything. That's `core/optimizer.py`.
- It does not back-test anything. That's `core/backtest.py` (Phase 2.5).
- It does not handle path-dependent risk (e.g. options Greeks). Long-only equity.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------- #
# Return / vol / Sharpe-family
# ---------------------------------------------------------------------- #


def annualized_return(
    returns: pd.Series | pd.DataFrame,
    periods_per_year: int = 252,
    method: Literal["arithmetic", "geometric"] = "arithmetic",
) -> float | pd.Series:
    """Annualized mean return.

    arithmetic: average return * periods_per_year. Common in academic papers.
    geometric:  product(1+r)^(periods_per_year/N) - 1. More honest for cumulating wealth.
    """
    if method == "arithmetic":
        return returns.mean() * periods_per_year
    if method != "geometric":
        raise ValueError(f"unknown method: {method}")

    if isinstance(returns, pd.Series):
        r = returns.dropna()
        n = len(r)
        if n == 0:
            return float("nan")
        cumulative = (1 + r).prod()
        return float(cumulative ** (periods_per_year / n) - 1)

    r = returns.dropna(how="all")
    if r.empty:
        return pd.Series(np.nan, index=returns.columns, dtype=float)
    counts = r.count()
    cumulative = (1 + r).prod(skipna=True)
    out = cumulative ** (periods_per_year / counts) - 1
    out[counts == 0] = np.nan
    return out


def annualized_volatility(
    returns: pd.Series | pd.DataFrame, periods_per_year: int = 252
) -> float | pd.Series:
    """Annualized standard deviation of returns. The square-root-of-time rule
    assumes returns are i.i.d.; wrong but close enough for most practical use."""
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series | pd.DataFrame,
    rf: float = 0.0,
    periods_per_year: int = 252,
) -> float | pd.Series:
    """Annualized Sharpe ratio. `rf` is the annual risk-free rate."""
    rf_per_period = rf / periods_per_year
    excess = returns - rf_per_period
    return (excess.mean() / excess.std()) * np.sqrt(periods_per_year)


def downside_deviation(
    returns: pd.Series | pd.DataFrame,
    target: float = 0.0,
    periods_per_year: int = 252,
) -> float | pd.Series:
    """Annualized stdev of returns below `target`. The denominator of Sortino."""
    downside = (returns - target).clip(upper=0)
    return np.sqrt((downside**2).mean()) * np.sqrt(periods_per_year)


def sortino_ratio(
    returns: pd.Series | pd.DataFrame,
    rf: float = 0.0,
    periods_per_year: int = 252,
) -> float | pd.Series:
    """Annualized Sortino: like Sharpe but penalizes only downside vol."""
    rf_per_period = rf / periods_per_year
    excess_mean = (returns - rf_per_period).mean()
    dd = downside_deviation(returns, target=rf_per_period, periods_per_year=1)
    # dd is already in per-period units; annualize both sides
    annual_excess = excess_mean * periods_per_year
    annual_dd = dd * np.sqrt(periods_per_year)
    return annual_excess / annual_dd


# ---------------------------------------------------------------------- #
# Drawdown
# ---------------------------------------------------------------------- #


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown at each point in time as a fraction (negative or zero).

    DD_t = wealth_t / max(1, wealth_{0..t}) - 1
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("drawdown_series expects a Series; use .apply for DataFrames")
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def max_drawdown(returns: pd.Series | pd.DataFrame) -> float | pd.Series:
    """Maximum drawdown as a (negative) fraction. -0.30 means -30% peak-to-trough."""
    if isinstance(returns, pd.DataFrame):
        return returns.apply(max_drawdown)
    return drawdown_series(returns).min()


def max_drawdown_duration(returns: pd.Series) -> int:
    """Longest stretch (in periods) the strategy spent under a previous peak.

    Useful complement to max_drawdown — a -30% DD that recovered in two months is
    very different from one that took three years.
    """
    dd = drawdown_series(returns)
    under_water = (dd < 0).astype(int)
    # Run-length encoding of consecutive 1s
    longest = current = 0
    for v in under_water.values:
        if v:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def calmar_ratio(
    returns: pd.Series | pd.DataFrame, periods_per_year: int = 252
) -> float | pd.Series:
    """Annualized return divided by |max drawdown|. Pain-adjusted return."""
    ar = annualized_return(returns, periods_per_year, method="geometric")
    mdd = max_drawdown(returns)
    denom = np.abs(mdd)
    if isinstance(denom, pd.Series):
        result = ar / denom.replace(0, np.nan)
        return result.mask((denom == 0) & (ar > 0), np.inf)
    if denom == 0:
        if ar > 0:
            return float("inf")
        if ar < 0:
            return float("-inf")
        return float("nan")
    return ar / denom


# ---------------------------------------------------------------------- #
# Value-at-Risk
# ---------------------------------------------------------------------- #


def value_at_risk(
    returns: pd.Series | pd.DataFrame,
    alpha: float = 0.05,
    method: Literal["historical", "parametric", "cornish_fisher"] = "historical",
) -> float | pd.Series:
    """VaR at confidence level (1 - alpha). Reported as a *negative* number so
    that "VaR = -0.025" means "5% of the time we lose 2.5% or more."

    method:
        historical:     empirical alpha-quantile of the returns.
        parametric:     gaussian approximation: mu + sigma * z_alpha.
        cornish_fisher: parametric, corrected for skew and kurtosis.
                        Useful when returns are non-normal (which they always are).
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda s: value_at_risk(s, alpha, method))

    r = returns.dropna()
    if method == "historical":
        return float(r.quantile(alpha))

    mu = r.mean()
    sigma = r.std()
    z = stats.norm.ppf(alpha)

    if method == "parametric":
        return float(mu + sigma * z)

    if method == "cornish_fisher":
        # Cornish-Fisher expansion adjusts the gaussian quantile for skew and
        # excess kurtosis. Reference: Favre & Galeano (2002).
        skew = r.skew()
        kurt = r.kurtosis()  # pandas kurt() is excess kurtosis already
        z_cf = (
            z
            + (z**2 - 1) * skew / 6
            + (z**3 - 3 * z) * kurt / 24
            - (2 * z**3 - 5 * z) * skew**2 / 36
        )
        return float(mu + sigma * z_cf)

    raise ValueError(f"unknown method: {method}")


def conditional_value_at_risk(
    returns: pd.Series | pd.DataFrame, alpha: float = 0.05
) -> float | pd.Series:
    """CVaR / Expected Shortfall: average loss in the worst alpha-fraction of days.

    Reported as a negative number. Always ≤ VaR, since it's a conditional mean
    over the tail past the VaR threshold.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda s: conditional_value_at_risk(s, alpha))

    r = returns.dropna()
    var = r.quantile(alpha)
    tail = r[r <= var]
    return float(tail.mean()) if len(tail) > 0 else float("nan")


# ---------------------------------------------------------------------- #
# Beta / market sensitivity
# ---------------------------------------------------------------------- #


def beta(returns: pd.Series | pd.DataFrame, market: pd.Series) -> float | pd.Series:
    """OLS beta of `returns` against `market`. Aligns on the index intersection."""
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda s: beta(s, market))

    df = pd.concat([returns, market], axis=1, join="inner").dropna()
    if len(df) < 2:
        return float("nan")
    cov = df.cov().iloc[0, 1]
    var_m = df.iloc[:, 1].var()
    return float(cov / var_m) if var_m > 0 else float("nan")


# ---------------------------------------------------------------------- #
# Fama-French factor regression
# ---------------------------------------------------------------------- #


def fama_french_regression(
    returns: pd.Series,
    n_factors: Literal[3, 5] = 3,
    rf_subtract: bool = True,
) -> pd.Series:
    """Regress a return series on the Fama-French factors.

    Downloads the FF daily research factors from Ken French's data library
    via `pandas-datareader`. The output is a Series with:

        alpha           - daily intercept
        alpha_t         - t-stat for the intercept
        beta_mkt        - loading on Mkt-RF
        beta_smb        - loading on SMB (size)
        beta_hml        - loading on HML (value)
        [beta_rmw]      - loading on RMW (profitability), 5-factor only
        [beta_cma]      - loading on CMA (investment), 5-factor only
        r_squared       - R^2 of the regression
        ann_alpha_pct   - alpha annualized to percent

    `rf_subtract=True` subtracts the risk-free rate from the input return before
    regressing (standard treatment; the FF model decomposes excess returns).
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("fama_french_regression takes a single return series")
    if n_factors not in (3, 5):
        raise ValueError(f"n_factors must be 3 or 5, got {n_factors}")
    try:
        from pandas_datareader import data as pdr
    except ImportError as e:
        raise ImportError(
            "fama_french_regression needs pandas-datareader. Install with "
            "`pip install pandas-datareader`."
        ) from e
    import statsmodels.api as sm

    dataset_name = (
        "F-F_Research_Data_Factors_daily" if n_factors == 3 else "F-F_Research_Data_5_Factors_2x3_daily"
    )
    factors = pdr.DataReader(
        dataset_name,
        "famafrench",
        start=returns.index.min(),
        end=returns.index.max(),
    )[0] / 100.0  # FF data is in percent
    factors.index = pd.to_datetime(factors.index)

    df = pd.concat([returns.rename("ret"), factors], axis=1, join="inner").dropna()
    if len(df) < 30:
        warnings.warn(
            f"only {len(df)} overlapping observations; FF regression is unreliable",
            stacklevel=2,
        )

    rf = df["RF"]
    y = df["ret"] - rf if rf_subtract else df["ret"]

    factor_cols = ["Mkt-RF", "SMB", "HML"] + (["RMW", "CMA"] if n_factors == 5 else [])
    x = sm.add_constant(df[factor_cols])
    fit = sm.OLS(y, x).fit()

    out = {
        "alpha": float(fit.params["const"]),
        "alpha_t": float(fit.tvalues["const"]),
        "beta_mkt": float(fit.params["Mkt-RF"]),
        "beta_smb": float(fit.params["SMB"]),
        "beta_hml": float(fit.params["HML"]),
    }
    if n_factors == 5:
        out["beta_rmw"] = float(fit.params["RMW"])
        out["beta_cma"] = float(fit.params["CMA"])
    out["r_squared"] = float(fit.rsquared)
    out["ann_alpha_pct"] = out["alpha"] * 252 * 100
    return pd.Series(out)


# ---------------------------------------------------------------------- #
# Portfolio-level helpers (consumed by core/optimizer.py)
# ---------------------------------------------------------------------- #


def portfolio_return(weights: pd.Series | np.ndarray, mu: pd.Series | np.ndarray) -> float:
    """Expected portfolio return = w' μ. Per-period unless caller pre-annualized."""
    return float(np.asarray(weights) @ np.asarray(mu))


def portfolio_volatility(
    weights: pd.Series | np.ndarray, cov: pd.DataFrame | np.ndarray
) -> float:
    """Portfolio volatility = sqrt(w' Σ w). Per-period unless cov was annualized."""
    w = np.asarray(weights)
    return float(np.sqrt(w @ np.asarray(cov) @ w))


def portfolio_sharpe(
    weights: pd.Series | np.ndarray,
    mu: pd.Series | np.ndarray,
    cov: pd.DataFrame | np.ndarray,
    rf: float = 0.0,
) -> float:
    """Closed-form Sharpe given (w, μ, Σ). Assumes all three are in the same time unit."""
    return (portfolio_return(weights, mu) - rf) / portfolio_volatility(weights, cov)


def summary(
    returns: pd.Series | pd.DataFrame,
    rf: float = 0.0,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """One-stop summary: returns a DataFrame with the canonical metrics per asset.

    Columns: ann_return, ann_vol, sharpe, sortino, max_drawdown, mdd_duration,
             calmar, var_95, cvar_95, skew, kurt.
    """
    if isinstance(returns, pd.Series):
        returns = returns.to_frame()
    out = pd.DataFrame(index=returns.columns)
    out["ann_return"] = annualized_return(returns, periods_per_year, method="geometric")
    out["ann_vol"] = annualized_volatility(returns, periods_per_year)
    out["sharpe"] = sharpe_ratio(returns, rf, periods_per_year)
    out["sortino"] = sortino_ratio(returns, rf, periods_per_year)
    out["max_drawdown"] = max_drawdown(returns)
    out["mdd_duration"] = pd.Series(
        {c: max_drawdown_duration(returns[c].dropna()) for c in returns.columns}
    )
    out["calmar"] = calmar_ratio(returns, periods_per_year)
    out["var_95"] = value_at_risk(returns, alpha=0.05, method="historical")
    out["cvar_95"] = conditional_value_at_risk(returns, alpha=0.05)
    out["skew"] = returns.skew()
    out["kurt"] = returns.kurt()
    return out
