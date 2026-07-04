"""Tests for core.online.

Math-correctness on small synthetic panels, plus the regret-style inequalities
that must hold by construction (BCRP dominates any fixed CRP, etc.).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import online


@pytest.fixture
def two_asset() -> pd.DataFrame:
    """Two assets, 200 days. Asset 0 trends up, asset 1 oscillates — so a
    rebalanced mix should beat either alone (the classic Cover example)."""
    rng = np.random.default_rng(7)
    n = 200
    a = rng.normal(0.0008, 0.01, n)
    b = rng.normal(0.0002, 0.02, n)
    return pd.DataFrame({"A": a, "B": b}, index=pd.date_range("2024-01-02", periods=n, freq="B"))


@pytest.fixture
def volatile_pair() -> pd.DataFrame:
    """Cover's canonical volatility-harvesting example: a cash asset (0% every
    period) and a stock that alternates +100% / -50%.

    Each asset *individually* round-trips to wealth 1 (cash stays 1; the stock
    does 2 × 0.5 = 1 per cycle). But a rebalanced 50/50 mix compounds: it earns
    0.5·1 + 0.5·2 = 1.5 on up-periods and 0.5·1 + 0.5·0.5 = 0.75 on down-periods,
    a 1.125× gain per cycle. So BCRP (which is exactly 50/50 here) beats both
    single assets by a wide margin — the cleanest possible test of harvesting.
    """
    n = 300
    cash = np.zeros(n)
    stock = np.where(np.arange(n) % 2 == 0, 1.0, -0.5)  # +100% then -50%
    return pd.DataFrame(
        {"CASH": cash, "STOCK": stock},
        index=pd.date_range("2024-01-02", periods=n, freq="B"),
    )


# ---- Price relatives ---- #


def test_price_relatives() -> None:
    r = pd.DataFrame({"A": [0.01, -0.02], "B": [0.0, 0.05]})
    x = online.price_relatives(r)
    assert x.iloc[0, 0] == pytest.approx(1.01)
    assert x.iloc[1, 1] == pytest.approx(1.05)


# ---- CRP ---- #


def test_crp_wealth_manual() -> None:
    # Two periods, two assets, equal weight.
    r = pd.DataFrame({"A": [0.10, 0.0], "B": [0.0, 0.20]})
    res = online.run_crp(r, [0.5, 0.5])
    # period 1: 0.5*1.10 + 0.5*1.0 = 1.05
    # period 2: 0.5*1.0 + 0.5*1.20 = 1.10
    # wealth: [1.05, 1.05*1.10 = 1.155]
    assert res.wealth.iloc[0] == pytest.approx(1.05)
    assert res.wealth.iloc[1] == pytest.approx(1.155)
    assert res.terminal_wealth == pytest.approx(1.155)


def test_crp_rejects_unnormalized_weights() -> None:
    r = pd.DataFrame({"A": [0.01], "B": [0.02]})
    with pytest.raises(ValueError, match="sum to 1"):
        online.run_crp(r, [0.5, 0.6])


def test_uniform_crp_on_identical_assets_equals_asset(two_asset: pd.DataFrame) -> None:
    # If both columns are the SAME asset, 1/n CRP wealth == that asset's wealth.
    same = pd.DataFrame({"A": two_asset["A"], "B": two_asset["A"]})
    res = online.run_uniform_crp(same)
    expected = (1 + two_asset["A"]).cumprod()
    np.testing.assert_allclose(res.wealth.values, expected.values, rtol=1e-10)


# ---- BCRP (hindsight) ---- #


def test_bcrp_weights_on_simplex(two_asset: pd.DataFrame) -> None:
    b = online.best_crp_weights(two_asset)
    assert b.sum() == pytest.approx(1.0, abs=1e-6)
    assert (b >= -1e-7).all()


def test_bcrp_dominates_uniform_and_singles(volatile_pair: pd.DataFrame) -> None:
    """BCRP is optimal in hindsight, so it must beat uniform CRP and both
    single-asset (corner) CRPs on terminal wealth."""
    bcrp = online.run_best_crp(volatile_pair)
    uniform = online.run_uniform_crp(volatile_pair)
    single_a = online.run_crp(volatile_pair, [1.0, 0.0])
    single_b = online.run_crp(volatile_pair, [0.0, 1.0])
    # Relative tolerance: BCRP is the hindsight optimum so it must dominate, but
    # the cvxpy solution lands ~1e-5 off the exact 50/50 corner, which on wealth
    # in the tens of millions shows up as a few-times-1e-7 relative shortfall vs.
    # the uniform CRP that happens to sit exactly at the optimum. Not a bug.
    rel = 1e-5
    assert bcrp.terminal_wealth >= uniform.terminal_wealth * (1 - rel)
    assert bcrp.terminal_wealth >= single_a.terminal_wealth * (1 - rel)
    assert bcrp.terminal_wealth >= single_b.terminal_wealth * (1 - rel)


def test_bcrp_harvests_volatility(volatile_pair: pd.DataFrame) -> None:
    """On the anti-correlated oscillating pair, both single assets roughly
    round-trip to ~1, but a 50/50 rebalance compounds gains — BCRP > 1."""
    bcrp = online.run_best_crp(volatile_pair)
    assert bcrp.terminal_wealth > 1.0


# ---- EG ---- #


def test_eg_weights_sum_to_one_each_period(two_asset: pd.DataFrame) -> None:
    res = online.run_eg(two_asset, eta=0.05)
    row_sums = res.weights.sum(axis=1)
    np.testing.assert_allclose(row_sums.values, 1.0, atol=1e-9)


def test_eg_weights_nonnegative(two_asset: pd.DataFrame) -> None:
    res = online.run_eg(two_asset, eta=0.05)
    assert (res.weights.values >= -1e-12).all()


def test_eg_first_weight_is_uniform(two_asset: pd.DataFrame) -> None:
    res = online.run_eg(two_asset, eta=0.05)
    np.testing.assert_allclose(res.weights.iloc[0].values, 0.5, atol=1e-12)


def test_eg_wealth_positive(two_asset: pd.DataFrame) -> None:
    res = online.run_eg(two_asset, eta=0.05)
    assert (res.wealth.values > 0).all()


# ---- Universal Portfolio ---- #


def test_universal_weights_valid(two_asset: pd.DataFrame) -> None:
    res = online.run_universal(two_asset, n_samples=500, seed=0)
    row_sums = res.weights.sum(axis=1)
    np.testing.assert_allclose(row_sums.values, 1.0, atol=1e-9)
    assert (res.weights.values >= -1e-12).all()


def test_universal_first_weight_near_uniform(two_asset: pd.DataFrame) -> None:
    """With a Dirichlet(1) prior and no data yet, the t=0 weight is the mean of
    the sampled simplex = uniform (up to MC noise)."""
    res = online.run_universal(two_asset, n_samples=5000, seed=1)
    np.testing.assert_allclose(res.weights.iloc[0].values, 0.5, atol=0.05)


def test_universal_between_worst_and_best_crp(volatile_pair: pd.DataFrame) -> None:
    """UP is an average over CRPs, so its terminal wealth lies between the worst
    and best CRP corner outcomes, and should land near (a bit under) BCRP."""
    up = online.run_universal(volatile_pair, n_samples=2000, seed=2)
    bcrp = online.run_best_crp(volatile_pair)
    single_a = online.run_crp(volatile_pair, [1.0, 0.0])
    single_b = online.run_crp(volatile_pair, [0.0, 1.0])
    worst = min(single_a.terminal_wealth, single_b.terminal_wealth)
    assert worst - 1e-6 <= up.terminal_wealth <= bcrp.terminal_wealth + 1e-6


def test_universal_beats_worst_corner(volatile_pair: pd.DataFrame) -> None:
    """UP harvests *some* volatility, so it must beat the non-harvesting worst
    single-asset corner (here both corners round-trip to 1.0). Note UP does NOT
    generally beat uniform CRP — when uniform happens to be near-BCRP-optimal
    (as it is here), UP's averaging over inferior CRPs leaves it below uniform.
    UP's guarantee is asymptotic convergence to BCRP, not beating any one CRP."""
    up = online.run_universal(volatile_pair, n_samples=2000, seed=3)
    single_cash = online.run_crp(volatile_pair, [1.0, 0.0])
    single_stock = online.run_crp(volatile_pair, [0.0, 1.0])
    worst = min(single_cash.terminal_wealth, single_stock.terminal_wealth)
    assert up.terminal_wealth > worst


# ---- Result helpers ---- #


def test_log_growth_rate_consistent(two_asset: pd.DataFrame) -> None:
    res = online.run_uniform_crp(two_asset)
    expected = np.log(res.terminal_wealth) / len(res.wealth)
    assert res.log_growth_rate == pytest.approx(expected)


# ====================================================================== #
# Canonical OLPS family: ONS, PAMR, OLMAR, Anticor
# ====================================================================== #


@pytest.fixture
def trending() -> pd.DataFrame:
    """A deterministic market where asset WIN compounds up and LOSE bleeds down
    every period. The hindsight-best CRP is all-WIN, so any 'follow-the-winner'
    algorithm (ONS, Universal) should tilt toward WIN over time."""
    n = 120
    win = np.full(n, 0.02)  # +2% every period
    lose = np.full(n, -0.01)  # -1% every period
    return pd.DataFrame(
        {"WIN": win, "LOSE": lose},
        index=pd.date_range("2024-01-02", periods=n, freq="B"),
    )


def _assert_valid_schedule(res: online.OnlineResult, returns: pd.DataFrame) -> None:
    """Every algorithm must emit a valid simplex schedule and positive wealth."""
    w = res.weights
    assert w.shape == returns.shape
    assert (w.index == returns.index).all()
    assert (w.values >= -1e-9).all(), "weights must be non-negative"
    assert np.allclose(w.sum(axis=1).values, 1.0, atol=1e-6), "rows must sum to 1"
    assert res.terminal_wealth > 0
    assert len(res.wealth) == len(returns)


def _first_weight_uniform(res: online.OnlineResult) -> None:
    n = res.weights.shape[1]
    assert np.allclose(res.weights.iloc[0].values, 1.0 / n)


# ---- shared validity across all new runners ---- #


@pytest.mark.parametrize(
    "runner",
    [online.run_ons, online.run_pamr, online.run_olmar, online.run_anticor],
)
def test_new_runners_emit_valid_simplex(runner, two_asset: pd.DataFrame) -> None:
    res = runner(two_asset)
    _assert_valid_schedule(res, two_asset)
    _first_weight_uniform(res)


# ---- ONS (Online Newton Step) ---- #


def test_ons_tilts_toward_winner(trending: pd.DataFrame) -> None:
    res = online.run_ons(trending)
    # By the end it should overweight the asset that compounded up.
    assert res.weights.iloc[-1]["WIN"] > res.weights.iloc[-1]["LOSE"]
    assert res.weights.iloc[-1]["WIN"] > 0.5


def test_ons_beats_uniform_on_trend(trending: pd.DataFrame) -> None:
    ons = online.run_ons(trending)
    uni = online.run_uniform_crp(trending)
    assert ons.terminal_wealth > uni.terminal_wealth


def test_ons_eta_blends_toward_uniform(trending: pd.DataFrame) -> None:
    # eta=1 forces pure uniform mixing every step.
    res = online.run_ons(trending, eta=1.0)
    n = res.weights.shape[1]
    assert np.allclose(res.weights.values, 1.0 / n)


# ---- PAMR (Passive-Aggressive Mean Reversion) ---- #


def test_pamr_harvests_mean_reversion(volatile_pair: pd.DataFrame) -> None:
    # On Cover's alternating market, buying the recent loser should beat 1/n.
    pamr = online.run_pamr(volatile_pair)
    uni = online.run_uniform_crp(volatile_pair)
    assert pamr.terminal_wealth > uni.terminal_wealth


def test_pamr_no_update_when_within_threshold(two_asset: pd.DataFrame) -> None:
    # With a huge epsilon the hinge loss is never active → weights never move.
    res = online.run_pamr(two_asset, eps=10.0)
    n = res.weights.shape[1]
    assert np.allclose(res.weights.values, 1.0 / n)


# ---- OLMAR (On-Line Moving Average Reversion) ---- #


def test_olmar_harvests_mean_reversion(volatile_pair: pd.DataFrame) -> None:
    olmar = online.run_olmar(volatile_pair, window=3)
    uni = online.run_uniform_crp(volatile_pair)
    assert olmar.terminal_wealth > uni.terminal_wealth


def test_olmar_window_validation(two_asset: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="window"):
        online.run_olmar(two_asset, window=1)


# ---- Anticor ---- #


def test_anticor_uniform_during_warmup(two_asset: pd.DataFrame) -> None:
    # Anticor needs 2*window observations before it can act; until then it
    # holds the uniform portfolio.
    window = 20
    res = online.run_anticor(two_asset, window=window)
    n = res.weights.shape[1]
    warmup = res.weights.iloc[: 2 * window]
    assert np.allclose(warmup.values, 1.0 / n)


def test_anticor_acts_after_warmup(two_asset: pd.DataFrame) -> None:
    res = online.run_anticor(two_asset, window=10)
    # After warmup at least some weights must depart from uniform.
    n = res.weights.shape[1]
    assert not np.allclose(res.weights.iloc[-1].values, 1.0 / n)


# ---- Registry + comparison ---- #


def test_run_all_covers_registry(two_asset: pd.DataFrame) -> None:
    results = online.run_all(two_asset)
    assert set(results) == set(online.ONLINE_STRATEGIES)
    # BCRP is hindsight-only and must not be a tradeable registry entry.
    assert "best_crp" not in online.ONLINE_STRATEGIES
    for res in results.values():
        _assert_valid_schedule(res, two_asset)


def test_summarize_strategies_sorted_leaderboard(two_asset: pd.DataFrame) -> None:
    results = online.run_all(two_asset)
    board = online.summarize_strategies(results)
    assert list(board.columns) == ["terminal_wealth", "log_growth_rate"]
    assert set(board.index) == set(results)
    # Sorted by terminal wealth, descending.
    assert board["terminal_wealth"].is_monotonic_decreasing
