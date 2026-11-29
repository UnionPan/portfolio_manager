"""core.options pricing, smile and strategies: Black-Scholes, the smile fit and the arithmetic of
the strategy library, against hand-checked values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from core.options import forecast as fc
from core.options import pricing as px
from core.options import smile as sm
from core.options import strategies as st

MONTH = 30 / 365


# ---- pricing --------------------------------------------------------------------------- #

def test_black_scholes_matches_the_textbook_values() -> None:
    # S = K = 100, a year out, r = 5%, sigma = 20%: the call is 10.4506 and the put 5.5735
    assert px.price(px.CALL, 100, 100, 1.0, 0.05, 0.0, 0.2) == pytest.approx(10.4506, abs=1e-4)
    assert px.price(px.PUT, 100, 100, 1.0, 0.05, 0.0, 0.2) == pytest.approx(5.5735, abs=1e-4)
    assert px.delta(px.CALL, 100, 100, 1.0, 0.05, 0.0, 0.2) == pytest.approx(norm.cdf(0.35), abs=1e-9)


def test_put_call_parity_holds_with_dividends_on_arrays() -> None:
    rng = np.random.default_rng(0)
    S, K = rng.uniform(50, 150, 50), rng.uniform(50, 150, 50)
    T, r, q, vol = rng.uniform(0.02, 2, 50), rng.uniform(0, 0.06, 50), rng.uniform(0, 0.03, 50), rng.uniform(0.05, 1, 50)
    lhs = px.price(px.CALL, S, K, T, r, q, vol) - px.price(px.PUT, S, K, T, r, q, vol)
    assert lhs == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-9)
    assert px.forward(S, T, r, q) == pytest.approx(S * np.exp((r - q) * T))


def test_at_expiry_an_option_is_its_intrinsic_value() -> None:
    S = np.array([90.0, 100.0, 110.0])
    assert px.price(px.CALL, S, 100, 0.0).tolist() == [0.0, 0.0, 10.0]
    assert px.price(px.PUT, S, 100, -0.01).tolist() == [10.0, 0.0, 0.0]
    assert px.delta(px.PUT, S, 100, 0.0).tolist() == [-1.0, 0.0, 0.0]


# ---- smile ----------------------------------------------------------------------------- #

def test_the_smile_fit_recovers_the_smile_a_chain_was_priced_on(chain_on) -> None:
    truth = sm.Smile(0.22, -0.30, 0.05)
    chain = chain_on("SPY", 300.0, truth, expirations=("2020-01-31",))
    T = 31 / 365
    fit = sm.fit(chain, float(px.forward(300.0, T, 0.02, 0.0)), T)
    assert (fit.atm, fit.slope, fit.curve) == pytest.approx((0.22, -0.30, 0.05), rel=1e-6)


def test_the_smile_floors_at_a_share_of_atm_and_goes_flat_beyond_the_clip() -> None:
    smile = sm.Smile(0.2, -0.5, 0.0)
    T = MONTH
    far_call = 100 * np.exp(np.array([3.0, 10.0]) * 0.2 * np.sqrt(T))     # z = 3 and 10
    assert smile.iv(far_call, 100, T).tolist() == pytest.approx([0.2 * sm.FLOOR] * 2)
    far_put = 100 * np.exp(np.array([-4.0, -9.0]) * 0.2 * np.sqrt(T))
    assert smile.iv(far_put, 100, T).tolist() == pytest.approx([0.2 * 3.0] * 2)   # 1 + 0.5 * 4


def test_a_flat_smile_has_a_variance_swap_vol_equal_to_its_vol() -> None:
    assert sm.variance_swap_vol(sm.Smile(0.25), MONTH, 0.03, 0.01) == pytest.approx(0.25, abs=1e-4)
    # a put skew makes the variance swap dearer than the at-the-money vol, as VIX is
    assert sm.variance_swap_vol(sm.Smile(0.25, -0.3, 0.05), MONTH) > 0.26


def test_strike_for_delta_lands_on_the_target_delta() -> None:
    smile = sm.Smile(0.3, -0.25, 0.04)
    S, T, r, q = 100.0, MONTH, 0.02, 0.01
    F = float(px.forward(S, T, r, q))
    for kind, target in ((px.PUT, 0.16), (px.PUT, 0.05), (px.CALL, 0.25)):
        K = sm.strike_for_delta(kind, target, S, T, r, q, smile)
        assert abs(px.delta(kind, S, K, T, r, q, smile.iv(K, F, T))) == pytest.approx(target, abs=1e-3)
        assert (K < S) == (kind == px.PUT)


# ---- strategies ------------------------------------------------------------------------ #

def test_iron_condor_profile() -> None:
    p = st.profile(st.LIBRARY["iron_condor"], np.array([90.0, 95.0, 105.0, 110.0]), -2.0, 100.0)
    assert (p.max_profit, p.max_loss, p.capital) == pytest.approx((2.0, 3.0, 3.0))
    assert p.breakevens == pytest.approx((93.0, 107.0))
    assert np.array(p.profit_zones) == pytest.approx(np.array([[93.0, 107.0]]))


def test_profit_zones_run_between_the_breakevens() -> None:
    straddle = st.profile(st.LIBRARY["long_straddle"], np.array([100.0, 100.0]), 5.0, 100.0)
    assert np.array(straddle.profit_zones) == pytest.approx(np.array([[0.0, 95.0], [105.0, np.inf]]))     # below 95 or above 105
    spread = st.profile(st.LIBRARY["put_credit_spread"], np.array([90.0, 95.0]), -1.0, 100.0)
    assert np.array(spread.profit_zones) == pytest.approx(np.array([[94.0, np.inf]]))
    debit = st.profile(st.LIBRARY["put_debit_spread"], np.array([85.0, 98.0]), 4.0, 100.0)
    assert np.array(debit.profit_zones) == pytest.approx(np.array([[0.0, 94.0]]))
    free = st.profile(st.LIBRARY["long_strangle"], np.array([90.0, 110.0]), -0.5, 100.0)   # paid to hold it
    assert free.breakevens == () and free.profit_zones == ((0.0, np.inf),)


def test_each_strategy_names_the_view_it_pays_on() -> None:
    assert {n: s.outlook for n, s in st.LIBRARY.items()} == {
        "iron_condor": "range", "iron_butterfly": "range", "short_strangle": "range", "short_straddle": "range",
        "long_straddle": "move", "long_strangle": "move", "put_credit_spread": "up", "cash_secured_put": "up",
        "call_credit_spread": "down", "put_debit_spread": "down"}


def test_undefined_risk_and_cash_secured_capital() -> None:
    strangle = st.profile(st.LIBRARY["short_strangle"], np.array([90.0, 110.0]), -3.0, 100.0)
    assert strangle.max_loss == np.inf and strangle.max_profit == pytest.approx(3.0)
    assert strangle.capital == pytest.approx(st.NAKED_MARGIN * 100.0)
    straddle = st.profile(st.LIBRARY["long_straddle"], np.array([100.0, 100.0]), 5.0, 100.0)
    assert straddle.max_profit == np.inf and straddle.max_loss == pytest.approx(5.0)
    assert straddle.breakevens == pytest.approx((95.0, 105.0))
    put = st.profile(st.LIBRARY["cash_secured_put"], np.array([95.0]), -1.5, 100.0)
    assert (put.capital, put.max_loss, put.max_profit) == pytest.approx((95.0, 93.5, 1.5))
    assert put.breakevens == pytest.approx((93.5,))


def test_profile_does_not_depend_on_the_order_the_legs_are_listed_in() -> None:
    spec = st.LIBRARY["put_credit_spread"]                       # long 10-delta put, short 25-delta put
    flipped = st.Strategy("flipped", "", "directional", "", spec.legs[::-1], "max_loss")
    a = st.profile(spec, np.array([90.0, 95.0]), -1.0, 100.0)
    b = st.profile(flipped, np.array([95.0, 90.0]), -1.0, 100.0)
    assert (a.max_loss, a.max_profit, a.breakevens) == (b.max_loss, b.max_profit, b.breakevens) == (4.0, 1.0, (94.0,))


def test_the_strategies_that_collect_premium() -> None:
    assert {n for n, s in st.LIBRARY.items() if s.collects_premium} == {
        "iron_condor", "iron_butterfly", "short_strangle", "short_straddle",
        "put_credit_spread", "call_credit_spread", "cash_secured_put"}


def test_terminal_prices_average_to_the_forward() -> None:
    zq = norm.ppf(fc.LEVELS) + 0.3                       # even when the quantiles are off-centre
    S_T = st.terminal_prices([100.0, 250.0], [0.05, 0.2], zq)
    assert S_T.shape == (2, len(fc.LEVELS))
    assert S_T.mean(axis=-1) == pytest.approx([100.0, 250.0])


def test_outlook_is_fair_when_the_forecast_matches_the_implied_vol() -> None:
    spec, smile, S = st.LIBRARY["short_strangle"], sm.Smile(0.2), 100.0
    K = st.strikes_on_smile(spec, S, MONTH, 0.0, 0.0, smile)
    cost = float(st.value(spec, K, S, MONTH, 0.0, 0.0, smile))
    zq = norm.ppf(fc.LEVELS)
    fair = st.outlook(spec, K, cost, 20.0, S, 0.2 * np.sqrt(MONTH), zq)
    assert abs(fair["mean"] * 20.0) < 0.02 * abs(cost)              # no edge to within 2% of the premium
    assert 0.6 < fair["pop"] < 0.8                                  # inside both 16-delta strikes
    calm = st.outlook(spec, K, cost, 20.0, S, 0.15 * np.sqrt(MONTH), zq)
    assert calm["mean"] > 0 and calm["pop"] > fair["pop"] and calm["cvar"] > fair["cvar"]


def test_outlook_broadcasts_over_trades() -> None:
    spec, smile = st.LIBRARY["iron_condor"], sm.Smile(0.2)
    K = np.stack([st.strikes_on_smile(spec, S, MONTH, 0.0, 0.0, smile) for S in (100.0, 200.0)])
    cost = st.value(spec, K, np.array([100.0, 200.0]), MONTH, 0.0, 0.0, smile)
    out = st.outlook(spec, K, cost, np.array([3.0, 6.0]), np.array([100.0, 200.0]), np.full(2, 0.05),
                     np.tile(norm.ppf(fc.LEVELS), (2, 1)))
    assert out["pop"].shape == (2,) and out["pop"][0] == pytest.approx(out["pop"][1], abs=0.02)


def test_value_needs_a_smile_or_leg_vols() -> None:
    with pytest.raises(ValueError, match="smile"):
        st.value(st.LIBRARY["long_straddle"], np.array([100.0, 100.0]), 100.0, MONTH, 0.0, 0.0)
    legs = st.value(st.LIBRARY["long_straddle"], np.array([100.0, 100.0]), 100.0, MONTH, 0.0, 0.0, iv=[0.2, 0.2])
    assert float(legs) == pytest.approx(2 * float(px.price(px.CALL, 100, 100, MONTH, 0, 0, 0.2)))


def test_payoff_at_expiry() -> None:
    spec = st.LIBRARY["iron_condor"]
    S_T = pd.Series([80.0, 92.0, 100.0, 108.0, 130.0])
    assert st.payoff(spec, np.array([90.0, 95.0, 105.0, 110.0]), S_T).tolist() == [-5.0, -3.0, 0.0, -3.0, -5.0]
