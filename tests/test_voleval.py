"""Tests for core.voleval: significance, calibration, sizing, slices, sanity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import voleval as ev
from core import volmodels as vm


def _panel(n_dates: int = 300, n_sym: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2024-01-02", periods=n_dates), n_sym)
    sigma2 = np.exp(rng.normal(np.log(4e-4), 0.5, n_dates * n_sym))
    y = sigma2 * rng.chisquare(3, n_dates * n_sym) / 3     # noisy realized target, mean sigma2
    return pd.DataFrame({"date": dates, "sigma2": sigma2, "y": y})


def test_qlike_rows_matches_qlike() -> None:
    p = _panel(50, 5)
    assert ev.qlike_rows(p["y"], p["sigma2"]).mean() == pytest.approx(vm.qlike(p["y"], p["sigma2"]))


def test_diebold_mariano_detects_a_better_model_and_not_a_tie() -> None:
    p = _panel()
    good = ev.qlike_rows(p["y"], p["sigma2"])                 # knows the true variance
    bad = ev.qlike_rows(p["y"], p["sigma2"] * 1.8)            # biased
    dm = ev.diebold_mariano(good, bad, p["date"], horizon=3)
    assert dm["mean_diff"] < 0 and dm["p_a_better"] < 0.001
    assert ev.diebold_mariano(bad, good, p["date"])["p_a_better"] > 0.999
    tie = ev.diebold_mariano(good, good + np.random.default_rng(1).normal(0, 1e-9, len(good)), p["date"])
    assert 0.0 < tie["p_a_better"] < 1.0
    assert dm["lags"] >= 2 and dm["sessions"] == 300


def test_overlap_widens_the_standard_error() -> None:
    # differentials that persist for 3 sessions (like overlapping 3-day targets)
    rng = np.random.default_rng(2)
    base = np.repeat(rng.normal(-0.02, 0.2, 200), 3)
    dates = pd.bdate_range("2020-01-01", periods=600)
    no_hac = ev.diebold_mariano(base, np.zeros(600), dates, lags=0)
    hac = ev.diebold_mariano(base, np.zeros(600), dates, horizon=3)
    assert abs(hac["stat"]) < abs(no_hac["stat"])


def test_calibration_and_sizing() -> None:
    p = _panel()
    mz = ev.mincer_zarnowitz(p["y"], p["sigma2"])
    assert mz["slope"] == pytest.approx(1.0, abs=0.1) and mz["mean_ratio"] == pytest.approx(1.0, abs=0.05)
    flat = ev.mincer_zarnowitz(p["y"], np.full(len(p), p["sigma2"].mean()) * np.exp(
        np.random.default_rng(3).normal(0, 0.01, len(p))))
    assert flat["r2"] < 0.05                                   # an uninformative forecast
    good = ev.sizing_error(p["y"], p["sigma2"])
    under = ev.sizing_error(p["y"], p["sigma2"] / 3)            # forecasts too low: breaches
    assert under["breach_rate"] > good["breach_rate"] and under["rms_log"] > good["rms_log"]


def test_earnings_reactions_and_windows() -> None:
    sessions = pd.bdate_range("2026-01-05", periods=10)        # Mon 5 .. Fri 16
    events = pd.DataFrame({"symbol": ["A", "B", "C", "D"],
                           "report_date": pd.to_datetime(["2026-01-07", "2026-01-07", "2026-01-10", "2026-01-12"]),
                           "timing": ["am", "pm", "pm", None]})
    r = ev.earnings_reaction_sessions(events, sessions).set_index("symbol")["session"]
    assert r["A"] == pd.Timestamp("2026-01-07")                # before the open: same day
    assert r["B"] == pd.Timestamp("2026-01-08")                # after the close: next session
    assert r["C"] == pd.Timestamp("2026-01-12")                # Saturday report: Monday
    assert set(r.loc[["D"]]) == {pd.Timestamp("2026-01-12"), pd.Timestamp("2026-01-13")}
    reacts = ev.earnings_reaction_sessions(events, sessions)
    flags = ev.earnings_window(pd.Series(["A", "A", "A", "B"]),
                               pd.Series(pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-07"])),
                               reacts, sessions, horizon=3)
    # A reacts on the 7th: windows from the 5th (6,7,8) and 6th (7,8,9) see it, the 7th's (8,9,12) not
    assert flags.tolist() == [True, True, False, True]


def test_regimes_and_young_listings() -> None:
    dates = pd.Series(np.repeat(pd.bdate_range("2024-01-01", periods=9), 2))
    var_m = pd.Series(np.repeat(np.arange(1, 10, dtype=float), 2))
    labels = ev.regime_labels(dates, var_m)
    assert labels.tolist()[:2] == ["calm", "calm"] and labels.tolist()[-2:] == ["stressed", "stressed"]
    first = pd.Series({"OLD": pd.Timestamp("2016-01-04"), "NEW": pd.Timestamp("2025-11-01")})
    young = ev.young_listing(pd.Series(["OLD", "NEW"]), pd.Series(pd.to_datetime(["2026-01-05"] * 2)), first)
    assert young.tolist() == [False, True]


def test_sanity_failures() -> None:
    coefs = pd.DataFrame({"symbol": ["A", "B"], "b0": [-1.0, -1.1], "b_d": [0.3, 0.3], "b_w": [0.3, 0.3],
                          "b_m": [0.25, 0.25], "smear": [1.3, 1.4], "n_obs": [500, 500], "method": "stock"})
    fit = vm.HarFit(coefs, "stock")
    ok = pd.Series({"A": 3 * 0.3 ** 2 / 252, "B": 3 * 0.5 ** 2 / 252})   # 30% and 50% vol
    assert ev.sanity_failures(fit, ok) == []
    broken = vm.HarFit(coefs.assign(b_d=[np.nan, 0.3]), "stock")
    assert "non-finite coefficients" in ev.sanity_failures(broken, ok)
    crazy = pd.Series({"A": 3 * 30.0 ** 2 / 252, "B": ok["B"]})          # 3000% vol
    assert any("implausible" in p for p in ev.sanity_failures(fit, crazy))
