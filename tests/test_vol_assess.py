"""Tests for vol_pipeline.assess: the training-time evaluation and the promotion rule."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from vol_pipeline import assess


@pytest.fixture
def world() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-02", periods=260)
    syms = [f"S{i}" for i in range(12)]
    idx = pd.MultiIndex.from_product([syms, dates], names=["symbol", "date"]).to_frame(index=False)
    sigma2 = np.exp(rng.normal(np.log(1e-3), 0.6, len(idx)))
    target = sigma2 * rng.chisquare(3, len(idx)) / 3
    wide = idx.assign(target=target, har_a=sigma2, har_b=sigma2 * np.exp(rng.normal(0, 0.05, len(idx))),
                      ewma=sigma2 * np.exp(rng.normal(0, 0.6, len(idx))))
    ds = idx.assign(var_m=sigma2 / 3)
    return wide, ds


def test_assess_table_and_slices(world: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    wide, ds = world
    events = pd.DataFrame({"symbol": ["S0", "S1"], "report_date": pd.to_datetime(["2024-06-04", "2024-07-10"]),
                           "timing": ["am", "pm"]})
    a = assess.assess(wide, ds, ["ewma", "har_a", "har_b"], events=events)
    t = a.table
    assert t.loc["har_a", "qlike"] < t.loc["ewma", "qlike"]
    assert t.loc["har_a", "dm_p_vs_ewma"] < 1e-6 and "dm_p_vs_ewma" not in t.dropna(axis=1).loc[["ewma"]]
    assert t.loc["har_a", "calibration_slope"] == pytest.approx(1.0, abs=0.1)
    for col in ("qlike_calm", "qlike_normal", "qlike_stressed", "qlike_earnings", "qlike_no_earnings",
                "earnings_loss_share", "sizing_breach_rate"):
        assert col in t.columns
    assert a.earnings_from == pd.Timestamp("2024-06-04")
    assert set(a.by_year.columns) == {"ewma", "har_a", "har_b"}


def test_decide(world: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    wide, ds = world
    a = assess.assess(wide, ds, ["ewma", "har_a", "har_b"])
    # no champion yet: the winner is registered and promoted
    d = assess.decide(a, winner="har_a", incumbent=None, sanity=[])
    assert d.chosen == "har_a" and d.promote
    # a winner that differs from the incumbent by noise does not replace it
    b_vs_a = assess.compare(a, "har_b", "har_a")
    d = assess.decide(a, winner="har_b", incumbent="har_a", sanity=[])
    assert b_vs_a["p_a_better"] > 0.05 and d.chosen == "har_a"
    assert any("kept har_a" in r for r in d.reasons)
    # a significantly better winner replaces a weak incumbent
    d = assess.decide(a, winner="har_a", incumbent="ewma", sanity=[])
    assert d.chosen == "har_a" and d.promote
    # failed sanity checks block promotion and say why
    d = assess.decide(a, winner="har_a", incumbent=None, sanity=["non-finite coefficients"])
    assert not d.promote and "sanity: non-finite coefficients" in d.reasons


def test_no_promotion_without_beating_ewma(world: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    wide, ds = world
    worse = wide.assign(har_a=wide["ewma"] * 1.5)        # a HAR that is worse than the baseline
    a = assess.assess(worse, ds, ["ewma", "har_a"])
    d = assess.decide(a, winner="har_a", incumbent=None, sanity=[])
    assert not d.promote and any("needs p <" in r for r in d.reasons)


def test_report_html(world: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    wide, ds = world
    a = assess.assess(wide, ds, ["ewma", "har_a", "har_b"])
    d = assess.decide(a, winner="har_a", incumbent=None, sanity=[])
    page = assess.report_html(a, d, {"data_end": "2024-12-31"})
    assert page.startswith("<!doctype html>") and "promoted to @champion" in page
    for name in ("har_a", "ewma", "QLIKE by year", "Where the loss comes from", "&lt; 1e-4"):
        assert name in page
    assert assess.fmt_p(0.0) == "< 1e-4" and assess.fmt_p(0.0312) == "0.031" and assess.fmt_p(float("nan")) == "n/a"
