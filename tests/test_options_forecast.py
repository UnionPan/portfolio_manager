"""core.options forecast and backtest: the walk-forward never sees the future, the detector's
arithmetic, the error quantiles, and the backtest's accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.options import backtest as bt
from core.options import forecast as fc
from core.options import smile as sm
from core.options import strategies as st


@pytest.fixture(scope="module")
def panel(options_market) -> pd.DataFrame:
    daily, implied = options_market
    return fc.build_panel(daily, implied)


# ---- forecast -------------------------------------------------------------------------- #

def test_panel_has_implied_vol_only_for_indexed_symbols(panel, options_market) -> None:
    _, implied = options_market
    spy = panel[panel["symbol"] == "SPY"].set_index("date")
    assert spy["iv"].iloc[-1] == pytest.approx(implied["VIXCLS"].iloc[-1] / 100)
    assert spy["iv_var"].iloc[-1] == pytest.approx(spy["iv"].iloc[-1] ** 2 * 21 / 252)
    assert spy["rate"].iloc[-1] == pytest.approx(0.02)
    assert panel.loc[panel["symbol"] == "ABC", "iv"].isna().all()
    assert panel.attrs["horizon"] == fc.HORIZON


def test_walk_forward_never_uses_the_future(options_market) -> None:
    daily, implied = options_market
    cut = pd.Timestamp("2018-06-01")
    later = daily["date"] >= cut
    wild = daily.copy()
    wild.loc[later, ["open", "high", "low", "close"]] *= np.exp(np.cumsum(np.where(later, 0.05, 0.0)))[later.to_numpy()][:, None]
    a = fc.walk_forward(fc.build_panel(daily, implied), "har_iv", "2017-03-01")
    b = fc.walk_forward(fc.build_panel(wild, implied), "har_iv", "2017-03-01")
    before = a["date"] < cut
    assert before.sum() > 500
    pd.testing.assert_series_equal(a.loc[before, "forecast"], b.loc[before, "forecast"])
    assert not np.allclose(a.loc[~before, "forecast"], b.loc[~before, "forecast"])


def test_walk_forward_starts_once_a_year_of_targets_is_known(panel) -> None:
    preds = fc.walk_forward(panel, "har", "2016-01-01")
    first = preds.groupby("symbol")["date"].min()
    assert (first > pd.Timestamp("2017-01-01")).all() and set(first.index) == {"ABC", "QQQ", "SPY"}
    assert (preds["forecast"] > 0).all()


def test_implied_vol_improves_the_forecast_when_it_carries_news(panel) -> None:
    indexed = panel[panel["symbol"].isin(["SPY", "QQQ"])]
    preds = {m: fc.walk_forward(indexed, m, "2017-03-01") for m in fc.MODELS}
    s = fc.scores(preds, indexed)
    assert s.loc["har_iv", "qlike"] < s.loc["har", "qlike"]
    assert 0 < s.loc["har_iv", "dm_p"] < 0.5 and np.isnan(s.loc["har", "dm_p"])
    assert not np.isnan(s.loc["har", "2018 Volmageddon"]) and np.isnan(s.loc["har", "2020 Covid crash"])


def test_errors_are_returns_in_units_of_the_forecast_vol(panel) -> None:
    spy = panel[panel["symbol"] == "SPY"].reset_index(drop=True)
    preds = spy[["symbol", "date"]].iloc[[300]].assign(forecast=0.0025)
    z = fc.errors(spy, preds)
    expected = np.log(spy["close"].iloc[300 + fc.HORIZON] / spy["close"].iloc[300]) / 0.05
    assert z["z"].iloc[0] == pytest.approx(expected)
    assert z["known"].iloc[0] == spy["date"].iloc[300 + fc.HORIZON]


def test_quantiles_use_only_errors_known_before_the_date() -> None:
    days = pd.bdate_range("2020-01-01", periods=5)
    z = pd.DataFrame({"known": days, "z": [1.0, 2.0, 3.0, 4.0, 5.0]})
    q = fc.quantiles(z, days[[2, 3]], min_obs=3)
    assert np.isnan(q[0]).all()                                     # two known before the third day
    assert q[1] == pytest.approx(np.quantile([-1.0, 0.0, 1.0], fc.LEVELS))   # 1, 2, 3 recentred


def test_cusum_by_hand() -> None:
    out = fc.cusum(np.array([0.0, 1.0, 0.0, 1.0, 3.0, 0.5]), k=0.5, window=4, min_obs=4)
    assert np.isnan(out[:4]).all()
    # day 5: past mean 0.5, sd 0.5, z = 5 -> 4.5; day 6: past 1, 0, 1, 3, z = -0.688 -> 3.312
    assert out[4] == pytest.approx(4.5)
    assert out[5] == pytest.approx(4.5 + (0.5 - 1.25) / np.std([1.0, 0.0, 1.0, 3.0]) - 0.5)


def test_cusum_skips_missing_surprises() -> None:
    s = np.r_[np.zeros(60) + np.tile([0.0, 1.0], 30), np.nan, 3.0]
    out = fc.cusum(s)
    assert out[60] == 0.0 and out[61] > 0


def test_the_detector_fires_in_the_vol_shock_and_rests_before_it(panel) -> None:
    shock = fc.shock(panel)
    spy = shock[shock["symbol"] == "SPY"].set_index("date")["cusum"]
    assert spy["2018-02-01":"2018-03-15"].max() >= fc.SHOCK
    first = spy[spy >= fc.SHOCK].loc["2018-01-01":].index[0]
    assert first <= pd.Timestamp("2018-02-20")                     # within three weeks of the shock
    assert (spy["2016-06-01":"2017-12-31"] >= fc.SHOCK).mean() < 0.2


def test_latest_forecast_needs_a_year_of_history(panel) -> None:
    assert set(fc.latest(panel, "har")["symbol"]) == {"ABC", "QQQ", "SPY"}
    assert set(fc.latest(panel, "har_iv")["symbol"]) == {"QQQ", "SPY"}
    young = panel[panel["date"] < "2016-12-01"]
    assert fc.latest(young, "har").empty


def test_episodes_label_the_stress_windows() -> None:
    labels = fc.episodes(pd.Series(pd.to_datetime(["2018-02-05", "2019-06-03", "2026-11-02"])))
    assert labels.tolist() == ["2018 Volmageddon", None, "2026 chip crash"]


# ---- backtest -------------------------------------------------------------------------- #

def test_book_daily_puts_each_increment_on_its_session() -> None:
    dates = pd.bdate_range("2020-01-01", periods=40)
    path = np.cumsum(np.full(bt.HORIZON + 1, 0.01)) - 0.01                # 0, 0.01, ..., 0.21
    book = bt.Book("X", dates, np.array([0, 5]), pd.DataFrame(), {"s": np.stack([path, 2 * path])})
    daily = book.daily("s", weight=1.0)
    assert daily.sum() == pytest.approx(path[-1] * 3)
    assert daily.iloc[0] == 0.0 and daily.iloc[1] == pytest.approx(0.01) and daily.iloc[6] == pytest.approx(0.03)
    assert daily.iloc[5 + bt.HORIZON + 1:].abs().sum() == 0.0
    half = book.daily(pd.DataFrame({"strategy": ["s", None], "size": [0.5, 1.0]}, index=book.entry_dates), weight=1.0)
    assert half.sum() == pytest.approx(path[-1] * 0.5)


def test_static_plan_skips_disallowed_entries() -> None:
    dates = pd.bdate_range("2020-01-01", periods=40)
    book = bt.Book("X", dates, np.array([0, 5, 10]), pd.DataFrame(), {})
    allow = pd.Series([True, False], index=dates[[0, 5]])           # entry 10 unknown: not allowed
    plan = bt.static(book, "iron_condor", allow)
    assert plan["strategy"].iloc[0] == "iron_condor" and plan["strategy"].iloc[1:].isna().all()
    assert bt.static(book, "iron_condor")["strategy"].tolist() == ["iron_condor"] * 3


def test_stats_by_hand() -> None:
    days = pd.bdate_range("2021-01-01", periods=6)
    s = bt.stats(pd.Series([0.01, -0.02, 0.01, 0.01, -0.01, 0.0], index=days))
    assert s["max_drawdown"] == pytest.approx(-0.02)                   # 0.01 -> -0.01
    assert s["ann_return"] == pytest.approx(0.0)
    assert s["worst_month"] == pytest.approx(0.0)                       # all six in January
    assert s["dd_vol"] == pytest.approx(-0.02 / s["ann_vol"])
    assert np.isnan(s["2020 Covid crash"])


def test_sharpe_gap_detects_a_better_series() -> None:
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2015-01-01", periods=1500)
    b = pd.Series(rng.normal(0, 0.01, 1500), index=days)
    a = b + 0.001
    gap = bt.sharpe_gap(a, b, draws=400)
    assert gap["sharpe_gap"] == pytest.approx(0.1 * np.sqrt(252), rel=0.05) and gap["p_not_better"] < 0.01
    assert bt.sharpe_gap(b, a, draws=400)["p_not_better"] > 0.99


def test_calibrate_recovers_the_shape_and_the_spread_model(chain_on) -> None:
    truth = sm.Smile(0.18, -0.28, 0.02)
    chain = chain_on("SPY", 300.0, truth, step=1.0)
    cal = bt.calibrate(chain, rate=0.02, dividend=0.0)
    assert cal.as_of == "2019-12-31"
    assert (cal.shape.slope, cal.shape.curve) == pytest.approx((-0.28, 0.02), rel=1e-4)
    assert cal.ratio == pytest.approx(0.18 / sm.variance_swap_vol(truth, bt.VIX_TENOR, 0.02, 0.0), rel=1e-3)
    assert cal.half_spread(300.0, 2.0) == pytest.approx(0.01 + 0.01 * 2.0, rel=1e-3)
    assert cal.smile(0.2).atm == pytest.approx(cal.ratio * 0.2)


@pytest.fixture(scope="module")
def book(panel) -> bt.Book:
    cal = bt.Calibration(sm.Smile(0.18, -0.28, 0.01), 0.85, 0.0, 0.01)
    return bt.run(panel, "SPY", cal, start="2018-01-02")


def test_backtest_trades_settle_at_the_intrinsic_value(book, panel) -> None:
    spy = panel[panel["symbol"] == "SPY"].set_index("date")["close"]
    t = book.trades
    assert set(t["strategy"]) == set(st.LIBRARY) and (t["capital"] > 0).all()
    assert t.groupby("strategy")["credit"].all().to_dict() == {n: s.collects_premium for n, s in st.LIBRARY.items()}
    for name in ("iron_condor", "cash_secured_put", "long_straddle"):
        rows = t[t["strategy"] == name]
        payoff = np.array([float(st.payoff(st.LIBRARY[name], np.array(k), spy[e])) for k, e in zip(rows["strikes"], rows["expiry"], strict=True)])
        # the strikes are stored to the cent, so allow a cent of payoff
        settled = (rows["ret"] * rows["capital"] + rows["cost"] + rows["spread"]).to_numpy()
        assert settled == pytest.approx(payoff, abs=0.02)
        assert book.paths[name][:, 0] == pytest.approx(-(rows["spread"] / rows["capital"]).to_numpy())


def test_backtest_entries_are_weekly_and_expire_a_month_later(book) -> None:
    gaps = np.diff(book.entries)
    assert (gaps == bt.EVERY).all() and book.entry_dates[0] >= pd.Timestamp("2018-01-02")
    t = book.trades[book.trades["strategy"] == "iron_condor"]
    sessions = [book.dates.get_loc(x) - book.dates.get_loc(e) for e, x in zip(t["entry"], t["expiry"], strict=True)]
    assert set(sessions) == {bt.HORIZON}
    assert t["exp_pop"].isna().all()                                  # no forecast given: no outlook
