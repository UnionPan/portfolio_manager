"""Tests for core.volmodels on synthetic data with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import volmodels as vm


def _bars(symbol: str, closes: list[float], start: str = "2024-01-02") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(closes))
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]  # open at the previous close: no overnight gap
    return pd.DataFrame({"symbol": symbol, "date": dates, "open": o,
                         "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c})


def test_garman_klass_and_overnight() -> None:
    df = pd.DataFrame({"symbol": "A", "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                       "open": [100.0, 102.0], "high": [110.0, 104.0], "low": [95.0, 101.0],
                       "close": [105.0, 103.0]})
    v = vm.daily_variance(df).set_index("date")
    hl, co = np.log(110 / 95), np.log(105 / 100)
    assert v.loc["2024-01-02", "gk"] == pytest.approx(0.5 * hl ** 2 - vm.GK_K * co ** 2)
    on = np.log(102 / 105)
    assert v.loc["2024-01-03", "overnight_ret"] == pytest.approx(on)
    assert v.loc["2024-01-03", "var"] == pytest.approx(v.loc["2024-01-03", "gk"] + on ** 2)


def test_bad_prices_are_dropped() -> None:
    df = _bars("A", [10, 11, 12])
    df.loc[1, "low"] = 0.0
    assert len(vm.daily_variance(df)) == 2


def test_unmeasurable_days_are_nan() -> None:
    df = _bars("A", list(np.linspace(10, 12, 120)))
    df["volume"] = 1_000
    df.loc[10:14, "volume"] = 0                        # suspended: flat, no trades
    df.loc[10:14, ["open", "high", "low", "close"]] = 11.0
    df = df[~df.index.isin(range(10, 14))]             # ...plus a week with no bars
    df.loc[60, "high"] = 1e6                           # a bad tick
    df.loc[90, "open"] = df.loc[90, "low"] * 0.9       # IPO-style open below the low
    v = vm.daily_variance(df).set_index("date")["var"]
    dates = _bars("A", [1.0] * 120)["date"]
    assert np.isnan(v.iloc[0])                         # no previous close
    assert dates[14] not in v.index                    # zero volume dropped
    assert np.isnan(v[dates[15]])                      # first day after the halt
    assert np.isnan(v[dates[60]]) and np.isnan(v[dates[90]])
    assert v.notna().sum() == len(v) - 4
    # no window touches an unknown day
    ds = vm.har_features(v.reset_index().assign(symbol="A"), horizon=3)
    complete = ds.dropna(subset=[*vm.FEATURES, "target"])
    assert len(complete) > 0
    for bad in (dates[15], dates[60], dates[90]):
        i = int(np.searchsorted(ds["date"], bad))
        assert not complete.index.isin(range(i - 3, i + 22)).any()


def test_trim_history_drops_bars_before_history_start() -> None:
    df = pd.concat([_bars("SPAC", [10.0] * 10), _bars("OLD", [5.0] * 10)], ignore_index=True)
    starts = {"SPAC": pd.Timestamp("2024-01-09"), "OLD": None}
    out = vm.trim_history(df, starts)
    assert out[out.symbol == "SPAC"]["date"].min() == pd.Timestamp("2024-01-09")
    assert len(out[out.symbol == "OLD"]) == 10
    assert vm.trim_history(df, None) is df


def test_har_features_lag_skips_the_execution_session() -> None:
    v = pd.DataFrame({"symbol": "A", "date": pd.bdate_range("2024-01-02", periods=30),
                      "var": np.arange(1, 31, dtype=float)})
    ds = vm.har_features(v, horizon=3, lag=1)
    assert ds.loc[0, "target"] == 3 + 4 + 5        # sessions t+2 .. t+4
    assert ds["target"].isna().sum() == 4 and ds.attrs["lag"] == 1


def test_har_features_target_is_next_h_days() -> None:
    v = pd.DataFrame({"symbol": "A", "date": pd.bdate_range("2024-01-02", periods=30),
                      "var": np.arange(1, 31, dtype=float)})
    ds = vm.har_features(v, horizon=3)
    assert ds.loc[0, "target"] == 2 + 3 + 4
    assert ds["target"].isna().sum() == 3            # last 3 days have no full window
    assert ds.loc[21, "var_m"] == pytest.approx(np.mean(np.arange(1, 23)))
    assert ds.attrs["horizon"] == 3


def _simulate_har(symbol: str, beta: tuple[float, ...], n: int, seed: int) -> pd.DataFrame:
    """Daily variances whose 3-day-ahead total follows a log-HAR exactly (plus noise)."""
    rng = np.random.default_rng(seed)
    lv = list(np.log(np.full(30, 4e-4)) + rng.normal(0, 0.1, 30))
    for _ in range(n):
        d, w, m = np.exp(lv[-1]), np.mean(np.exp(lv[-5:])), np.mean(np.exp(lv[-22:]))
        mean3 = beta[0] + beta[1] * np.log(d) + beta[2] * np.log(w) + beta[3] * np.log(m)
        lv.append(mean3 - np.log(3) + rng.normal(0, 0.25))
    v = np.exp(np.array(lv[30:]))
    return pd.DataFrame({"symbol": symbol, "date": pd.bdate_range("2012-01-02", periods=n), "var": v})


def test_har_recovers_dynamics_and_beats_ewma() -> None:
    true = (-1.0, 0.3, 0.3, 0.25)
    v = pd.concat([_simulate_har(s, true, 2500, i) for i, s in enumerate(["A", "B"])])
    ds = vm.har_features(v, horizon=3)
    fit = vm.fit_har(ds, {"A": "Tech", "B": "Tech"}, pooling="stock")
    assert set(fit.coefs["method"]) == {"stock"}
    persistence = fit.coefs[["b_d", "b_w", "b_m"]].sum(axis=1)
    assert persistence.between(0.5, 1.0).all()         # persistent, mean-reverting
    har = vm.walk_forward(ds, lambda tr: vm.fit_har(tr, pooling="stock"), start="2017-01-02")
    ewma = vm.walk_forward(ds, None, start="2017-01-02")
    assert vm.qlike(har["target"], har["forecast"]) < vm.qlike(ewma["target"], ewma["forecast"])


def test_pooling_and_fallbacks() -> None:
    long = _simulate_har("LONG", (-1.0, 0.3, 0.3, 0.25), 1500, 1)
    short = _simulate_har("NEW", (-1.0, 0.3, 0.3, 0.25), 100, 2)   # recent IPO
    ds = vm.har_features(pd.concat([long, short]), horizon=3)
    sectors = {"LONG": "Semis", "NEW": "Semis"}
    shrunk = vm.fit_har(ds, sectors, pooling="shrunk").coefs.set_index("symbol")
    stock = vm.fit_har(ds, sectors, pooling="stock").coefs.set_index("symbol")
    sector = vm.fit_har(ds, sectors, pooling="sector").coefs.set_index("symbol")
    assert shrunk.loc["NEW", "method"] == "fallback-sector"
    assert shrunk.loc["LONG", "method"] == "shrunk"
    # the shrunk coefficient lies between the stock's own and its sector's
    lo, hi = sorted([stock.loc["LONG", "b_d"], sector.loc["LONG", "b_d"]])
    assert lo - 1e-12 <= shrunk.loc["LONG", "b_d"] <= hi + 1e-12
    # the new listing borrows the sector's smearing factor, not one estimated from ~70 rows
    assert shrunk.loc["NEW", "smear"] == pytest.approx(sector.loc["LONG", "smear"], rel=0.05)
    with pytest.raises(ValueError):
        vm.fit_har(ds, pooling="nope")


def test_walk_forward_never_trains_on_overlapping_labels() -> None:
    v = _simulate_har("A", (-1.0, 0.3, 0.3, 0.25), 400, 3)
    ds = vm.har_features(v, horizon=3)
    dates = np.sort(ds["date"].unique())
    seen = []

    def spy(train: pd.DataFrame) -> vm.HarFit:
        seen.append(train["date"].max())
        return vm.fit_har(train, pooling="stock", min_obs=50)

    preds = vm.walk_forward(ds, spy, start=dates[300], step=20)
    for cutoff, test_start in zip(seen, preds.groupby((preds["date"].diff() > pd.Timedelta(days=5)).cumsum())["date"].min(), strict=False):
        gap = np.searchsorted(dates, np.datetime64(test_start)) - np.searchsorted(dates, np.datetime64(cutoff))
        assert gap >= 4   # horizon (3) + 1 session between last label and the test block


def test_walk_forward_purge_accounts_for_the_lag() -> None:
    v = _simulate_har("A", (-1.0, 0.3, 0.3, 0.25), 400, 4)
    ds = vm.har_features(v, horizon=5, lag=1)
    dates = np.sort(ds["date"].unique())
    seen = []

    def spy(train: pd.DataFrame) -> vm.HarFit:
        seen.append(train["date"].max())
        return vm.fit_har(train, pooling="stock", min_obs=50)

    vm.walk_forward(ds, spy, start=dates[300], step=20)
    gap = np.searchsorted(dates, dates[300]) - np.searchsorted(dates, np.datetime64(seen[0]))
    assert gap >= 5 + 1 + 1        # the last training target (t+2 .. t+6) ends before the test block


def test_qlike_and_ewma() -> None:
    y = np.array([1e-4, 2e-4, 3e-4])
    assert vm.qlike(y, y) == pytest.approx(0.0)
    assert vm.qlike(y, y * 2) > 0 and vm.qlike(y, y / 2) > vm.qlike(y, y * 2)  # under-forecasting costs more
    ds = vm.har_features(pd.DataFrame({"symbol": "A", "date": pd.bdate_range("2024-01-02", periods=3),
                                       "var": [1.0, 2.0, 4.0]}), horizon=3)
    f = vm.ewma_forecast(ds, lam=0.5)
    assert f.tolist() == pytest.approx([3 * 1.0, 3 * 1.5, 3 * 2.75])
    # 20% annual vol = 0.04 / 252 per day; over 3 days that is 3 * 0.04 / 252
    assert vm.annualized_vol(3 * 0.04 / 252, 3) == pytest.approx(0.2)


# ---- one model for every horizon ----------------------------------------- #


def _two_names() -> tuple[pd.DataFrame, dict[str, str]]:
    v = pd.concat([_simulate_har("A", (-1.0, 0.3, 0.3, 0.25), 900, 5),
                   _simulate_har("B", (-0.8, 0.2, 0.4, 0.3), 900, 6),
                   _simulate_har("NEW", (-1.0, 0.3, 0.3, 0.25), 120, 7)])
    return v, {"A": "Tech", "B": "Tech", "NEW": "Tech"}


@pytest.mark.parametrize("pooling", ["stock", "shrunk", "sector"])
def test_stacked_fit_equals_one_fit_per_horizon(pooling: str) -> None:
    v, sectors = _two_names()
    fit = vm.fit_har(vm.har_panel(v, (1, 3, 10), lag=1), sectors, pooling=pooling)
    assert fit.horizons == [1, 3, 10]
    for h in (1, 3, 10):
        alone = vm.fit_har(vm.har_features(v, h, lag=1), sectors, pooling=pooling).coefs
        pd.testing.assert_frame_equal(fit.at(h).coefs, alone)


def test_stacked_walk_forward_equals_one_per_horizon() -> None:
    """Purging each row by its own target window: every horizon trains on exactly
    the rows it would alone, so the stacked backtest is the per-horizon backtests."""
    v, sectors = _two_names()
    panel = vm.har_panel(v, (1, 5), lag=1)
    for fit in (lambda tr: vm.fit_har(tr, sectors, pooling="shrunk"), None):
        stacked = vm.walk_forward(panel, fit, start="2014-06-02", step=21)
        for h in (1, 5):
            alone = vm.walk_forward(vm.har_features(v, h, lag=1), fit, start="2014-06-02", step=21)
            got = stacked[stacked["horizon"] == h].drop(columns="horizon").reset_index(drop=True)
            pd.testing.assert_frame_equal(got, alone.reset_index(drop=True), check_dtype=False)


def test_stacked_purge_is_per_row() -> None:
    v, _ = _two_names()
    panel = vm.har_panel(v[v["symbol"] == "A"], (1, 10))
    dates = np.sort(panel["date"].unique())
    seen = []

    def spy(train: pd.DataFrame) -> vm.HarFit:
        seen.append(train.groupby("horizon")["date"].max())
        return vm.fit_har(train, pooling="stock", min_obs=50)

    vm.walk_forward(panel, spy, start=dates[600], step=50)
    last = seen[0]
    gap = {h: 600 - int(np.searchsorted(dates, np.datetime64(last[h]))) for h in (1, 10)}
    assert gap == {1: 2, 10: 11}     # each horizon's last label ends the session before the test block


def test_in_between_horizons_interpolate_in_log_horizon() -> None:
    v, sectors = _two_names()
    fit = vm.fit_har(vm.har_panel(v, (3, 10)), sectors, pooling="stock")
    lo, hi, mid = fit.at(3).coefs, fit.at(10).coefs, fit.at(5).coefs
    w = (np.log(5) - np.log(3)) / (np.log(10) - np.log(3))
    assert mid["b0"].to_numpy() == pytest.approx((1 - w) * lo["b0"] + w * hi["b0"])
    assert mid["method"].str.endswith("(interpolated 3..10)").all()
    f3, f5, f10 = (vm.forecast_latest(fit, _bars("A", list(np.linspace(10, 12, 40))).assign(symbol="A"), h)
                   ["forecast_var"].iloc[0] for h in (3, 5, 10))
    assert f3 < f5 < f10                                 # more sessions, more total variance
    with pytest.raises(ValueError, match="outside the trained range"):
        fit.at(21)


def test_ewma_on_a_panel_scales_each_row_by_its_horizon() -> None:
    v = pd.DataFrame({"symbol": "A", "date": pd.bdate_range("2024-01-02", periods=3), "var": [1.0, 2.0, 4.0]})
    panel = vm.har_panel(v, (1, 3))
    f = vm.ewma_forecast(panel, lam=0.5)
    assert f[panel["horizon"] == 1].tolist() == pytest.approx([1.0, 1.5, 2.75])
    assert f[panel["horizon"] == 3].tolist() == pytest.approx([3.0, 4.5, 8.25])


def test_a_sector_too_small_to_fit_borrows_the_all_stocks_fit() -> None:
    """A one-name sector of a recent listing (FactSet's sectors have them): 60 rows can't fit a
    regression or a smearing factor, so both come from all stocks."""
    v = pd.concat([_simulate_har("OLD", (-1.0, 0.3, 0.3, 0.25), 1500, 8),
                   _simulate_har("NEW", (-1.0, 0.3, 0.3, 0.25), 90, 9)])
    ds = vm.har_features(v, horizon=3)
    fit = vm.fit_har(ds, {"OLD": "Tech", "NEW": "Chemicals"}, pooling="sector").coefs.set_index("symbol")
    everyone = vm.fit_har(ds, {}, pooling="sector").coefs.set_index("symbol")   # one group: all stocks
    assert fit.loc["NEW", "b_d"] == pytest.approx(everyone.loc["NEW", "b_d"])
    assert fit.loc["NEW", "smear"] == pytest.approx(everyone.loc["NEW", "smear"])   # the all-stocks factor
