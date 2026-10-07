"""Tests for core.volmonitor: forecast vs realized views for the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import volmodels as vm
from core import volmonitor as mon


def _bars(symbols: list[str], n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for i, s in enumerate(symbols):
        sd = 0.01 * (i + 1)
        close = 100 * np.exp(np.cumsum(rng.normal(0, sd, n)))
        open_ = np.r_[100.0, close[:-1]]
        frames.append(pd.DataFrame({
            "symbol": s, "date": pd.bdate_range("2026-06-01", periods=n), "open": open_,
            "high": np.maximum(open_, close) * 1.004, "low": np.minimum(open_, close) * 0.996,
            "close": close, "volume": 1000}))
    return pd.concat(frames, ignore_index=True)


def _published(real: pd.DataFrame, day: pd.Timestamp, variant: str, scale: float) -> pd.DataFrame:
    r = real[real["date"] == day]
    var = (r["realized_1m"] / 100) ** 2 / vm.TRADING_DAYS * mon.HORIZON * scale
    return pd.DataFrame({"symbol": r["symbol"].to_numpy(), "as_of": day, "forecast_var": var.to_numpy(),
                         "variant": variant, "created_at": pd.Timestamp("2026-09-01", tz="UTC")})


@pytest.fixture
def world() -> dict:
    daily = _bars(["AAA", "BBB"])
    real = mon.realized(daily)
    days = sorted(real["date"].unique())
    pub = pd.concat([_published(real, d, v, s) for d in days[-6:]
                     for v, s in (("har_shrunk", 1.0), ("ewma", 1.2))], ignore_index=True)
    bt = real.dropna(subset=["realized_next", "realized_1m"]).assign(
        target_var=lambda d: (d["realized_next"] / 100) ** 2 * mon.HORIZON / vm.TRADING_DAYS)
    backtest = pd.concat([bt.assign(model=m, forecast_var=bt["target_var"] * f)
                          for m, f in (("har_shrunk", 1.0), ("ewma", 2.0))], ignore_index=True)
    universe = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC", "VIX"], "name": ["A Co", "B Co", "C Co", "VIX"],
                             "sector": ["Semis", "Semis", "Software", "Index"],
                             "asset_class": ["stock", "stock", "stock", "index"]})
    return {"daily": daily, "real": real, "pub": pub, "backtest": backtest, "universe": universe, "days": days}


def test_realized_matches_the_model_definition(world: dict) -> None:
    ds = vm.har_features(vm.daily_variance(world["daily"]), mon.HORIZON)
    row = ds.dropna(subset=["target", "var_m"]).iloc[5]
    got = world["real"].set_index(["symbol", "date"]).loc[(row["symbol"], row["date"])]
    assert got["realized_1d"] == pytest.approx(100 * np.sqrt(row["var_d"] * 252))
    assert got["realized_next"] == pytest.approx(100 * np.sqrt(row["target"] * 252 / 3))
    # the last HORIZON sessions have no realized "next" yet
    assert world["real"].groupby("symbol")["realized_next"].apply(lambda s: s.tail(3).isna().all()).all()


def test_scores_rank_the_perfect_model_first(world: dict) -> None:
    scores = mon.model_scores(world["backtest"])
    assert scores.loc["", "har_shrunk"] == pytest.approx(0.0)
    assert scores.loc["", "ewma"] > 0
    assert set(scores.index) == {"", "AAA", "BBB"}


def test_universe_table(world: dict) -> None:
    scores = mon.model_scores(world["backtest"])
    tab = mon.universe_table(world["universe"], world["real"], world["pub"], scores,
                             {"AAA": 0.25, "CASH": 0.1}).set_index("symbol")
    assert mon.champion_variant(world["pub"]) == "har_shrunk"
    assert tab.loc["AAA", "weight"] == 0.25 and np.isnan(tab.loc["BBB", "weight"])
    assert tab.loc["AAA", "ewma"] == pytest.approx(tab.loc["AAA", "forecast"] * np.sqrt(1.2))
    assert tab.loc["AAA", "as_of"] == world["days"][-1]
    assert tab.loc["AAA", "vs_1m"] == pytest.approx(0.0)   # forecast = trailing month here
    assert np.isnan(tab.loc["CCC", "forecast"])            # in the universe, no data yet
    assert "VIX" not in tab.index                          # indexes are not tradable
    assert tab.loc["AAA", "qlike"] == pytest.approx(0.0)


def test_ticker_series_and_live_scores(world: dict) -> None:
    s = mon.ticker_series("AAA", world["real"], world["backtest"], world["pub"]).set_index("date")
    assert {"realized_1d", "realized_next", "backtest:har_shrunk", "backtest:ewma",
            "published:har_shrunk", "published:ewma"} <= set(s.columns)
    known = s.dropna(subset=["backtest:har_shrunk"])
    assert np.allclose(known["backtest:har_shrunk"], known["realized_next"])
    assert s["published:har_shrunk"].notna().sum() == 6


def test_select_by_horizon_and_lag() -> None:
    df = pd.DataFrame({"horizon": [3, 3, 5, 3], "lag": [1, None, 1, 0], "x": [1, 2, 3, 4]})
    assert mon.select(df, 3, 1)["x"].tolist() == [1]
    assert mon.select(df, 3, 0)["x"].tolist() == [2, 4]       # a missing lag means the old convention
    assert mon.select_lag(df, 1)["x"].tolist() == [1, 3]
    assert mon.select(pd.DataFrame(), 3, 1).empty


def test_live_summary() -> None:
    days = pd.bdate_range("2026-09-01", periods=25)
    scores = pd.concat([pd.DataFrame({"symbol": s, "as_of": days, "variant": v, "qlike": q})
                        for s in ("AAA", "BBB") for v, q in (("har_shrunk", 0.3), ("ewma", 0.4))])
    scores.loc[(scores["variant"] == "ewma") & (scores["as_of"] < days[5]), "qlike"] = 2.0
    live = mon.live_summary(scores)
    assert live["by_variant"]["har_shrunk"] == {"qlike": pytest.approx(0.3), "n": 50, "sessions": 25,
                                                "qlike_window": pytest.approx(0.3), "sessions_window": 20}
    assert live["by_variant"]["ewma"]["qlike"] > live["by_variant"]["ewma"]["qlike_window"] == pytest.approx(0.4)
    assert len(live["daily"]) == 25 and live["daily"][0] == {"as_of": "2026-09-01", "ewma": 2.0, "har_shrunk": 0.3}
    assert mon.live_summary(scores.iloc[:0]) == {"by_variant": {}, "daily": [], "window": 20}


def test_records_are_json_ready() -> None:
    df = pd.DataFrame({"date": [pd.Timestamp("2026-10-02"), pd.NaT], "x": [1.234567, np.nan],
                       "n": np.array([1, 2], dtype=np.int64), "d": [pd.Timestamp("2026-10-02").date(), None]})
    assert mon.records(df) == [{"date": "2026-10-02", "x": 1.2346, "n": 1, "d": "2026-10-02"},
                               {"date": None, "x": None, "n": 2, "d": None}]
