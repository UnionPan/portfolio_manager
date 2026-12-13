"""core.options chain, screen and research: Robinhood parsing through a fake tool caller, the
live screen on a synthetic chain, open positions, and the research run end to end."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from core.options import backtest as bt
from core.options import chain as ch
from core.options import forecast as fc
from core.options import pricing as px
from core.options import research as rs
from core.options import screen as sc
from core.options import smile as sm
from core.options import strategies as st

NOW = dt.datetime(2019, 12, 31, 18, 0, tzinfo=dt.UTC)


# ---- chain: Robinhood's read tools, faked ------------------------------------------------ #

class FakeRobinhood:
    """Canned answers to the read tools fetch_chain and option_positions call."""

    def __init__(self, *, default_account: bool = True) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.default_account = default_account

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        if name == "get_option_chains":
            return {"data": {"chains": [
                {"symbol": "SPYW", "id": "other", "expiration_dates": []},
                {"symbol": "SPY", "id": "c1", "expiration_dates": [
                    "2020-01-03", "2020-01-24", "2020-01-31", "2020-02-21", "2020-06-19"]}]}}
        if name == "get_equity_quotes":
            return {"data": {"results": [{"quote": {"last_trade_price": "300.00",
                                                    "venue_last_trade_time": "2019-12-31T20:59:59Z"}}]}}
        if name == "get_option_instruments" and "chain_id" in arguments:
            e = arguments["expiration_dates"]
            pages = {None: ([(f"{e}-p290", "290", "put"), (f"{e}-c310", "310", "call")], "page2"),
                     "page2": ([(f"{e}-p280", "280", "put"), (f"{e}-c900", "900", "call")], None)}
            rows, nxt = pages[arguments.get("cursor")]
            return {"data": {"instruments": [{"id": i, "strike_price": k, "type": t, "expiration_date": e}
                                             for i, k, t in rows], "next": nxt}}
        if name == "get_option_instruments":
            return {"data": {"instruments": [{"id": "o1", "strike_price": "180.0000", "type": "put"}]}}
        if name == "get_option_quotes":
            return {"data": {"results": [{"quote": {
                "instrument_id": i, "bid_price": "1.00", "ask_price": "1.10", "mark_price": "1.05",
                "implied_volatility": None if i.endswith("p280") else "0.21", "delta": "-0.2", "gamma": "0.01",
                "theta": "-0.05", "vega": "0.2", "open_interest": "10", "volume": "",
                "updated_at": "2019-12-31T20:59:00Z"}} for i in arguments["instrument_ids"]]}}
        if name == "get_accounts":
            return {"data": {"accounts": [{"account_number": "TEST0001", "is_default": False},
                                          {"account_number": "TEST0002", "is_default": self.default_account}]}}
        if name == "get_option_positions":
            return {"data": {"positions": [{"option_id": "o1", "quantity": "2.0000", "type": "short",
                                            "trade_value_multiplier": "100.0000", "average_price": "-250.0000",
                                            "chain_symbol": "QQQ", "expiration_date": "2020-03-20",
                                            "opened_at": "2019-11-01T15:00:00Z"}]}}
        raise AssertionError(f"unexpected tool {name}")


def test_expirations_pick_the_listed_dates_nearest_a_month_out() -> None:
    listed = ["2020-01-03", "2020-01-24", "2020-01-31", "2020-02-21", "2020-06-19"]
    assert ch.expirations(listed, dt.date(2019, 12, 31)) == ["2020-01-31", "2020-01-24"]
    assert ch.expirations(listed, dt.date(2019, 12, 31), n=3)[-1] == "2020-02-21"
    assert ch.expirations(["2020-01-03"], dt.date(2019, 12, 31)) == []


def test_fetch_chain_reads_every_page_and_drops_far_strikes() -> None:
    rh = FakeRobinhood()
    chain = ch.fetch_chain(rh, "spy", now=NOW)
    assert list(chain.columns) == ch.COLUMNS
    assert sorted(chain["expiration"].unique()) == ["2020-01-24", "2020-01-31"]
    assert sorted(chain["strike"].unique()) == [280.0, 290.0, 310.0]          # 900 is beyond the band
    assert set(chain["kind"]) == {px.PUT, px.CALL} and (chain["spot"] == 300.0).all()
    assert chain.loc[chain["strike"] == 280, "iv"].isna().all() and chain["volume"].isna().all()
    assert chain["fetched_at"].iloc[0] == NOW.isoformat()
    tools = {name for name, _ in rh.calls}
    assert tools <= {"get_option_chains", "get_equity_quotes", "get_option_instruments", "get_option_quotes"}


def test_fetch_chain_names_a_missing_chain() -> None:
    with pytest.raises(ch.NoChainError, match="no options on NVDA"):
        ch.fetch_chain(FakeRobinhood(), "NVDA", now=NOW)


def test_fetch_chain_at_chosen_expiries_reuses_the_listing() -> None:
    rh = FakeRobinhood()
    listed = ch.listing(rh, "SPY")
    chain = ch.fetch_chain(rh, "SPY", now=NOW, expiries=["2020-06-19"], listed=listed)
    assert chain["expiration"].unique().tolist() == ["2020-06-19"]
    assert [name for name, _ in rh.calls].count("get_option_chains") == 1
    with pytest.raises(ch.NoChainError, match="no 2020-02-07 expiry"):
        ch.fetch_chain(rh, "SPY", now=NOW, expiries=["2020-02-07"], listed=listed)


def test_option_positions_read_the_default_account() -> None:
    rh = FakeRobinhood()
    held = ch.option_positions(rh)
    asked = [a for name, a in rh.calls if name == "get_option_positions"]
    assert asked[0]["account_number"] == "TEST0002"
    row = held.iloc[0]
    assert (row["symbol"], row["strike"], row["kind"], row["quantity"]) == ("QQQ", 180.0, px.PUT, -2.0)
    assert row["average_price"] == pytest.approx(2.5) and row["mark"] == pytest.approx(1.05)
    assert ch.option_positions(FakeRobinhood(default_account=False)).empty


def test_saved_snapshots_round_trip(tmp_path, chain_on) -> None:
    chain = chain_on("SPY", 300.0, sm.Smile(0.2), expirations=("2020-01-31",), step=10.0)
    path = ch.save(chain, tmp_path)
    assert path == tmp_path / "SPY" / "2019-12-31.parquet"
    pd.testing.assert_frame_equal(ch.latest("spy", tmp_path), chain)
    assert ch.saved_symbols(tmp_path) == ["SPY"] and ch.latest("QQQ", tmp_path) is None
    assert ch.saved_symbols(tmp_path / "nothing") == []


def test_a_snapshot_is_named_for_its_new_york_day(tmp_path, chain_on) -> None:
    """A Sunday-evening fetch (00:47 UTC on Monday) is Sunday's snapshot, not Monday's."""
    chain = chain_on("SPY", 300.0, sm.Smile(0.2), expirations=("2026-12-24",), step=10.0)
    chain["fetched_at"] = "2026-11-30T00:47:00+00:00"
    assert ch.save(chain, tmp_path).name == "2026-11-29.parquet"
    assert ch.snapshot_day(chain) == "2026-11-29"


def test_a_later_fetch_the_same_day_merges_into_the_snapshot(tmp_path, chain_on) -> None:
    smile = sm.Smile(0.2)
    ch.save(chain_on("SPY", 300.0, smile, expirations=("2020-01-24", "2020-01-31"), step=10.0), tmp_path)
    later = chain_on("SPY", 300.0, sm.Smile(0.25), expirations=("2020-01-31", "2020-03-20"), step=10.0)
    saved = ch.latest("SPY", ch.save(later, tmp_path).parents[1])
    assert sorted(saved["expiration"].unique()) == ["2020-01-24", "2020-01-31", "2020-03-20"]
    jan31 = saved[saved["expiration"] == "2020-01-31"]
    assert len(jan31) == len(later[later["expiration"] == "2020-01-31"])        # replaced, not duplicated
    assert jan31["iv"].mean() > 0.22                                              # the later quotes


# ---- screen ---------------------------------------------------------------------------- #

def _ctx(symbol: str = "SPY", close: float = 300.0, vol: float = 0.2, cusum: float = 0.0) -> sc.Context:
    return sc.Context(symbol, pd.Timestamp("2019-12-31"), close, "har_iv", vol ** 2 * fc.HORIZON / 252,
                      vol ** 2 / 252, norm.ppf(fc.LEVELS), cusum, vol)


def test_variance_is_the_forecast_then_the_long_run_level() -> None:
    ctx = sc.Context("X", pd.Timestamp("2020-01-02"), 100.0, "har", 0.021, 0.002, np.zeros(3), 0.0, None)
    assert ctx.variance(7) == pytest.approx(0.007)
    assert ctx.variance(30) == pytest.approx(0.021 + 9 * 0.002)
    assert sc.sessions_between(dt.date(2019, 12, 31), dt.date(2020, 1, 31)) == 23   # weekdays, holidays kept


def test_screen_builds_every_strategy_from_listed_strikes(chain_on) -> None:
    chain = chain_on("SPY", 300.0, sm.Smile(0.2, -0.3, 0.03))
    out = sc.screen(chain, _ctx(), rate=0.02, dividend=0.0)
    assert (out["expiration"], out["days"], out["sessions"]) == ("2020-01-31", 31, 23)
    assert out["quoted_at"].startswith("2019-12-31T13:00")
    assert out["atm_iv"] == pytest.approx(0.2, rel=1e-3)
    assert out["forecast_vol"] == pytest.approx(0.2)               # 21 forecast sessions + 2 long-run, both 20%
    rows = {r["name"]: r for r in out["strategies"]}
    assert set(rows) == set(st.LIBRARY)
    assert {n for n, r in rows.items() if r["credit"]} == {n for n, s in st.LIBRARY.items() if s.collects_premium}
    ic = rows["iron_condor"]
    k = [leg["strike"] for leg in ic["legs"]]
    assert [leg["side"] for leg in ic["legs"]] == ["buy", "sell", "sell", "buy"] and k == sorted(k)
    assert ic["max_loss"] + ic["premium"] == pytest.approx(100 * max(k[1] - k[0], k[3] - k[2]))
    assert ic["return_on_capital"] == pytest.approx(ic["premium"] / ic["capital"])
    assert rows["long_straddle"]["return_on_capital"] is None and rows["long_straddle"]["max_profit"] == np.inf
    assert rows["short_strangle"]["vega"] < 0 < rows["long_straddle"]["vega"]
    assert rows["short_strangle"]["theta"] > 0 > rows["long_straddle"]["theta"]
    for r in rows.values():
        assert 0 < r["pop"] < 1 and len(r["pnl"]) == len(out["prices"]) == 61 and not r["paused"]
    assert sum(out["density"]) > 0.98
    assert len(out["smile"]["fit_strike"]) == 80 and min(out["smile"]["strike"]) < out["forward"] < max(out["smile"]["strike"])
    assert ic["outlook"] == "range" and ic["capital_basis"] == "max_loss"
    lo, hi = ic["profit_zones"][0]
    assert len(ic["profit_zones"]) == 1 and (lo, hi) == pytest.approx(tuple(ic["breakevens"]))
    assert rows["put_credit_spread"]["profit_zones"][0][1] == np.inf               # above its breakeven


def test_screen_at_a_chosen_expiry(chain_on) -> None:
    chain = chain_on("SPY", 300.0, sm.Smile(0.2), expirations=("2020-01-31", "2020-03-20"), step=5.0)
    out = sc.screen(chain, _ctx(), rate=0.02, dividend=0.0, expiration="2020-03-20")
    assert (out["expiration"], out["days"]) == ("2020-03-20", 80)
    assert all(r["legs"] for r in out["strategies"])
    with pytest.raises(ValueError, match="no quotes for a 2020-02-21 expiry"):
        sc.screen(chain, _ctx(), rate=0.02, dividend=0.0, expiration="2020-02-21")
    assert sc.default_expiry(["2019-12-31", "2020-01-24", "2020-01-31"], dt.date(2019, 12, 31)) == "2020-01-31"
    assert sc.default_expiry(["2019-12-31"], dt.date(2019, 12, 31)) is None


def test_the_shock_alarm_pauses_only_the_premium_sellers(chain_on) -> None:
    chain = chain_on("SPY", 300.0, sm.Smile(0.2, -0.3, 0.03), step=2.0)
    out = sc.screen(chain, _ctx(cusum=fc.SHOCK + 1), rate=0.02, dividend=0.0)
    assert out["alarm"] and all(r["paused"] == r["credit"] for r in out["strategies"])
    assert any(r["paused"] for r in out["strategies"]) and not all(r["paused"] for r in out["strategies"])


def test_a_leg_without_a_listed_strike_near_its_delta_drops_the_strategy(chain_on) -> None:
    chain = chain_on("SPY", 300.0, sm.Smile(0.2), step=5.0)
    narrow = chain[chain["strike"].between(285, 315)]                 # no 5- or 10-delta wings
    F = float(px.forward(300.0, 31 / 365, 0.02, 0.0))
    month = narrow[narrow["expiration"] == "2020-01-31"]
    assert sc.pick_strikes(st.LIBRARY["iron_condor"], month, F) is None
    assert sc.pick_strikes(st.LIBRARY["short_straddle"], month, F).tolist() == [300.0, 300.0]
    names = {r["name"] for r in sc.screen(narrow, _ctx(), rate=0.02, dividend=0.0)["strategies"]}
    assert "iron_condor" not in names and "short_straddle" in names


def test_a_spread_whose_legs_share_a_strike_is_no_position() -> None:
    # two listed strikes: the one nearest the forward (100) is also the 10-delta one
    quotes = pd.DataFrame({"kind": [px.PUT, px.PUT, px.CALL, px.CALL], "strike": [80.0, 130.0, 80.0, 130.0],
                           "delta": [-0.10, -0.95, 0.90, 0.10], "mark": [1.0, 30.0, 20.0, 1.0]})
    assert sc.pick_strikes(st.LIBRARY["iron_butterfly"], quotes, 100.0) is None
    assert sc.pick_strikes(st.LIBRARY["long_strangle"], quotes, 100.0) is None   # no 25-delta strikes


def test_positions_carry_pnl_greeks_and_the_odds_of_finishing_in_the_money() -> None:
    held = pd.DataFrame([
        {"symbol": "QQQ", "expiration": "2020-03-20", "strike": 180.0, "kind": px.PUT, "quantity": -2.0,
         "multiplier": 100.0, "average_price": 2.5, "mark": 3.0, "iv": 0.25, "delta": -0.3},
        {"symbol": "QQQ", "expiration": "2020-03-20", "strike": 100.0, "kind": px.CALL, "quantity": 1.0,
         "multiplier": 100.0, "average_price": 90.0, "mark": 101.0, "iv": 0.3, "delta": 1.0},
        {"symbol": "ZZZ", "expiration": "2020-03-20", "strike": 10.0, "kind": px.CALL, "quantity": 1.0,
         "multiplier": 100.0, "average_price": 1.0, "mark": 1.0, "iv": 0.5, "delta": 0.5}])
    put, call, unknown = sc.positions(held, {"QQQ": _ctx("QQQ", 200.0, cusum=5.0)}, rate=0.02, today=dt.date(2019, 12, 31))
    assert (put["pnl"], put["delta"], put["assignment"], put["days"]) == (-100.0, 60.0, 36000.0, 80)
    assert 0.05 < put["p_itm"] < 0.4 and put["alarm"] is True and put["kind"] == "put"
    assert call["p_itm"] == 1.0 and call["assignment"] is None and call["pnl"] == pytest.approx(1100.0)
    assert unknown["p_itm"] is None and unknown["alarm"] is None and unknown["spot"] is None


def test_context_from_daily_bars(options_market) -> None:
    daily, implied = options_market
    spy = sc.context(daily, implied, "spy")
    assert (spy.symbol, spy.model, spy.date) == ("SPY", "har_iv", pd.Timestamp("2019-12-31"))
    assert spy.iv_index == pytest.approx(implied["VIXCLS"].iloc[-1] / 100)
    assert spy.zq.shape == fc.LEVELS.shape and abs(spy.zq.mean()) < 0.05 and spy.forecast_var > 0
    abc = sc.context(daily, implied, "ABC")
    assert abc.model == "har" and abc.iv_index is None
    champ = sc.context(daily, implied, "ABC", forecast_var=0.01, model="champion")
    assert (champ.model, champ.forecast_var) == ("champion", 0.01)
    young = daily[daily["date"] >= "2019-03-01"]
    with pytest.raises(ValueError, match="ABC"):
        sc.context(young, implied, "ABC")


# ---- research -------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def research(options_market) -> dict[str, Any]:
    daily, implied = options_market
    cal = bt.Calibration(sm.Smile(0.18, -0.28, 0.01), 0.85, 0.0, 0.01, "2019-12-31")
    return rs.compute(daily, implied, {"SPY": cal, "QQQ": cal})


def test_research_is_plain_json(research) -> None:
    json.dumps(research, allow_nan=False)
    assert research["symbols"] == ["SPY", "QQQ"] and research["data_date"] == "2019-12-31"
    assert set(research["detector"]["symbols"]) == {"SPY", "QQQ"}               # not ABC, uncalibrated
    assert [w["window"] for w in research["detector"]["windows"]] == list(fc.STRESS_WINDOWS)


def test_research_scores_both_forecasts(research) -> None:
    models = {m["name"]: m for m in research["forecast"]["models"]}
    assert list(models) == list(fc.MODELS)
    assert models["har_iv"]["qlike"] < models["har"]["qlike"] and models["har"]["dm_p"] is None
    assert models["har"]["windows"]["2020 Covid crash"] is None                 # outside the sample
    assert research["forecast"]["errors"]["n"] > 1000


def test_research_gates_only_the_premium_sellers(research) -> None:
    rows = {s["name"]: s for s in research["strategies"]}
    assert list(rows) == list(st.LIBRARY)
    for name, s in rows.items():
        assert s["gated_by_shock"] == st.LIBRARY[name].collects_premium
        assert (s["gap"] is None) == (not s["gated_by_shock"])
        if not s["gated_by_shock"]:
            assert s["gated"] == s["static"]
        assert s["trades"] > 150 and 0 < s["pop_forecast"] < 1 and s["worst_trade"] <= s["tail_5"]
    gated = rows["short_strangle"]
    assert gated["gated"]["ann_vol"] < gated["static"]["ann_vol"]               # fewer trades on


def test_research_curves_line_up_with_their_dates(research) -> None:
    curves = research["curves"]
    dates = pd.to_datetime(curves["dates"])
    assert dates.is_monotonic_increasing and dates[0] >= pd.Timestamp(rs.START)
    assert set(curves["series"]) == set(st.LIBRARY) | {f"{n}:gated" for n in st.LIBRARY}
    assert all(len(v) == len(dates) for v in curves["series"].values())


def test_detector_timing_in_the_synthetic_shock(research) -> None:
    v = next(w for w in research["detector"]["windows"] if w["window"] == "2018 Volmageddon")
    assert v["SPY"]["first_alarm"] is not None and v["SPY"]["sessions_after_start"] < 20
    later = next(w for w in research["detector"]["windows"] if w["window"] == "2026 chip crash")
    assert later["SPY"]["first_alarm"] is None


def test_detector_falls_run_from_the_highest_close_before_them() -> None:
    """A rally inside the window lifts the peak: the fall at the alarm and at the low run from that new high."""
    dates = pd.bdate_range("2026-08-03", "2026-11-27")
    close = pd.Series(100.0, index=dates)
    close[(dates >= "2026-10-01") & (dates < "2026-10-15")] = np.linspace(100, 120, 10)
    close[dates >= "2026-10-15"] = np.linspace(120, 102, (dates >= "2026-10-15").sum())
    cusum = np.where(dates >= "2026-11-02", fc.SHOCK + 1, 0.0)
    panel = pd.DataFrame({"symbol": "QQQ", "date": dates, "close": close.to_numpy()})
    shock = pd.DataFrame({"symbol": "QQQ", "date": dates, "cusum": cusum})
    crash = next(w for w in rs.detector_timing(shock, panel)["windows"] if w["window"] == "2026 chip crash")["QQQ"]
    at_alarm = close["2026-11-02"]
    assert crash["first_alarm"] == "2026-11-02"
    assert crash["drawdown_at_alarm"] == pytest.approx(at_alarm / 120 - 1)      # was at_alarm / 100 - 1 > 0
    assert crash["max_drawdown"] == pytest.approx(102 / 120 - 1)


def test_gate_summary_spans_the_gated_strategies() -> None:
    row = lambda name, gated, s0, s1, d0, d1: {"name": name, "gated_by_shock": gated,  # noqa: E731
                                              "static": {"sharpe": s0, "dd_vol": d0}, "gated": {"sharpe": s1, "dd_vol": d1}}
    research = {"symbols": ["SPY", "QQQ"], "strategies": [row("a", True, 0.1, 0.4, -2.0, -1.0),
                                                          row("b", True, 0.5, 0.4, -4.0, -3.0),
                                                          row("c", False, 0.0, 0.0, -9.0, -9.0)]}
    g = rs.gate_summary(research)
    assert g == {"symbols": ["SPY", "QQQ"], "strategies": 2, "sharpe_gain": pytest.approx([-0.1, 0.3]),
                 "drawdown_cut": pytest.approx([0.25, 0.5])}
    assert rs.gate_summary({"symbols": [], "strategies": [row("c", False, 0, 0, -1, -1)]}) is None


def test_clean_makes_json_safe_values() -> None:
    out = rs.clean({"a": np.float64("nan"), "b": [np.inf, np.int64(3)], "c": (1.5, -np.inf), "d": np.bool_(True)})
    assert out == {"a": None, "b": [None, 3], "c": [1.5, None], "d": True}
    json.dumps(out, allow_nan=False)
