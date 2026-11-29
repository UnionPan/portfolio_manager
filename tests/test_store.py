"""Tests for core.store (lake retrieval) and core.volatility (RV features).

Data is written with the pipeline's own writer (pm_pipeline.lake) into a moto
S3 bucket, so these also pin the writer/reader contract.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from pm_pipeline import lake  # noqa: E402

from core import store, volatility  # noqa: E402

BUCKET = "pm-store-test"


def _bar_rows(symbol: str, day: date, closes: list[float], open_: float) -> list[dict]:
    start = datetime(day.year, day.month, day.day, 13, 30, tzinfo=UTC)
    now = datetime(2026, 9, 26, tzinfo=UTC)
    rows = []
    prev = open_
    for i, c in enumerate(closes):
        rows.append({"symbol": symbol, "ts": start + timedelta(minutes=i), "open": prev,
                     "high": max(prev, c), "low": min(prev, c), "close": c, "volume": 10,
                     "session": "reg", "asset_class": "stock", "source": "test",
                     "ingested_at": now})
        prev = c
    return rows


@pytest.fixture
def lake_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x",
                 "AWS_DEFAULT_REGION": "us-east-1"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with moto.mock_aws():
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket=BUCKET)
        lk = lake.Lake(BUCKET, s3)
        d1, d2 = date(2026, 9, 24), date(2026, 9, 25)
        lk.put("bars_1m/dt=2026-09-24/bars.parquet", lake.to_table(
            _bar_rows("AAA", d1, [100, 101, 102], 100) + _bar_rows("BBB", d1, [50, 50], 50),
            lake.BARS_SCHEMA))
        lk.put("bars_1m/dt=2026-09-25/bars.parquet", lake.to_table(
            _bar_rows("AAA", d2, [103, 104], 103), lake.BARS_SCHEMA))
        snap = datetime(2026, 9, 25, 15, 0, tzinfo=UTC)
        lk.put("quotes/dt=2026-09-25/1100.parquet", lake.to_table([{
            "snapshot_ts": snap, "symbol": "AAA", "bid": 99.9, "ask": 100.1,
            "last_trade_price": 100.0, "last_trade_ts": snap, "bid_ts": snap, "ask_ts": snap,
            "previous_close": 99.0, "previous_close_date": d1, "state": "active",
            "source": "test"}], lake.QUOTES_SCHEMA))
        # CPI for March: first published 2.0 on Apr 10, revised to 2.1 on May 12
        mk = lambda d, v, s, e: {"series_id": "CPI", "date": d, "value": v,  # noqa: E731
                                 "realtime_start": s, "realtime_end": e, "ingested_at": snap}
        lk.put("macro_daily/CPI.parquet", lake.to_table([
            mk(date(2026, 3, 1), 2.0, date(2026, 4, 10), date(2026, 5, 11)),
            mk(date(2026, 3, 1), 2.1, date(2026, 5, 12), date(9999, 12, 31)),
            mk(date(2026, 4, 1), 2.3, date(2026, 5, 12), date(9999, 12, 31)),
        ], lake.MACRO_SCHEMA))
        lk.put(lake.DAILY_FILE, lake.to_table([
            {"symbol": "AAA", "date": d, "open": 1.0, "high": 2.0, "low": 0.5, "close": c,
             "volume": 1_000_000, "asset_class": "stock", "adjustment": "split",
             "source": "test", "ingested_at": snap}
            for d, c in [(d1, 101.0), (d2, 103.5)]], lake.DAILY_SCHEMA))
        # AAA Q3 earnings first announced for Oct 20 (tentative), later moved to Oct 22
        er = lambda d, v, est: {"symbol": "AAA", "fiscal_year": 2026, "fiscal_quarter": 3,  # noqa: E731
                                "report_date": d, "timing": "pm", "verified": v,
                                "eps_estimate": est, "eps_actual": None, "source": "calendar",
                                "ingested_at": snap}
        lk.put("earnings/dt=2026-09-24/earnings.parquet",
               lake.to_table([er(date(2026, 10, 20), False, 1.0)], lake.EARNINGS_SCHEMA))
        lk.put("earnings/dt=2026-09-25/earnings.parquet",
               lake.to_table([er(date(2026, 10, 22), True, 1.1)], lake.EARNINGS_SCHEMA))
        lk.put("universe/universe.parquet", lake.to_table([
            {"symbol": "AAA", "name": "Aaa", "asset_class": "stock", "sector": "Tech",
             "reason": "holding", "snapshot_date": d2}], lake.UNIVERSE_SCHEMA))
        cfg = store.LakeConfig(bucket=BUCKET, local_dir=tmp_path / "lake")
        yield {"cfg": cfg, "lake": lk, "s3": s3}


def test_sync_is_incremental_and_mirrors_deletes(lake_env) -> None:
    cfg = lake_env["cfg"]
    first = store.sync(cfg=cfg)
    assert first.loc["bars_1m", "downloaded"] == 2
    assert first["downloaded"].sum() == 8
    again = store.sync(cfg=cfg)
    assert again["downloaded"].sum() == 0
    # the nightly merge replaces snapshot files; the mirror follows
    lake_env["s3"].delete_object(Bucket=BUCKET, Key="quotes/dt=2026-09-25/1100.parquet")
    after = store.sync(["quotes"], cfg=cfg)
    assert after.loc["quotes", "deleted"] == 1
    assert not (cfg.local_dir / "quotes/dt=2026-09-25/1100.parquet").exists()


def test_sync_since_limits_partitions(lake_env) -> None:
    cfg = lake_env["cfg"]
    store.sync(["bars_1m"], since="2026-09-25", cfg=cfg)
    files = sorted(p.parent.name for p in (cfg.local_dir / "bars_1m").rglob("*.parquet"))
    assert files == ["dt=2026-09-25"]


def test_duck_views_and_accessors(lake_env) -> None:
    cfg = lake_env["cfg"]
    store.sync(cfg=cfg)
    con = store.duck(cfg)
    b = store.bars(["aaa"], start="2026-09-25", con=con)
    assert list(b["close"]) == [103, 104]
    assert str(b["dt"].iloc[0])[:10] == "2026-09-25"
    assert str(b["ts"].dt.tz) == "UTC"
    assert len(store.bars(con=con)) == 7
    q = store.quotes("AAA", con=con)
    assert q["spread_bps"].iloc[0] == pytest.approx(20.0)
    assert store.universe(con=con)["sector"].tolist() == ["Tech"]


def test_daily_bars_and_point_in_time_earnings(lake_env) -> None:
    cfg = lake_env["cfg"]
    store.sync(["bars_1d", "earnings"], cfg=cfg)
    con = store.duck(cfg)
    d = store.daily_bars("AAA", start="2026-09-25", con=con)
    assert d["close"].tolist() == [103.5] and d["volume"].tolist() == [1_000_000]
    latest = store.earnings("AAA", con=con)
    assert str(latest["report_date"].iloc[0])[:10] == "2026-10-22" and bool(latest["verified"].iloc[0])
    then = store.earnings("AAA", as_of="2026-09-24", con=con)
    assert str(then["report_date"].iloc[0])[:10] == "2026-10-20"  # what was known that day
    assert len(then) == len(latest) == 1


def test_macro_point_in_time(lake_env) -> None:
    cfg = lake_env["cfg"]
    store.sync(["macro_daily"], cfg=cfg)
    con = store.duck(cfg)
    latest = store.macro("CPI", con=con)
    assert latest.loc["2026-03-01", "CPI"] == 2.1 and latest.loc["2026-04-01", "CPI"] == 2.3
    known_apr20 = store.macro("CPI", as_of="2026-04-20", con=con)
    assert known_apr20["CPI"].tolist() == [2.0]  # first print only; April not out yet
    assert store.macro("CPI", as_of="2026-01-01", con=con).empty


def test_local_queries_need_no_aws(lake_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """An expired AWS login must not break queries over the local mirror."""
    store.sync(["bars_1m"], cfg=lake_env["cfg"])
    monkeypatch.setenv("PM_LAKE_DIR", str(lake_env["cfg"].local_dir))

    def no_aws(*a, **k):
        raise AssertionError("local query touched AWS")

    monkeypatch.setattr(store, "_stack_outputs", no_aws)
    store.config.cache_clear()
    monkeypatch.delenv("PM_LAKE_BUCKET", raising=False)
    assert len(store.bars("AAA")) == 5
    assert store.last_updated() is not None
    store.config.cache_clear()


def test_missing_table_has_clear_error(tmp_path: Path) -> None:
    cfg = store.LakeConfig(bucket="unused", local_dir=tmp_path / "empty")
    with pytest.raises(store.LakeError, match="sync"):
        store.bars(con=store.duck(cfg))


def test_frame_from_csv_types() -> None:
    body = (b'"symbol","n","px","ok","d","ts"\n'
            b'"AAA","3","1.5","true","2026-09-25","2026-09-25 13:30:00.000"\n'
            b'"BBB",,,"false",,\n')
    cols = [{"Name": "symbol", "Type": "varchar"}, {"Name": "n", "Type": "bigint"},
            {"Name": "px", "Type": "double"}, {"Name": "ok", "Type": "boolean"},
            {"Name": "d", "Type": "date"}, {"Name": "ts", "Type": "timestamp(3)"}]
    df = store._frame_from_csv(body, cols)
    assert df["n"].dtype == "Int64" and pd.isna(df["n"].iloc[1])
    assert df["px"].iloc[0] == 1.5 and df["ok"].tolist() == [True, False]
    assert str(df["ts"].dt.tz) == "UTC"


class FakeAthena:
    def __init__(self, state="SUCCEEDED", statement="DML"):
        self.state, self.statement = state, statement

    def start_query_execution(self, **kw):
        assert kw["WorkGroup"] == "pm" and kw["QueryExecutionContext"]["Database"] == "pm_lake"
        return {"QueryExecutionId": "q1"}

    def get_query_execution(self, QueryExecutionId):  # noqa: N803
        return {"QueryExecution": {
            "Status": {"State": self.state, "StateChangeReason": "SYNTAX_ERROR: line 1"},
            "StatementType": self.statement,
            "ResultConfiguration": {"OutputLocation": "s3://results/q1.csv"},
            "Statistics": {"DataScannedInBytes": 2_000_000, "EngineExecutionTimeInMillis": 800},
        }}

    def get_query_results(self, QueryExecutionId, MaxResults=None):  # noqa: N803
        return {"ResultSet": {"ResultSetMetadata": {"ColumnInfo": [
            {"Name": "symbol", "Type": "varchar"}, {"Name": "n", "Type": "bigint"}]}}}


class FakeSession:
    def __init__(self, athena):
        self.athena = athena

    def client(self, name):
        if name == "athena":
            return self.athena

        class S3:
            def get_object(self, Bucket, Key):  # noqa: N803
                assert (Bucket, Key) == ("results", "q1.csv")
                import io
                return {"Body": io.BytesIO(b'"symbol","n"\n"AAA","7"\n')}
        return S3()


def test_sql_reads_results_and_reports_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = store.LakeConfig(bucket="b")
    monkeypatch.setattr(store.LakeConfig, "session", lambda self: FakeSession(FakeAthena()))
    df = store.sql("SELECT 1", cfg=cfg)
    assert df.to_dict("records") == [{"symbol": "AAA", "n": 7}]
    assert df.attrs["athena"]["scanned_mb"] == 2.0
    assert df.attrs["athena"]["cost_usd"] == pytest.approx(10e6 / 1e12 * 5)  # 10 MB minimum


def test_sql_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store.LakeConfig, "session",
                        lambda self: FakeSession(FakeAthena(state="FAILED")))
    with pytest.raises(store.AthenaQueryError, match="SYNTAX_ERROR"):
        store.sql("SELEC 1", cfg=store.LakeConfig(bucket="b"))


def test_config_prefers_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    store.config.cache_clear()
    monkeypatch.setenv("PM_LAKE_BUCKET", "env-bucket")
    monkeypatch.setenv("PM_LAKE_DATABASE", "db")
    monkeypatch.setenv("PM_LAKE_WORKGROUP", "wg")
    try:
        cfg = store.config()
        assert (cfg.bucket, cfg.database, cfg.workgroup) == ("env-bucket", "db", "wg")
    finally:
        store.config.cache_clear()
        for k in ("PM_LAKE_BUCKET", "PM_LAKE_DATABASE", "PM_LAKE_WORKGROUP"):
            os.environ.pop(k, None)


# ---------------------------------------------------------------------- #
# core.volatility
# ---------------------------------------------------------------------- #


def _day_bars(symbol: str, day: str, open_: float, closes: list[float]) -> pd.DataFrame:
    start = pd.Timestamp(f"{day} 13:30", tz="UTC")
    return pd.DataFrame({
        "symbol": symbol, "dt": pd.Timestamp(day),
        "ts": [start + pd.Timedelta(minutes=i) for i in range(len(closes))],
        "open": [open_, *closes[:-1]], "close": closes,
    })


def test_realized_variance_matches_hand_computation() -> None:
    # 10 one-minute bars -> two 5-minute returns: 100 -> 110 -> 99
    closes = [101, 102, 103, 104, 110, 108, 107, 105, 100, 99]
    rv = volatility.realized_variance(_day_bars("AAA", "2026-09-24", 100.0, closes))
    expected = np.log(110 / 100) ** 2 + np.log(99 / 110) ** 2
    assert rv.loc[0, "rv"] == pytest.approx(expected)
    assert rv.loc[0, "n_returns"] == 2


def test_overnight_return_and_har_target() -> None:
    bars = pd.concat([
        _day_bars("AAA", f"2026-09-{d:02d}", float(o), [float(o)] * 5)
        for d, o in [(21, 100), (22, 110), (23, 110), (24, 99), (25, 99)]
    ])
    rv = volatility.realized_variance(bars)
    assert rv["rv"].tolist() == [0.0] * 5
    assert rv["overnight_ret"].iloc[1] == pytest.approx(np.log(110 / 100))
    ds = volatility.har_dataset(rv, horizon=3, week=2, month=3)
    # day 1's target = variance of days 2..4 = the two gaps squared
    expected = np.log(110 / 100) ** 2 + np.log(99 / 110) ** 2
    assert ds.loc[0, "target"] == pytest.approx(expected)
    assert ds["target"].isna().tolist() == [False, False, True, True, True]
    assert ds["var_m"].isna().tolist() == [True, True, False, False, False]
    no_gap = volatility.har_dataset(rv, horizon=3, include_overnight=False)
    assert no_gap.loc[0, "target"] == 0.0


def test_overnight_return_across_a_split_comes_from_adjusted_daily_bars() -> None:
    # an 8-for-1 split overnight: raw minute prices drop from 800 to 101, the adjusted
    # daily bars show the true gap, 100 -> 101 (+1%)
    bars = pd.concat([_day_bars("AAA", "2026-11-19", 800.0, [800.0] * 5),
                      _day_bars("AAA", "2026-11-20", 101.0, [101.0] * 5)])
    daily = pd.DataFrame({"symbol": "AAA", "date": pd.to_datetime(["2026-11-19", "2026-11-20"]),
                          "open": [100.0, 101.0], "high": [100.0, 101.0], "low": [100.0, 101.0],
                          "close": [100.0, 101.0], "volume": [1e6, 1e6]})
    raw = volatility.realized_variance(bars)
    assert raw["overnight_ret"].iloc[1] == pytest.approx(np.log(101 / 800))
    fixed = volatility.realized_variance(bars, daily=daily)
    assert fixed["overnight_ret"].iloc[1] == pytest.approx(np.log(101 / 100))
    assert fixed["rv"].tolist() == [0.0, 0.0]
