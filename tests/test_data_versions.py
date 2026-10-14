"""Reading the lake as it was (core.bq: Versions) and recording it on every MLflow run
(vol_pipeline.tracking), offline: the GCS listing and BigQuery are faked."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from vol_pipeline import tracking

from core import bq

# when each kept copy was replaced by a rewrite that changed past rows
REPLACED = {"bars_1d": ["2026-10-09T110301Z", "2026-10-12T110512Z"], "universe": [], "dividends": []}


@pytest.fixture
def fake_bq(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict]]:
    sent: list[tuple[str, dict]] = []
    monkeypatch.setattr(bq, "project", lambda: "proj")
    monkeypatch.setattr(bq, "history", lambda table: REPLACED[table])

    def query(sql: str, params: dict | None = None) -> pd.DataFrame:
        sent.append((sql, dict(params or {})))
        if ".fundamentals`" in sql:
            return pd.DataFrame({"symbol": ["AAA"], "taxonomy": ["us-gaap"], "concept": ["Revenues"], "unit": ["USD"],
                                 "period_start": ["2026-04-01"], "period_end": ["2026-06-30"], "value": [1.0],
                                 "fiscal_year": [2026], "fiscal_period": ["Q2"], "form": ["10-Q"],
                                 "filed": ["2026-08-01"], "accession": ["a"]})
        if ".insider_trades`" in sql:
            return pd.DataFrame({"symbol": ["AAA"], "accession": ["a"], "line": [1], "filing_date": ["2026-10-13"],
                                 "transaction_date": ["2026-10-09"], "transaction_code": ["P"]})
        if "ex_date" in sql:
            return pd.DataFrame({"symbol": ["AAA"], "ex_date": ["2026-06-20"], "amount": [0.5]})
        if "history_start FROM" in sql:
            return pd.DataFrame({"symbol": ["AAA"], "name": ["A"], "sector": ["S"], "industry": ["I"],
                                 "asset_class": ["stock"], "history_start": [None]})
        return pd.DataFrame({"symbol": ["AAA", "AAA"], "date": ["2026-10-08", "2026-10-09"], "open": [1.0, 1.0],
                             "high": [1.0, 1.0], "low": [1.0, 1.0], "close": [1.0, 1.0], "volume": [1, 1]})

    monkeypatch.setattr(bq, "query", query)
    return sent


def test_as_of_reads_the_copy_that_was_live_then(fake_bq) -> None:
    assert bq.resolve("bars_1d").version == "live"                                     # no as_of: live
    assert bq.resolve("bars_1d", "2026-10-08T200000Z").version == "2026-10-09T110301Z"  # replaced since
    assert bq.resolve("bars_1d", "2026-10-10").version == "2026-10-12T110512Z"         # a day means its end
    assert bq.resolve("bars_1d", "2026-10-12T120000Z").version == "live"               # nothing changed since
    copy = bq.resolve("bars_1d", "2026-10-08")
    assert copy.uri == "gs://proj-mirror/history/bars_1d/replaced=2026-10-09T110301Z/"


def test_reads_say_what_they_read(fake_bq) -> None:
    df = bq.daily_bars(as_of="2026-10-10", end="2026-10-09")
    sql, params = fake_bq[-1]
    assert "bars_1d_history` WHERE replaced = @v_bars_1d" in sql and params["v_bars_1d"] == "2026-10-12T110512Z"
    assert "pm_lake.universe`" in sql and "v_universe" not in params                  # never changed: live
    assert "b.date <= @end" in sql and str(params["end"]) == "2026-10-09"
    read = df.attrs["data_versions"]
    assert read["bars_1d"].version == "2026-10-12T110512Z" and read["bars_1d"].last == "2026-10-09"
    assert read["bars_1d"].read_at.endswith("Z")

    q = bq.quotes(start="2026-10-01", as_of="2026-10-11")
    sql, params = fake_bq[-1]
    assert "dt <= @day" in sql and params == {"day": "2026-10-11", "start": "2026-10-01"}
    assert q.attrs["data_versions"]["quotes"].version == "dt<=2026-10-11"


def test_every_run_is_tagged_with_what_it_read(fake_bq, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracking, "_DATA_VERSIONS", {})
    tracking.record_data(bq.daily_bars())
    tags = tracking.context_tags()
    assert tags["data.bars_1d"] == "live" and tags["data.universe"] == "live"
    assert tags["data.end"] == "2026-10-09" and tags["data.read_at"].endswith("Z")
    # the tags are all a re-run needs: the copy live at that time, through the same last bar
    again = bq.daily_bars(as_of=tags["data.read_at"], end=tags["data.end"]).attrs["data_versions"]["bars_1d"]
    assert again.version == "live" and again.last == "2026-10-09"


def test_filing_tables_read_what_was_public_by_as_of(fake_bq) -> None:
    f = bq.fundamentals(["Revenues", "Assets"], as_of="2026-10-11")
    sql, params = fake_bq[-1]
    assert "filed <= @day" in sql and "concept IN UNNEST(@concepts)" in sql
    assert str(params["day"]) == "2026-10-11" and params["concepts"] == ["Revenues", "Assets"]
    assert f.attrs["data_versions"]["fundamentals"].version == "filed<=2026-10-11"
    assert f["filed"].dtype == "datetime64[ns]"
    t = bq.insider_trades(as_of="2026-10-14")
    sql, params = fake_bq[-1]
    assert "filing_date <= @day" in sql and t.attrs["data_versions"]["insider_trades"].version == "filed<=2026-10-14"


def test_dates_outside_pandas_range_read_as_missing() -> None:
    import datetime

    df = bq._dates(pd.DataFrame({"d": [datetime.date(2026, 10, 9), datetime.date(25, 7, 25), None]}), "d")
    assert df["d"].dtype == "datetime64[ns]" and df["d"].isna().tolist() == [False, True, True]


def test_universe_reads_snapshots_from_before_the_industry_column(fake_bq, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bq, "query", lambda sql, params=None: pd.DataFrame(
        {"symbol": ["AAA"], "name": ["A"], "asset_class": ["stock"], "sector": ["S"], "reason": ["x"],
         "snapshot_date": ["2026-10-01"], "history_start": [None]}))
    u = bq.universe()
    assert list(u.columns) == ["symbol", "name", "sector", "industry", "theme", "asset_class", "history_start"]
    assert u["industry"].isna().all() and u["theme"].isna().all()
