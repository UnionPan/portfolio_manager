"""Reading a kept version of the data (core.bq: Versions) and recording it on every MLflow run
(vol_pipeline.tracking), offline: the GCS listing and BigQuery are faked."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

from vol_pipeline import tracking

from core import bq

KEPT = {"bars_1d": ["2026-10-09T110301Z", "2026-10-10T110254Z", "2026-10-12T110512Z", "2026-10-12T153000Z"],
        "universe": ["2026-10-09T203001Z"],
        "dividends": []}


@pytest.fixture
def fake_bq(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict]]:
    sent: list[tuple[str, dict]] = []
    monkeypatch.setattr(bq, "project", lambda: "proj")
    monkeypatch.setattr(bq, "versions", lambda table: KEPT[table])

    def query(sql: str, params: dict | None = None) -> pd.DataFrame:
        sent.append((sql, dict(params or {})))
        if "ex_date" in sql:
            return pd.DataFrame({"symbol": ["AAA"], "ex_date": ["2026-06-20"], "amount": [0.5]})
        if "history_start FROM" in sql:
            return pd.DataFrame({"symbol": ["AAA"], "name": ["A"], "sector": ["S"], "asset_class": ["stock"],
                                 "history_start": [None]})
        return pd.DataFrame({"symbol": ["AAA"], "date": ["2026-10-09"], "open": [1.0], "high": [1.0],
                             "low": [1.0], "close": [1.0], "volume": [1]})

    monkeypatch.setattr(bq, "query", query)
    return sent


def test_as_of_picks_the_newest_version_kept_on_or_before(fake_bq) -> None:
    assert bq.resolve("bars_1d").version == "2026-10-12T153000Z"                  # newest
    assert bq.resolve("bars_1d", "2026-10-11").version == "2026-10-10T110254Z"    # a day: any time that day
    assert bq.resolve("bars_1d", "2026-10-12").version == "2026-10-12T153000Z"
    assert bq.resolve("bars_1d", "2026-10-12T110512Z").version == "2026-10-12T110512Z"  # an exact version
    with pytest.raises(bq.BigQueryError, match="no version of bars_1d was kept on or before 2026-10-01"):
        bq.resolve("bars_1d", "2026-10-01")
    live = bq.resolve("dividends")                                                # none kept yet
    assert live.version == "live" and live.uri == "gs://proj-mirror/dividends/"


def test_reads_query_one_version_and_say_which(fake_bq) -> None:
    df = bq.daily_bars(as_of="2026-10-11")
    sql, params = fake_bq[-1]
    assert "bars_1d_versions` WHERE version = @v_bars_1d" in sql and "universe_versions` WHERE version = @v_universe" in sql
    assert params["v_bars_1d"] == "2026-10-10T110254Z" and params["v_universe"] == "2026-10-09T203001Z"
    assert {t: v.version for t, v in df.attrs["data_versions"].items()} == {
        "bars_1d": "2026-10-10T110254Z", "universe": "2026-10-09T203001Z"}

    bq.dividends()                      # nothing kept yet: the live table, labeled as such
    sql, params = fake_bq[-1]
    assert "`{project}.pm_lake.dividends`" in sql and not any(k.startswith("v_") for k in params)


def test_append_only_tables_are_read_up_to_the_as_of_day(fake_bq) -> None:
    df = bq.quotes(start="2026-10-01", as_of="2026-10-11")
    sql, params = fake_bq[-1]
    assert "dt <= @day" in sql and params == {"day": "2026-10-11", "start": "2026-10-01"}
    assert df.attrs["data_versions"]["quotes"].version == "dt<=2026-10-11"


def test_every_run_is_tagged_with_the_data_it_read(fake_bq, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracking, "_DATA_VERSIONS", {})
    tracking.record_data(bq.daily_bars(as_of="2026-10-11"))
    tracking.record_data({"quotes": bq.DataVersion("quotes", "dt<=2026-10-11", "gs://proj-mirror/quotes/")})
    tags = tracking.context_tags()
    assert tags["data.bars_1d"] == "2026-10-10T110254Z"
    assert tags["data.universe"] == "2026-10-09T203001Z"
    assert tags["data.quotes"] == "dt<=2026-10-11"
    # and the tag is all a re-run needs: it resolves to the same version
    assert bq.resolve("bars_1d", tags["data.bars_1d"]).version == tags["data.bars_1d"]
