"""The S3 data lake: table layout, Parquet schemas, and read/write helpers.

Layout (one bucket):

    bars_1m/dt=YYYY-MM-DD/bars.parquet        1-minute bars, regular session, raw prices
    quotes/dt=YYYY-MM-DD/HHMM.parquet         bid/ask snapshots, merged nightly
    quotes/dt=YYYY-MM-DD/quotes.parquet         into one file per day
    bars_1d/bars_1d.parquet                   official daily bars since 2016, split-adjusted,
                                                rewritten nightly (so past splits stay applied)
    earnings/dt=YYYY-MM-DD/earnings.parquet   earnings dates as known on that day
    macro_daily/<SERIES_ID>.parquet           FRED series with every vintage
    universe/universe.parquet                 the collection list
    dividends/dividends.parquet               cash dividends since 2016, rewritten nightly
    fundamentals/fundamentals.parquet         every XBRL fact in SEC filings (stocks), one row per
                                                fact and filing; append-only by filing
    insider_trades/insider_trades.parquet     Form 4 open-market and other transactions since 2016,
                                                one row per transaction line; append-only by filing
    short_interest/short_interest.parquet     FINRA short interest per settlement date since 2017,
                                                rewritten nightly (revisions keep a history/ copy)
    analyst_ratings/dt=YYYY-MM-DD/analyst_ratings.parquet
                                              analyst ratings and price targets as shown that day

    history/<table>/replaced=<UTC time>/<table>.parquet
                                              a table rewritten in place (bars_1d, universe,
                                                dividends) as it was just before a rewrite that
                                                changed or removed rows it had; never overwritten
    audit/bars_1d/<replaced>.json             what that bars_1d rewrite changed (pm_pipeline.audit)

`dt` is the US/Eastern trading date (for `earnings` and `analyst_ratings`, the snapshot date).
The filing tables are point-in-time by their `filed` / `filing_date` column: a restated number
arrives as a new filing, and rows already stored are never changed.
Timestamps are UTC, millisecond precision (what Athena reads natively). Writes
of a whole partition or file overwrite it, so every job is safe to re-run. Rows only
ever get added on a normal day, so filtering by date reproduces a past read; history/
keeps the exceptions (splits, corrections, removals), so that stays true.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, date, datetime
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BARS = "bars_1m"
QUOTES = "quotes"
DAILY = "bars_1d"
EARNINGS = "earnings"
DAILY_FILE = "bars_1d/bars_1d.parquet"
MACRO = "macro_daily"
UNIVERSE = "universe"
DIVIDENDS = "dividends"
DIVIDENDS_FILE = "dividends/dividends.parquet"
FUNDAMENTALS = "fundamentals"
FUNDAMENTALS_FILE = "fundamentals/fundamentals.parquet"
INSIDER = "insider_trades"
INSIDER_FILE = "insider_trades/insider_trades.parquet"
SHORT_INTEREST = "short_interest"
SHORT_INTEREST_FILE = "short_interest/short_interest.parquet"
ANALYST = "analyst_ratings"
QUOTES_DAILY_FILE = "quotes.parquet"
HISTORY = "history"
# tables rewritten in place, and the columns that identify a row (the partitioned tables never change)
HISTORY_TABLES = {DAILY: ("symbol", "date"), UNIVERSE: ("symbol",), DIVIDENDS: ("symbol", "ex_date"),
                  SHORT_INTEREST: ("symbol", "settlement_date")}
AUDIT = "audit"
# columns that change on every write without the data changing
VOLATILE_COLUMNS = ("ingested_at", "snapshot_date")

TS = pa.timestamp("ms", tz="UTC")

BARS_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("ts", TS),                  # bar start
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("volume", pa.int64()),      # 0 for indexes
    ("session", pa.string()),
    ("asset_class", pa.string()),
    ("source", pa.string()),
    ("ingested_at", TS),
])

QUOTES_SCHEMA = pa.schema([
    ("snapshot_ts", TS),         # when the collector ran (minute resolution)
    ("symbol", pa.string()),
    ("bid", pa.float64()),
    ("ask", pa.float64()),
    ("last_trade_price", pa.float64()),
    ("last_trade_ts", TS),
    ("bid_ts", TS),
    ("ask_ts", TS),
    ("previous_close", pa.float64()),
    ("previous_close_date", pa.date32()),
    ("state", pa.string()),
    ("source", pa.string()),
    ("observed_at", TS),         # when the quote was fetched; null in files older than this column
])

DAILY_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("date", pa.date32()),       # trading date
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),     # official close (closing auction)
    ("volume", pa.int64()),      # consolidated volume; 0 for indexes
    ("asset_class", pa.string()),
    ("adjustment", pa.string()),  # 'split' for stocks/ETFs, 'none' for indexes
    ("source", pa.string()),
    ("ingested_at", TS),
])

EARNINGS_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("fiscal_year", pa.int32()),
    ("fiscal_quarter", pa.int32()),
    ("report_date", pa.date32()),
    ("timing", pa.string()),         # 'am' (before the open) / 'pm' (after the close)
    ("verified", pa.bool_()),        # False: the date is tentative
    ("eps_estimate", pa.float64()),
    ("eps_actual", pa.float64()),    # null until reported
    ("source", pa.string()),         # 'calendar' or 'history'
    ("ingested_at", TS),
])

MACRO_SCHEMA = pa.schema([
    ("series_id", pa.string()),
    ("date", pa.date32()),            # observation date
    ("value", pa.float64()),          # null where FRED reports "."
    ("realtime_start", pa.date32()),  # first day this value was published
    ("realtime_end", pa.date32()),    # last day it was the current value
    ("ingested_at", TS),
])

UNIVERSE_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("name", pa.string()),
    ("asset_class", pa.string()),
    ("sector", pa.string()),         # FactSet's, as Robinhood reports it
    ("reason", pa.string()),
    ("snapshot_date", pa.date32()),
    ("history_start", pa.date32()),  # first session as today's company (SPACs); null = all history
    ("industry", pa.string()),       # FactSet's; added 2026-10-14, null in older snapshots
    ("theme", pa.string()),          # curated (docs/themes.md); added 2026-10-15, null in older snapshots
])

DIVIDENDS_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("ex_date", pa.date32()),        # first session the stock trades without the dividend
    ("amount", pa.float64()),        # cash per share, on today's share basis (like bars_1d)
    ("source", pa.string()),
    ("ingested_at", TS),
])

FUNDAMENTALS_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("cik", pa.string()),             # SEC company id, 10 digits
    ("taxonomy", pa.string()),        # us-gaap, ifrs-full, dei, srt
    ("concept", pa.string()),         # e.g. Revenues, NetIncomeLoss, Assets
    ("unit", pa.string()),            # USD, shares, USD/shares, pure
    ("period_start", pa.date32()),    # null for balances (instants)
    ("period_end", pa.date32()),
    ("value", pa.float64()),
    ("fiscal_year", pa.int32()),      # of the filing, as the company reports it
    ("fiscal_period", pa.string()),   # FY, Q1, Q2, Q3
    ("form", pa.string()),            # 10-K, 10-Q, 20-F, 10-K/A...
    ("filed", pa.date32()),           # the day the filing became public
    ("accession", pa.string()),       # the filing
    ("frame", pa.string()),           # SEC's calendar frame (e.g. CY2024Q1I) where it assigned one
    ("ingested_at", TS),
])

INSIDER_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("issuer_cik", pa.string()),
    ("accession", pa.string()),
    ("line", pa.int32()),             # transaction's position in the filing, from 1
    ("form", pa.string()),            # 4 or 4/A
    ("filing_date", pa.date32()),     # the day the filing became public
    ("owner_cik", pa.string()),       # the first reporting owner
    ("owner_name", pa.string()),      # every reporting owner, '; '-separated
    ("owner_relationship", pa.string()),  # e.g. 'Director,Officer'
    ("officer_title", pa.string()),
    ("security_title", pa.string()),
    ("transaction_date", pa.date32()),
    ("transaction_code", pa.string()),    # P open-market buy, S sale, A award, M exercise, F tax...
    ("shares", pa.float64()),
    ("price", pa.float64()),
    ("acquired_disposed", pa.string()),   # A or D
    ("shares_after", pa.float64()),
    ("ownership", pa.string()),           # D direct, I indirect
    ("aff10b5one", pa.bool_()),           # under a 10b5-1 plan (reported since 2023); null if unknown
    ("source", pa.string()),              # sec-dataset (quarterly files) or sec-form4 (the filing)
    ("ingested_at", TS),
])

SHORT_INTEREST_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("settlement_date", pa.date32()),     # published about a week later (FINRA schedule)
    ("short_shares", pa.int64()),
    ("previous_short_shares", pa.int64()),
    ("avg_daily_volume", pa.int64()),
    ("days_to_cover", pa.float64()),
    ("change_pct", pa.float64()),
    ("revision_flag", pa.string()),
    ("split_flag", pa.string()),
    ("source", pa.string()),
    ("ingested_at", TS),
])

ANALYST_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("snapshot_date", pa.date32()),
    ("buy", pa.int32()),
    ("hold", pa.int32()),
    ("sell", pa.int32()),
    ("target_high", pa.float64()),
    ("target_low", pa.float64()),
    ("target_mean", pa.float64()),
    ("updated_at", TS),                   # when the provider last updated these numbers
    ("source", pa.string()),
    ("ingested_at", TS),
])

SCHEMAS = {BARS: BARS_SCHEMA, QUOTES: QUOTES_SCHEMA, DAILY: DAILY_SCHEMA,
           EARNINGS: EARNINGS_SCHEMA, MACRO: MACRO_SCHEMA, UNIVERSE: UNIVERSE_SCHEMA,
           DIVIDENDS: DIVIDENDS_SCHEMA, FUNDAMENTALS: FUNDAMENTALS_SCHEMA, INSIDER: INSIDER_SCHEMA,
           SHORT_INTEREST: SHORT_INTEREST_SCHEMA, ANALYST: ANALYST_SCHEMA}


def append_new_filings(prev: pa.Table | None, new: pa.Table) -> tuple[pa.Table, int]:
    """`prev` plus the rows of `new` whose filing (accession) `prev` doesn't have: the filing
    tables only ever grow, so what was known on a day stays as it was. Returns the table and
    how many filings were added."""
    if prev is None:
        return new, len(pc.unique(new["accession"]))
    fresh = pc.invert(pc.is_in(new["accession"], value_set=pc.unique(prev["accession"])))
    added = new.filter(fresh)
    return pa.concat_tables([prev, added]), len(pc.unique(added["accession"]))


def utc_stamp(at: datetime) -> str:
    """A UTC time as a sortable name, e.g. 2026-10-12T110512Z."""
    return at.astimezone(UTC).strftime("%Y-%m-%dT%H%M%SZ")


def history_key(table: str, replaced: str) -> str:
    return f"{HISTORY}/{table}/replaced={replaced}/{table}.parquet"


def existing_rows_changed(prev: pa.Table, new: pa.Table, key: tuple[str, ...]) -> bool:
    """True when `new` changed or removed rows `prev` had; rows only added don't count."""
    old = stable(prev)
    same_keys = new.join(old.select(list(key)), keys=list(key), join_type="inner")
    return same_keys.num_rows != old.num_rows or not stable(same_keys.select(prev.column_names)).equals(old)


def stable(table: pa.Table) -> pa.Table:
    """The table in a canonical form for 'did the data change?': without the columns that change
    on every write, rows sorted (the collectors' batches arrive in varying order)."""
    kept = table.drop_columns([c for c in VOLATILE_COLUMNS if c in table.column_names])
    return kept.sort_by([(c, "ascending") for c in kept.column_names])


def partition_prefix(table: str, day: date) -> str:
    return f"{table}/dt={day.isoformat()}/"


def to_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=schema)


def conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Bring a table written under an older schema up to `schema`: columns
    added since then are filled with nulls, then everything is cast."""
    for f in schema:
        if f.name not in table.column_names:
            table = table.append_column(f.name, pa.nulls(table.num_rows, f.type))
    return table.select(schema.names).cast(schema)


class Lake:
    """Parquet objects in one S3 bucket."""

    def __init__(self, bucket: str, s3_client: Any) -> None:
        self.bucket = bucket
        self.s3 = s3_client

    def put(self, key: str, table: pa.Table) -> int:
        buf = io.BytesIO()
        # snappy: the AWS SDK for pandas layer's pyarrow is built without zstd
        pq.write_table(table, buf, compression="snappy")
        body = buf.getvalue()
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body)
        return len(body)

    def get(self, key: str, columns: list[str] | None = None) -> pa.Table:
        body = self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        return pq.read_table(io.BytesIO(body), columns=columns)

    def exists(self, key: str) -> bool:
        return bool(self.keys(key))

    def keys(self, prefix: str) -> list[str]:
        out: list[str] = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        ):
            out.extend(o["Key"] for o in page.get("Contents", []))
        return sorted(out)

    def delete(self, keys: list[str]) -> None:
        for i in range(0, len(keys), 1000):
            self.s3.delete_objects(
                Bucket=self.bucket,
                Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True},
            )

    def put_json(self, key: str, obj: Any) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=json.dumps(obj, indent=1, default=str).encode(),
                           ContentType="application/json")

    def history_versions(self, table: str) -> list[str]:
        """When each kept copy of `table` was replaced, oldest first."""
        out: list[str] = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=f"{HISTORY}/{table}/replaced=", Delimiter="/"
        ):
            out.extend(p["Prefix"].rstrip("/").split("replaced=")[1] for p in page.get("CommonPrefixes", []))
        return sorted(out)

    def keep_if_changed(self, table: str, prev: pa.Table | None, new: pa.Table, now: datetime) -> str | None:
        """Before `new` replaces `prev`: keep `prev` under history/ if `new` changed or removed rows
        it had. Returns the copy's name (the replacement time), or None when only rows were added."""
        if prev is None or not existing_rows_changed(prev, new, HISTORY_TABLES[table]):
            return None
        replaced = utc_stamp(now)
        self.put(history_key(table, replaced), prev)
        return replaced

    def partitions(self, table: str) -> list[date]:
        """Dates with at least one object under `table/dt=...`."""
        days: set[date] = set()
        for page in self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=f"{table}/dt=", Delimiter="/"
        ):
            for p in page.get("CommonPrefixes", []):
                days.add(date.fromisoformat(p["Prefix"].rstrip("/").split("dt=")[1]))
        return sorted(days)
