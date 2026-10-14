"""Read the GCP side of the platform from BigQuery.

    bq.daily_bars(start="2026-01-01")   # official daily bars (pm_lake.bars_1d), no indexes
    bq.daily_bars(as_of="2026-10-12")   # ... exactly as kept on that day (see Versions below)
    bq.universe()                        # the trading universe catalog (pm_lake.universe)
    bq.earnings_events()                 # every known earnings report (symbol, date, am/pm)
    bq.dividends()                       # cash dividends (symbol, ex_date, amount)
    bq.quotes(start="2026-09-28")        # 5-minute bid/ask snapshots (for trading costs)
    bq.fundamentals(["Revenues"])        # SEC XBRL facts, as filed (one row per fact and filing)
    bq.insider_trades()                  # Form 4 transactions
    bq.short_interest()                  # FINRA short interest per settlement date
    bq.analyst_ratings()                 # daily snapshots of ratings and price targets

pm_lake mirrors the AWS lake daily.

Versions. Normal days only add rows, so a past read is the live table filtered by date.
The exceptions are kept: when a rewrite of bars_1d, universe or dividends changes or removes
past rows, the table it replaced is kept under history/ (pm_pipeline.lake), queryable as
pm_lake.<table>_history. Readers take `as_of`, a UTC time like "2026-10-12T110512Z" (or a
day): they read the copy that was live then if a later rewrite changed it, else the live
table; daily_bars also takes `end`, the last date to include. The append-only tables
(earnings, quotes, analyst_ratings) are read up to the as_of day's partition, and the filing
tables (fundamentals, insider_trades) up to the filings public by the as_of day. Every returned DataFrame says
what it read in `df.attrs["data_versions"]` ({table: DataVersion}); the ML jobs tag their
runs with it, so a run repeats with --data-as-of <its read time> --data-end <its last date>. Credentials are Application Default Credentials: on
a laptop, .env points GOOGLE_APPLICATION_CREDENTIALS at the personal-account
credential file; on Cloud Run, the job's service account.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

# gRPC (BigQuery's fast download path) resolves names itself with c-ares, which fails on some
# networks (e.g. NYU's DNS) where the system resolver works: use the system's. Read when gRPC
# first starts, so it must be set before the first BigQuery call; an explicit setting wins.
os.environ.setdefault("GRPC_DNS_RESOLVER", "native")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT = "portfolio-manager-lake"
LAKE = "pm_lake"
BAR_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume"]
HISTORY_TABLES = ("bars_1d", "universe", "dividends")   # pm_pipeline.lake.HISTORY_TABLES


class BigQueryError(RuntimeError):
    """BigQuery is unreachable or the credentials are missing/expired (message says how to fix)."""


@lru_cache(maxsize=1)
def project() -> str:
    try:
        from dotenv import load_dotenv
    except ImportError:  # the job image has no .env
        pass
    else:
        load_dotenv(PROJECT_ROOT / ".env")
    return os.environ.get("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT)


@lru_cache(maxsize=1)
def _client() -> Any:
    from google.cloud import bigquery

    return bigquery.Client(project=project())


def query(sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run SQL (names may use {project}) with named @params (a list becomes an array); returns a DataFrame."""
    from google.api_core import exceptions as gexc
    from google.auth import exceptions as aexc
    from google.cloud import bigquery

    kinds = {bool: "BOOL", int: "INT64", float: "FLOAT64", str: "STRING", dt.date: "DATE"}
    qparams = [bigquery.ArrayQueryParameter(k, kinds[type(v[0])], v) if isinstance(v, list)
               else bigquery.ScalarQueryParameter(k, kinds[type(v)], v) for k, v in (params or {}).items()]
    try:
        job = _client().query(sql.format(project=project()),
                              job_config=bigquery.QueryJobConfig(query_parameters=qparams))
        return job.to_arrow().to_pandas()
    except (aexc.DefaultCredentialsError, aexc.RefreshError) as exc:
        raise BigQueryError(
            f"no usable Google credentials ({exc}). Set GOOGLE_APPLICATION_CREDENTIALS in .env, or run "
            "CLOUDSDK_CONFIG=$HOME/.config/gcloud-pm gcloud auth application-default login") from exc
    except gexc.Forbidden as exc:
        raise BigQueryError(f"BigQuery refused the query: {exc.message}. Check that the credentials "
                            f"belong to an account with access to project {project()}.") from exc


# ---- versions ------------------------------------------------------------ #


@dataclass(frozen=True)
class DataVersion:
    """What a read used: `version` is "live", a history copy's name (when it was replaced), or for
    the append-only tables "dt<=<day>"; `read_at` is when (UTC); `last` the newest date it saw."""

    table: str
    version: str
    uri: str
    read_at: str = ""
    last: str | None = None


def mirror_bucket() -> str:
    return f"{project()}-mirror"


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H%M%SZ")


def _bound(as_of: str | dt.date | None) -> str:
    """as_of as a UTC time name comparable with history copies (a day means its end)."""
    if as_of is None:
        return utc_now()
    text = str(as_of)
    return text if "T" in text else f"{pd.Timestamp(text).date().isoformat()}T999999Z"


def _day(as_of: str | dt.date | None) -> str:
    """The last partition day an append-only read includes (today when as_of is None)."""
    return (dt.datetime.now(dt.UTC).date() if as_of is None else pd.Timestamp(str(as_of)[:10]).date()).isoformat()


def history(table: str) -> list[str]:
    """When each kept copy of a table rewritten in place was replaced, oldest first."""
    from google.auth import exceptions as aexc
    from google.cloud import storage

    try:
        blobs = storage.Client(project=project()).list_blobs(
            mirror_bucket(), prefix=f"history/{table}/replaced=", delimiter="/")
        list(blobs)  # the folder names arrive as the listing is consumed
    except (aexc.DefaultCredentialsError, aexc.RefreshError) as exc:
        raise BigQueryError(f"no usable Google credentials ({exc}); see core/bq.py") from exc
    return sorted(p.rstrip("/").split("replaced=")[1] for p in blobs.prefixes)


def resolve(table: str, as_of: str | dt.date | None = None) -> DataVersion:
    """The table as it was at `as_of`: the first copy replaced after then, or the live table."""
    if as_of is not None:
        later = [r for r in history(table) if r > _bound(as_of)]
        if later:
            return DataVersion(table, later[0], f"gs://{mirror_bucket()}/history/{table}/replaced={later[0]}/",
                               utc_now())
    return DataVersion(table, "live", f"gs://{mirror_bucket()}/{table}/", utc_now())


def _source(v: DataVersion, params: dict[str, Any]) -> str:
    """FROM-clause source for a resolved version: one copy in <table>_history, or the live table."""
    if v.version == "live":
        return f"`{{project}}.{LAKE}.{v.table}`"
    params[f"v_{v.table}"] = v.version
    return f"(SELECT * EXCEPT (replaced) FROM `{{project}}.{LAKE}.{v.table}_history` WHERE replaced = @v_{v.table})"


def _with_versions(df: pd.DataFrame, *read: DataVersion, last: str | None = None) -> pd.DataFrame:
    df.attrs["data_versions"] = {v.table: (DataVersion(v.table, v.version, v.uri, v.read_at, last) if last else v)
                                 for v in read}
    return df


def _dates(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """Dates as datetime64; one outside pandas' range (a filer's typo like year 0025) becomes NaT."""
    for c in cols:
        when = pd.to_datetime(df[c], errors="coerce")
        df[c] = when.where(when.between(pd.Timestamp.min, pd.Timestamp.max)).astype("datetime64[ns]")
    return df


def daily_bars(*, start: str | dt.date | None = None, end: str | dt.date | None = None,
               as_of: str | dt.date | None = None) -> pd.DataFrame:
    """Official daily bars for every non-index symbol, sorted by symbol and date, from each
    symbol's history_start (universe catalog: SPACs before their merger are dropped)."""
    bars, uni = resolve("bars_1d", as_of), resolve("universe", as_of)
    params: dict[str, Any] = {}
    where = "b.asset_class != 'index' AND (u.history_start IS NULL OR b.date >= u.history_start)"
    if start is not None:
        where += " AND b.date >= @start"
        params["start"] = pd.Timestamp(start).date()
    if end is not None:
        where += " AND b.date <= @end"
        params["end"] = pd.Timestamp(end).date()
    cols = ", ".join(f"b.{c}" for c in BAR_COLUMNS)
    df = query(f"SELECT {cols} FROM {_source(bars, params)} b "
               f"LEFT JOIN {_source(uni, params)} u USING (symbol) WHERE {where}", params)
    df = _dates(df, "date").sort_values(["symbol", "date"]).reset_index(drop=True)
    return _with_versions(df, bars, uni, last=str(df["date"].max().date()) if len(df) else None)


def universe(*, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """symbol, name, sector, industry (FactSet's), theme (curated, docs/themes.md), asset_class,
    history_start: the collection universe. Older snapshots have no industry or theme (None)."""
    v, params = resolve("universe", as_of), {}
    df = query(f"SELECT * FROM {_source(v, params)} ORDER BY symbol", params)
    df = df.reindex(columns=["symbol", "name", "sector", "industry", "theme", "asset_class", "history_start"])
    df["history_start"] = pd.to_datetime(df["history_start"])
    return _with_versions(df, v)


def _empty_if_no_files(sql: str, columns: list[str], params: dict[str, Any] | None = None) -> pd.DataFrame:
    """An external table over a folder with no files yet reads as empty, not as an error."""
    from google.api_core import exceptions as gexc

    try:
        return query(sql, params)
    except (gexc.NotFound, gexc.BadRequest) as exc:
        if "matched no files" in str(exc) or "Not found: Files" in str(exc) or "Not found: URI" in str(exc):
            return pd.DataFrame(columns=columns)
        raise


def earnings_events(*, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """symbol, report_date, timing ('am' before the open, 'pm' after the close) for every report
    seen in any earnings snapshot taken on or before `as_of` (today by default)."""
    day = _day(as_of)
    df = query(f"SELECT DISTINCT symbol, report_date, timing FROM `{{project}}.{LAKE}.earnings` "
               "WHERE report_date IS NOT NULL AND dt <= @day", {"day": day})
    df = _dates(df, "report_date").sort_values(["symbol", "report_date"]).reset_index(drop=True)
    return _with_versions(df, DataVersion("earnings", f"dt<={day}", f"gs://{mirror_bucket()}/earnings/", utc_now()))


def dividends(*, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """Cash dividends: symbol, ex_date, amount per share on today's share basis (like bars_1d)."""
    v, params = resolve("dividends", as_of), {}
    df = _empty_if_no_files(f"SELECT symbol, ex_date, amount FROM {_source(v, params)}",
                            ["symbol", "ex_date", "amount"], params)
    return _with_versions(_dates(df, "ex_date").sort_values(["symbol", "ex_date"]).reset_index(drop=True), v)


def latest_macro(series_id: str) -> tuple[float, dt.date] | None:
    """The newest observation of a FRED series in the lake (as currently revised): (value, date)."""
    df = query(f"SELECT date, value FROM `{{project}}.{LAKE}.macro_daily` WHERE series_id = @s AND value IS NOT NULL "
               "ORDER BY date DESC, realtime_start DESC LIMIT 1", {"s": series_id})
    return (float(df["value"].iloc[0]), pd.Timestamp(df["date"].iloc[0]).date()) if len(df) else None


def quotes(*, start: str | dt.date | None = None, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """5-minute bid/ask snapshots: symbol, snapshot_ts, bid, ask (dt partitions from `start` through
    `as_of`, today by default)."""
    day = _day(as_of)
    where, params = "dt <= @day", {"day": day}
    if start is not None:
        where += " AND dt >= @start"
        params["start"] = str(pd.Timestamp(start).date())
    df = query(f"SELECT symbol, snapshot_ts, bid, ask FROM `{{project}}.{LAKE}.quotes` WHERE {where}", params)
    return _with_versions(df, DataVersion("quotes", f"dt<={day}", f"gs://{mirror_bucket()}/quotes/", utc_now()))


def fundamentals(concepts: list[str] | None = None, *, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """SEC XBRL facts filed on or before `as_of` (today by default), one row per fact and filing:
    symbol, taxonomy, concept, unit, period_start (null for balances), period_end, value,
    fiscal_year, fiscal_period, form, filed, accession. `concepts` limits the read (the table
    holds every concept the companies ever tagged)."""
    day = _day(as_of)
    where, params = "filed <= @day", {"day": pd.Timestamp(day).date()}
    if concepts:
        where += " AND concept IN UNNEST(@concepts)"
        params["concepts"] = list(concepts)
    df = query("SELECT symbol, taxonomy, concept, unit, period_start, period_end, value, fiscal_year, "
               f"fiscal_period, form, filed, accession FROM `{{project}}.{LAKE}.fundamentals` WHERE {where}", params)
    df = _dates(df, "period_start", "period_end", "filed").sort_values(["symbol", "concept", "period_end", "filed"])
    return _with_versions(df.reset_index(drop=True),
                          DataVersion("fundamentals", f"filed<={day}", f"gs://{mirror_bucket()}/fundamentals/", utc_now()))


def insider_trades(*, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """Form 4 non-derivative transactions in filings public on or before `as_of` (today by default)."""
    day = _day(as_of)
    df = query(f"SELECT * EXCEPT (ingested_at) FROM `{{project}}.{LAKE}.insider_trades` WHERE filing_date <= @day",
               {"day": pd.Timestamp(day).date()})
    df = _dates(df, "filing_date", "transaction_date").sort_values(["symbol", "filing_date", "accession", "line"])
    return _with_versions(df.reset_index(drop=True),
                          DataVersion("insider_trades", f"filed<={day}", f"gs://{mirror_bucket()}/insider_trades/",
                                      utc_now()))


def short_interest(*, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """FINRA short interest per symbol and settlement date, as the table stood at `as_of` (revisions
    keep the replaced table). A settlement date's figures are public about a week after it."""
    v, params = resolve("short_interest", as_of), {}
    df = _empty_if_no_files(
        "SELECT symbol, settlement_date, short_shares, avg_daily_volume, days_to_cover, revision_flag "
        f"FROM {_source(v, params)}",
        ["symbol", "settlement_date", "short_shares", "avg_daily_volume", "days_to_cover", "revision_flag"], params)
    return _with_versions(_dates(df, "settlement_date").sort_values(["symbol", "settlement_date"]).reset_index(drop=True), v)


def analyst_ratings(*, start: str | dt.date | None = None, as_of: str | dt.date | None = None) -> pd.DataFrame:
    """Daily snapshots of analyst ratings and price targets (dt partitions from `start` through `as_of`)."""
    day = _day(as_of)
    where, params = "dt <= @day", {"day": day}
    if start is not None:
        where += " AND dt >= @start"
        params["start"] = str(pd.Timestamp(start).date())
    columns = ["symbol", "snapshot_date", "buy", "hold", "sell", "target_high", "target_low", "target_mean", "updated_at"]
    df = _empty_if_no_files(f"SELECT {', '.join(columns)} FROM `{{project}}.{LAKE}.analyst_ratings` WHERE {where}",
                            columns, params)
    return _with_versions(_dates(df, "snapshot_date").sort_values(["symbol", "snapshot_date"]).reset_index(drop=True),
                          DataVersion("analyst_ratings", f"dt<={day}", f"gs://{mirror_bucket()}/analyst_ratings/",
                                      utc_now()))
