"""Read the cloud market-data lake from a notebook.

Two ways in, over the same tables (all written by the pipeline in `pipeline/`):
`bars_1m` (1-minute bars), `bars_1d` (official daily bars since 2016),
`quotes`, `earnings`, `macro_daily`, `universe`.

- **Remote SQL on Athena.** `store.sql("SELECT ...")` runs in AWS and returns a
  DataFrame. Nothing is downloaded but the result; you pay $5 per TB scanned
  (fractions of a cent here), and the workgroup caps any query at 1 GB.
- **A local mirror + DuckDB.** `store.sync()` copies new/changed Parquet files
  into `data/lake/`; `store.duck()` gives a DuckDB connection with the same
  table names, and `bars()`, `quotes()`, `macro()`, `universe()` wrap the common
  queries (plus `daily_bars()` and `earnings()`). Fast, free, and works offline.

    from core import store
    store.sync()                                   # incremental, seconds
    df = store.bars(["AMD", "NVDA"], start="2026-09-01")
    con = store.duck()
    con.sql("SELECT symbol, count(*) FROM bars_1m GROUP BY 1").df()
    store.sql("SELECT dt, count(*) FROM bars_1m WHERE dt >= '2026-09-01' GROUP BY 1")

Timestamps are UTC. `dt` is the US/Eastern trading date. 1-minute bars are raw
prices (as traded) with partial volume (no auctions or off-exchange prints);
`ts` is the bar's start. Daily bars carry the official close and consolidated
volume, split-adjusted as of the latest nightly rewrite.

Configuration comes from the environment (PM_LAKE_BUCKET, PM_LAKE_DATABASE,
PM_LAKE_WORKGROUP, AWS_PROFILE, AWS_REGION) and otherwise from the deployed
CloudFormation stack's outputs.
"""

from __future__ import annotations

import io
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STACK_NAME = "PortfolioManagerData"
PARTITIONED = ("bars_1m", "quotes", "earnings")
TABLES = ("bars_1m", "bars_1d", "quotes", "earnings", "macro_daily", "universe", "dividends")
ATHENA_USD_PER_TB = 5.0


class LakeError(RuntimeError):
    pass


class AthenaQueryError(LakeError):
    pass


@dataclass(frozen=True)
class LakeConfig:
    bucket: str
    database: str = "pm_lake"
    workgroup: str = "pm"
    region: str = "us-east-1"
    profile: str | None = None
    local_dir: Path = field(default=PROJECT_ROOT / "data" / "lake")

    def session(self) -> Any:
        import boto3

        return boto3.Session(profile_name=self.profile, region_name=self.region)


def local_dir() -> Path:
    """Where the local mirror lives (PM_LAKE_DIR, default data/lake/).
    Needs no AWS access, so local queries work offline or with an expired login."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    return Path(os.getenv("PM_LAKE_DIR", PROJECT_ROOT / "data" / "lake"))


@lru_cache(maxsize=1)
def config() -> LakeConfig:
    """Resolve where the lake lives: env vars first, then the stack's outputs."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    profile = os.getenv("AWS_PROFILE") or None
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
    local = Path(os.getenv("PM_LAKE_DIR", PROJECT_ROOT / "data" / "lake"))
    bucket = os.getenv("PM_LAKE_BUCKET")
    database = os.getenv("PM_LAKE_DATABASE")
    workgroup = os.getenv("PM_LAKE_WORKGROUP")
    if not (bucket and database and workgroup):
        outputs = _stack_outputs(profile, region)
        bucket = bucket or outputs["BucketName"]
        database = database or outputs["GlueDatabase"]
        workgroup = workgroup or outputs["AthenaWorkgroup"]
    return LakeConfig(bucket, database, workgroup, region, profile, local)


def _stack_outputs(profile: str | None, region: str) -> dict[str, str]:
    import boto3

    cf = boto3.Session(profile_name=profile, region_name=region).client("cloudformation")
    try:
        stack = cf.describe_stacks(StackName=STACK_NAME)["Stacks"][0]
    except Exception as e:
        if "expired" in str(e).lower():
            raise LakeError("Your AWS login has expired: run `aws login`, then retry. "
                            "(Local queries via store.duck() / store.bars() still work.)") from e
        raise LakeError(
            f"Could not read the {STACK_NAME} stack ({e}). Deploy pipeline/ or set "
            "PM_LAKE_BUCKET / PM_LAKE_DATABASE / PM_LAKE_WORKGROUP in .env."
        ) from e
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}


# ---------------------------------------------------------------------- #
# Remote SQL (Athena)
# ---------------------------------------------------------------------- #

_INT_TYPES = {"tinyint", "smallint", "integer", "int", "bigint"}
_FLOAT_TYPES = {"double", "float", "real", "decimal"}


def _convert(series: pd.Series, athena_type: str) -> pd.Series:
    t = athena_type.lower().split("(")[0]
    if t in _INT_TYPES:
        return pd.to_numeric(series).astype("Int64")
    if t in _FLOAT_TYPES:
        return pd.to_numeric(series).astype("float64")
    if t == "boolean":
        return series.map({"true": True, "false": False}).astype("boolean")
    if t == "date":
        return pd.to_datetime(series)
    if t.startswith("timestamp"):
        return pd.to_datetime(series, utc=True)
    return series.astype("string")


def _frame_from_csv(body: bytes, columns: list[dict[str, str]]) -> pd.DataFrame:
    """Athena's CSV result (all values quoted, NULL as empty) -> typed frame."""
    df = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False, na_values=[""])
    for col in columns:
        df[col["Name"]] = _convert(df[col["Name"]], col["Type"])
    return df


def sql(query: str, *, cfg: LakeConfig | None = None, timeout_s: float = 300) -> pd.DataFrame:
    """Run `query` on Athena (database `pm_lake`) and return the result.

    `df.attrs["athena"]` records the query id, MB scanned, run time and cost.
    """
    cfg = cfg or config()
    session = cfg.session()
    athena = session.client("athena")
    qid = athena.start_query_execution(
        QueryString=query,
        QueryExecutionContext={"Database": cfg.database},
        WorkGroup=cfg.workgroup,
    )["QueryExecutionId"]

    deadline = time.monotonic() + timeout_s
    delay = 0.25
    while True:
        exe = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
        state = exe["Status"]["State"]
        if state == "SUCCEEDED":
            break
        if state in ("FAILED", "CANCELLED"):
            reason = exe["Status"].get("StateChangeReason", state)
            raise AthenaQueryError(f"{state}: {reason}")
        if time.monotonic() > deadline:
            athena.stop_query_execution(QueryExecutionId=qid)
            raise AthenaQueryError(f"timed out after {timeout_s}s (query {qid} cancelled)")
        time.sleep(delay)
        delay = min(delay * 1.5, 2.0)

    first = athena.get_query_results(QueryExecutionId=qid, MaxResults=1)
    columns = first["ResultSet"]["ResultSetMetadata"]["ColumnInfo"]
    output = exe["ResultConfiguration"]["OutputLocation"]
    if exe.get("StatementType") == "DML" and output.endswith(".csv"):
        bucket, key = output.removeprefix("s3://").split("/", 1)
        body = session.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
        df = _frame_from_csv(body, columns)
    else:  # DDL / SHOW / DESCRIBE: small, read through the API
        rows = []
        for page in athena.get_paginator("get_query_results").paginate(QueryExecutionId=qid):
            rows.extend([d.get("VarCharValue") for d in r["Data"]]
                        for r in page["ResultSet"]["Rows"])
        df = pd.DataFrame(rows, columns=[c["Name"] for c in columns])

    stats = exe.get("Statistics", {})
    scanned = stats.get("DataScannedInBytes", 0)
    df.attrs["athena"] = {
        "query_id": qid,
        "scanned_mb": round(scanned / 1e6, 3),
        "runtime_ms": stats.get("EngineExecutionTimeInMillis"),
        # Athena bills at least 10 MB per query
        "cost_usd": round(max(scanned, 10e6) / 1e12 * ATHENA_USD_PER_TB, 6),
    }
    return df


# ---------------------------------------------------------------------- #
# Local mirror (S3 -> data/lake/) + DuckDB
# ---------------------------------------------------------------------- #


def _dt_of(key: str) -> date | None:
    for part in key.split("/"):
        if part.startswith("dt="):
            return date.fromisoformat(part[3:])
    return None


def sync(tables: Iterable[str] = TABLES, *, since: str | date | None = None,
         cfg: LakeConfig | None = None) -> pd.DataFrame:
    """Mirror the lake into `cfg.local_dir`, downloading only new or changed
    files and deleting local files that no longer exist in S3 (e.g. quote
    snapshots after the nightly merge). `since` limits partitioned tables to
    `dt >= since`. Returns a per-table summary."""
    cfg = cfg or config()
    s3 = cfg.session().client("s3")
    since_d = date.fromisoformat(str(since)) if since else None
    summary = []
    for table in tables:
        remote: dict[str, dict] = {}
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=cfg.bucket, Prefix=f"{table}/"
        ):
            for obj in page.get("Contents", []):
                d = _dt_of(obj["Key"])
                if since_d and d and d < since_d:
                    continue
                remote[obj["Key"]] = obj
        downloaded = deleted = 0
        for key, obj in remote.items():
            path = cfg.local_dir / key
            mtime = obj["LastModified"].timestamp()
            if path.exists() and path.stat().st_size == obj["Size"] and \
                    path.stat().st_mtime >= mtime:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            s3.download_file(cfg.bucket, key, str(tmp))
            tmp.replace(path)
            os.utime(path, (mtime, mtime))
            downloaded += 1
        root = cfg.local_dir / table
        if root.exists():
            for path in root.rglob("*.parquet"):
                key = path.relative_to(cfg.local_dir).as_posix()
                d = _dt_of(key)
                if key not in remote and not (since_d and d and d < since_d):
                    path.unlink()
                    deleted += 1
        summary.append({"table": table, "remote_files": len(remote),
                        "downloaded": downloaded, "deleted": deleted})
    return pd.DataFrame(summary).set_index("table")


def duck(cfg: LakeConfig | None = None, *, database: str = ":memory:") -> Any:
    """A DuckDB connection with a view per table over the local mirror.
    Session time zone is UTC, so timestamps come back as UTC. Reads only local
    files: no AWS credentials needed."""
    import duckdb

    base = cfg.local_dir if cfg else local_dir()
    con = duckdb.connect(database)
    con.execute("SET TimeZone = 'UTC'")
    for table in TABLES:
        root = base / table
        if not root.exists() or not any(root.rglob("*.parquet")):
            continue
        if table in PARTITIONED:
            src = (f"read_parquet('{root.as_posix()}/*/*.parquet', hive_partitioning = true, "
                   f"hive_types = {{'dt': DATE}}, union_by_name = true)")
        else:
            src = f"read_parquet('{root.as_posix()}/*.parquet', union_by_name = true)"
        con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM {src}")
    return con


def _in_list(values: Iterable[str]) -> str:
    items = [str(v).upper().replace("'", "''") for v in values]
    return "(" + ", ".join(f"'{v}'" for v in items) + ")"


def _where(symbols: Iterable[str] | str | None, start: Any, end: Any,
           date_col: str = "dt") -> str:
    clauses = []
    if symbols is not None:
        clauses.append(f"symbol IN {_in_list([symbols] if isinstance(symbols, str) else symbols)}")
    if start is not None:
        clauses.append(f"{date_col} >= DATE '{pd.Timestamp(start).date()}'")
    if end is not None:
        clauses.append(f"{date_col} <= DATE '{pd.Timestamp(end).date()}'")
    return ("WHERE " + " AND ".join(clauses)) if clauses else ""


def _query(con: Any, table: str, sql_text: str) -> pd.DataFrame:
    if not con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]
    ).fetchone()[0]:
        raise LakeError(f"no local data for {table}: run store.sync(); if it is still "
                        "missing, the pipeline has not collected any yet")
    return con.execute(sql_text).df()


def bars(symbols: Iterable[str] | str | None = None, start: Any = None, end: Any = None,
         *, con: Any = None) -> pd.DataFrame:
    """1-minute bars from the local mirror, sorted by symbol and time."""
    con = con or duck()
    return _query(con, "bars_1m",
                  f"SELECT * FROM bars_1m {_where(symbols, start, end)} ORDER BY symbol, ts")


def quotes(symbols: Iterable[str] | str | None = None, start: Any = None, end: Any = None,
           *, con: Any = None) -> pd.DataFrame:
    """Bid/ask snapshots, with mid and spread (in basis points of mid) added.

    `snapshot_ts` is the scheduled 5-minute slot; `observed_at` is when the
    quote was fetched (about 40 s later). Join on `observed_at` to stay point
    in time.
    """
    con = con or duck()
    return _query(con, "quotes", f"""
        SELECT *, (bid + ask) / 2 AS mid,
               CASE WHEN bid > 0 AND ask >= bid THEN (ask - bid) / ((bid + ask) / 2) * 1e4 END
                   AS spread_bps
        FROM quotes {_where(symbols, start, end)} ORDER BY symbol, snapshot_ts""")


def daily_bars(symbols: Iterable[str] | str | None = None, start: Any = None, end: Any = None,
               *, con: Any = None) -> pd.DataFrame:
    """Official daily bars (split-adjusted close, consolidated volume) since 2016."""
    con = con or duck()
    return _query(con, "bars_1d",
                  f"SELECT * FROM bars_1d {_where(symbols, start, end, 'date')} ORDER BY symbol, date")


def earnings(symbols: Iterable[str] | str | None = None, *, as_of: Any = None,
             con: Any = None) -> pd.DataFrame:
    """Earnings dates and EPS, one row per report.

    Each report appears as it was known in the latest snapshot taken on or
    before `as_of` (default: the latest snapshot). Use `as_of` for features, so
    a date that was only announced later does not leak into the past.
    """
    con = con or duck()
    where = []
    if symbols is not None:
        where.append(f"symbol IN {_in_list([symbols] if isinstance(symbols, str) else symbols)}")
    if as_of is not None:
        where.append(f"dt <= DATE '{pd.Timestamp(as_of).date()}'")
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    return _query(con, "earnings", f"""
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (PARTITION BY symbol, fiscal_year, fiscal_quarter
                                         ORDER BY dt DESC) AS rn
            FROM earnings {clause})
        WHERE rn = 1 ORDER BY symbol, report_date""")


def macro(series: Iterable[str] | str | None = None, *, as_of: Any = None,
          start: Any = None, con: Any = None) -> pd.DataFrame:
    """FRED series as a wide frame (index = observation date, one column per series).

    `as_of=None` gives the latest published values. `as_of="2026-03-15"` gives
    only what had been published by that day: observations dated on or before
    it, each at the vintage current on that day. Use it to build features
    without look-ahead from later revisions.
    """
    con = con or duck()
    where = []
    if series is not None:
        where.append(f"series_id IN {_in_list([series] if isinstance(series, str) else series)}")
    if as_of is None:
        where.append("realtime_end = DATE '9999-12-31'")
    else:
        d = pd.Timestamp(as_of).date()
        where.append(f"realtime_start <= DATE '{d}' AND realtime_end >= DATE '{d}'")
        where.append(f"date <= DATE '{d}'")
    if start is not None:
        where.append(f"date >= DATE '{pd.Timestamp(start).date()}'")
    long = _query(con, "macro_daily",
                  f"SELECT series_id, date, value FROM macro_daily WHERE {' AND '.join(where)}")
    if long.empty:
        return pd.DataFrame()
    wide = long.pivot_table(index="date", columns="series_id", values="value", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    wide.columns.name = None
    return wide.sort_index()


def dividends(symbols: Iterable[str] | str | None = None, start: Any = None, end: Any = None,
              *, con: Any = None) -> pd.DataFrame:
    """Cash dividends (symbol, ex_date, amount per share on today's share basis)."""
    con = con or duck()
    return _query(con, "dividends",
                  f"SELECT * FROM dividends {_where(symbols, start, end, 'ex_date')} ORDER BY symbol, ex_date")


def universe(*, con: Any = None) -> pd.DataFrame:
    """The collection universe (symbol, name, asset_class, sector, reason)."""
    con = con or duck()
    return _query(con, "universe", "SELECT * FROM universe ORDER BY sector, symbol")


def last_updated(cfg: LakeConfig | None = None) -> datetime | None:
    """Newest file time in the local mirror (UTC), or None if it is empty."""
    files = list((cfg.local_dir if cfg else local_dir()).rglob("*.parquet"))
    if not files:
        return None
    return datetime.fromtimestamp(max(f.stat().st_mtime for f in files), tz=UTC)
