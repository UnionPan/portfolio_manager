"""Read the GCP side of the platform from BigQuery.

    bq.daily_bars(start="2026-01-01")   # official daily bars (pm_lake.bars_1d), no indexes
    bq.daily_bars(as_of="2026-10-12")   # ... exactly as kept on that day (see Versions below)
    bq.universe()                        # the trading universe catalog (pm_lake.universe)
    bq.forecasts()                       # published vol forecasts (pm_ml.forecasts)
    bq.backtest()                        # latest walk-forward predictions (pm_ml.backtest)
    bq.forecast_scores()                 # live scores of published forecasts (pm_ml.forecast_scores)
    bq.earnings_events()                 # every known earnings report (symbol, date, am/pm)
    bq.dividends()                       # cash dividends (symbol, ex_date, amount)
    bq.quotes(start="2026-09-28")        # 5-minute bid/ask snapshots (for trading costs)

pm_lake mirrors the AWS lake daily; pm_ml holds what the ML jobs publish
(pipeline/vol_pipeline).

Versions. Normal days only add rows, so a past read is the live table filtered by date.
The exceptions are kept: when a rewrite of bars_1d, universe or dividends changes or removes
past rows, the table it replaced is kept under history/ (pm_pipeline.lake), queryable as
pm_lake.<table>_history. Readers take `as_of`, a UTC time like "2026-10-12T110512Z" (or a
day): they read the copy that was live then if a later rewrite changed it, else the live
table; daily_bars also takes `end`, the last date to include. The append-only tables
(earnings, quotes) are read up to the as_of day's partition. Every returned DataFrame says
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT = "portfolio-manager-lake"
LAKE = "pm_lake"
ML = "pm_ml"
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
    """Run SQL (names may use {project}) with named @params; returns a DataFrame."""
    from google.api_core import exceptions as gexc
    from google.auth import exceptions as aexc
    from google.cloud import bigquery

    kinds = {bool: "BOOL", int: "INT64", float: "FLOAT64", str: "STRING", dt.date: "DATE"}
    qparams = [bigquery.ScalarQueryParameter(k, kinds[type(v)], v) for k, v in (params or {}).items()]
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
    for c in cols:
        df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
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
    """symbol, name, sector, asset_class, history_start: the collection universe."""
    v, params = resolve("universe", as_of), {}
    df = query(f"SELECT symbol, name, sector, asset_class, history_start FROM {_source(v, params)} "
               "ORDER BY symbol", params)
    df["history_start"] = pd.to_datetime(df["history_start"])
    return _with_versions(df, v)


def forecasts(*, start: str | dt.date | None = None) -> pd.DataFrame:
    """Published forecasts (one row per symbol, session and model variant)."""
    where, params = "TRUE", {}
    if start is not None:
        where = "as_of >= @start"
        params["start"] = pd.Timestamp(start).date()
    df = query(f"SELECT * EXCEPT (dt) FROM `{{project}}.{ML}.forecasts` WHERE {where}", params)
    return _dates(df, "as_of").sort_values(["symbol", "as_of", "variant"]).reset_index(drop=True)


def backtest() -> pd.DataFrame:
    """The latest training run's walk-forward predictions for every candidate model."""
    df = query(f"SELECT * FROM `{{project}}.{ML}.backtest`")
    return _dates(df, "date").sort_values(["symbol", "date", "model"]).reset_index(drop=True)


def _empty_if_no_files(sql: str, columns: list[str], params: dict[str, Any] | None = None) -> pd.DataFrame:
    """An external table over a folder with no files yet reads as empty, not as an error."""
    from google.api_core import exceptions as gexc

    try:
        return query(sql, params)
    except (gexc.NotFound, gexc.BadRequest) as exc:
        if "matched no files" in str(exc) or "Not found: Files" in str(exc) or "Not found: URI" in str(exc):
            return pd.DataFrame(columns=columns)
        raise


SCORE_COLUMNS = ["symbol", "as_of", "variant", "model_name", "model_version", "forecast_var",
                 "target_var", "qlike", "earnings_window", "scored_at"]


def forecast_scores() -> pd.DataFrame:
    """Published forecasts graded once their horizon passed (one row per symbol, session, variant)."""
    df = _empty_if_no_files(f"SELECT * EXCEPT (dt) FROM `{{project}}.{ML}.forecast_scores`", SCORE_COLUMNS)
    return _dates(df, "as_of").sort_values(["as_of", "symbol", "variant"]).reset_index(drop=True)


RISK_SCORE_COLUMNS = ["as_of", "horizon", "lag", "candidate", "vol_model", "corr_model", "portfolio", "k",
                      "names", "predicted", "flat", "reported", "realized", "scored_at"]


def risk_scores(*, start: str | dt.date | None = None, horizon: int | None = None) -> pd.DataFrame:
    """The engine's reported risk graded once each holding window passed (vol_pipeline.risk):
    one row per decision session, horizon, reference book."""
    where, params = ["TRUE"], {}
    if start is not None:
        where.append("as_of >= @start")
        params["start"] = pd.Timestamp(start).date()
    if horizon is not None:
        where.append("horizon = @horizon")
        params["horizon"] = int(horizon)
    df = _empty_if_no_files(f"SELECT * EXCEPT (dt) FROM `{{project}}.{ML}.risk_scores` WHERE {' AND '.join(where)}",
                            RISK_SCORE_COLUMNS, params)
    return _dates(df, "as_of").sort_values(["horizon", "as_of", "portfolio", "k"]).reset_index(drop=True)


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
