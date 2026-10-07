"""Read the GCP side of the platform from BigQuery.

    bq.daily_bars(start="2026-01-01")   # official daily bars (pm_lake.bars_1d), no indexes
    bq.universe()                        # the trading universe catalog (pm_lake.universe)
    bq.forecasts()                       # published vol forecasts (pm_ml.forecasts)
    bq.backtest()                        # latest walk-forward predictions (pm_ml.backtest)
    bq.forecast_scores()                 # live scores of published forecasts (pm_ml.forecast_scores)
    bq.earnings_events()                 # every known earnings report (symbol, date, am/pm)
    bq.dividends()                       # cash dividends (symbol, ex_date, amount)
    bq.quotes(start="2026-09-28")        # 5-minute bid/ask snapshots (for trading costs)

pm_lake mirrors the AWS lake daily; pm_ml holds what the ML jobs publish
(pipeline/vol_pipeline). Credentials are Application Default Credentials: on
a laptop, .env points GOOGLE_APPLICATION_CREDENTIALS at the personal-account
credential file; on Cloud Run, the job's service account.
"""

from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT = "portfolio-manager-lake"
LAKE = "pm_lake"
ML = "pm_ml"
BAR_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume"]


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


def _dates(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def daily_bars(*, start: str | dt.date | None = None) -> pd.DataFrame:
    """Official daily bars for every non-index symbol, sorted by symbol and date, from each
    symbol's history_start (universe catalog: SPACs before their merger are dropped)."""
    where, params = "b.asset_class != 'index' AND (u.history_start IS NULL OR b.date >= u.history_start)", {}
    if start is not None:
        where += " AND b.date >= @start"
        params["start"] = pd.Timestamp(start).date()
    cols = ", ".join(f"b.{c}" for c in BAR_COLUMNS)
    df = query(f"SELECT {cols} FROM `{{project}}.{LAKE}.bars_1d` b "
               f"LEFT JOIN `{{project}}.{LAKE}.universe` u USING (symbol) WHERE {where}", params)
    return _dates(df, "date").sort_values(["symbol", "date"]).reset_index(drop=True)


def universe() -> pd.DataFrame:
    """symbol, name, sector, asset_class, history_start: the collection universe."""
    df = query(f"SELECT symbol, name, sector, asset_class, history_start FROM `{{project}}.{LAKE}.universe` "
               "ORDER BY symbol")
    df["history_start"] = pd.to_datetime(df["history_start"])
    return df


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


def earnings_events() -> pd.DataFrame:
    """symbol, report_date, timing ('am' before the open, 'pm' after the close) for every report
    seen in any earnings snapshot."""
    df = query(f"SELECT DISTINCT symbol, report_date, timing FROM `{{project}}.{LAKE}.earnings` "
               "WHERE report_date IS NOT NULL")
    return _dates(df, "report_date").sort_values(["symbol", "report_date"]).reset_index(drop=True)


def dividends() -> pd.DataFrame:
    """Cash dividends: symbol, ex_date, amount per share on today's share basis (like bars_1d)."""
    df = _empty_if_no_files(f"SELECT symbol, ex_date, amount FROM `{{project}}.{LAKE}.dividends`",
                            ["symbol", "ex_date", "amount"])
    return _dates(df, "ex_date").sort_values(["symbol", "ex_date"]).reset_index(drop=True)


def quotes(*, start: str | dt.date | None = None) -> pd.DataFrame:
    """5-minute bid/ask snapshots: symbol, snapshot_ts, bid, ask (dt partitions from `start`)."""
    where, params = "TRUE", {}
    if start is not None:
        where = "dt >= @start"
        params["start"] = str(pd.Timestamp(start).date())
    return query(f"SELECT symbol, snapshot_ts, bid, ask FROM `{{project}}.{LAKE}.quotes` WHERE {where}", params)
