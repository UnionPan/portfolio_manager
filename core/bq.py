"""Read the GCP side of the platform from BigQuery.

    bq.daily_bars(start="2026-01-01")   # official daily bars (pm_lake.bars_1d), no indexes
    bq.universe()                        # the trading universe catalog (pm_lake.universe)
    bq.forecasts()                       # published vol forecasts (pm_ml.forecasts)
    bq.backtest()                        # latest walk-forward predictions (pm_ml.backtest)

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
    """Official daily bars for every non-index symbol, sorted by symbol and date."""
    where, params = "asset_class != 'index'", {}
    if start is not None:
        where += " AND date >= @start"
        params["start"] = pd.Timestamp(start).date()
    df = query(f"SELECT {', '.join(BAR_COLUMNS)} FROM `{{project}}.{LAKE}.bars_1d` WHERE {where}", params)
    return _dates(df, "date").sort_values(["symbol", "date"]).reset_index(drop=True)


def universe() -> pd.DataFrame:
    """symbol, name, sector, asset_class: the collection universe."""
    return query(f"SELECT symbol, name, sector, asset_class FROM `{{project}}.{LAKE}.universe` ORDER BY symbol")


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
