"""Read daily bars and the universe: BigQuery (the GCP mirror) or the local lake.

    data.daily_bars()                          # BigQuery pm_lake.bars_1d, stocks and ETFs
    data.daily_bars(start="2026-08-01")
    data.daily_bars(source="local")            # core.store's synced Parquet (no GCP)
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd

from vol_pipeline import settings

COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume"]


def _bigquery(sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    from google.cloud import bigquery

    client = bigquery.Client(project=settings.PROJECT)
    config = bigquery.QueryJobConfig(query_parameters=params or [])
    return client.query(sql, job_config=config).to_arrow().to_pandas()


def daily_bars(*, start: str | dt.date | None = None, source: str = "bigquery") -> pd.DataFrame:
    """Official daily bars for every non-index symbol, sorted by symbol and date."""
    if source == "bigquery":
        from google.cloud import bigquery

        where, params = "asset_class != 'index'", []
        if start is not None:
            where += " AND date >= @start"
            params.append(bigquery.ScalarQueryParameter("start", "DATE", pd.Timestamp(start).date()))
        df = _bigquery(f"SELECT {', '.join(COLUMNS)} FROM `{settings.PROJECT}.{settings.LAKE_DATASET}.bars_1d` "
                       f"WHERE {where}", params)
    elif source == "local":
        from core import store

        df = store.daily_bars(start=start, con=store.duck())
        df = df.loc[df["asset_class"] != "index", COLUMNS]
    else:
        raise ValueError("source must be 'bigquery' or 'local'")
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def universe(*, source: str = "bigquery") -> pd.DataFrame:
    """symbol, sector for the collection universe."""
    if source == "bigquery":
        return _bigquery(f"SELECT symbol, sector FROM `{settings.PROJECT}.{settings.LAKE_DATASET}.universe`")
    if source == "local":
        from core import store

        return store.universe(con=store.duck())[["symbol", "sector"]]
    raise ValueError("source must be 'bigquery' or 'local'")
