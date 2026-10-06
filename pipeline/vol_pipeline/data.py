"""Read daily bars and the universe (BigQuery or the local lake); write Parquet (GCS or local).

    data.daily_bars()                          # BigQuery pm_lake.bars_1d, stocks and ETFs
    data.daily_bars(start="2026-08-01")
    data.daily_bars(source="local")            # core.store's synced Parquet (no GCP)
"""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from core import bq
from vol_pipeline import settings


def daily_bars(*, start: str | dt.date | None = None, source: str = "bigquery") -> pd.DataFrame:
    """Official daily bars for every non-index symbol, sorted by symbol and date."""
    if source == "bigquery":
        return bq.daily_bars(start=start)
    if source == "local":
        from core import store

        df = store.daily_bars(start=start, con=store.duck())
        df = df.loc[df["asset_class"] != "index", bq.BAR_COLUMNS]
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        return df.sort_values(["symbol", "date"]).reset_index(drop=True)
    raise ValueError("source must be 'bigquery' or 'local'")


def universe(*, source: str = "bigquery") -> pd.DataFrame:
    """symbol, sector (and name, asset_class) for the collection universe."""
    if source == "bigquery":
        return bq.universe()
    if source == "local":
        from core import store

        return store.universe(con=store.duck())[["symbol", "sector"]]
    raise ValueError("source must be 'bigquery' or 'local'")


def write_parquet(table: pa.Table, uri: str) -> None:
    """Write to gs://bucket/key or a local path (folders are created)."""
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    if uri.startswith("gs://"):
        from google.cloud import storage

        bucket, _, key = uri.removeprefix("gs://").partition("/")
        storage.Client(project=settings.PROJECT).bucket(bucket).blob(key).upload_from_string(
            buf.getvalue(), content_type="application/vnd.apache.parquet")
    else:
        path = Path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.getvalue())
