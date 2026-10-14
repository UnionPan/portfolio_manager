"""Read daily bars and the universe (BigQuery or the local lake); write Parquet (GCS or local).

    data.daily_bars()                          # BigQuery pm_lake.bars_1d, stocks and ETFs
    data.daily_bars(start="2026-08-01")
    data.daily_bars(source="local")            # core.store's synced Parquet (no GCP)
    data.daily_bars(as_of="2026-10-12T150000Z", end="2026-10-09")   # as read then (core.bq: Versions)

BigQuery reads carry what they read in df.attrs["data_versions"]; local reads are unversioned.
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


def _local(df: pd.DataFrame, *tables: str) -> pd.DataFrame:
    df.attrs["data_versions"] = {t: bq.DataVersion(t, "local", "data/lake") for t in tables}
    return df


def daily_bars(*, start: str | dt.date | None = None, end: str | dt.date | None = None,
               source: str = "bigquery", as_of: str | dt.date | None = None) -> pd.DataFrame:
    """Official daily bars for every non-index symbol, sorted by symbol and date."""
    if source == "bigquery":
        return bq.daily_bars(start=start, end=end, as_of=as_of)
    if source == "local":
        from core import store

        con = store.duck()
        df = store.daily_bars(start=start, con=con)
        df = df.loc[df["asset_class"] != "index", bq.BAR_COLUMNS]
        uni = store.universe(con=con)
        if "history_start" in uni:
            from core import volmodels as vm

            df = vm.trim_history(df, uni.set_index("symbol")["history_start"])
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        if end is not None:
            df = df[df["date"] <= pd.Timestamp(end)]
        return _local(df.sort_values(["symbol", "date"]).reset_index(drop=True), "bars_1d", "universe")
    raise ValueError("source must be 'bigquery' or 'local'")


def universe(*, source: str = "bigquery", as_of: str | dt.date | None = None) -> pd.DataFrame:
    """symbol, sector (and name, asset_class) for the collection universe."""
    if source == "bigquery":
        return bq.universe(as_of=as_of)
    if source == "local":
        from core import store

        return _local(store.universe(con=store.duck())[["symbol", "sector"]], "universe")
    raise ValueError("source must be 'bigquery' or 'local'")


def earnings_events(*, source: str = "bigquery", as_of: str | dt.date | None = None) -> pd.DataFrame:
    """symbol, report_date, timing for every known earnings report."""
    if source == "bigquery":
        return bq.earnings_events(as_of=as_of)
    if source == "local":
        from core import store

        df = store.duck().execute("SELECT DISTINCT symbol, report_date, timing FROM earnings "
                                  "WHERE report_date IS NOT NULL").df()
        df["report_date"] = pd.to_datetime(df["report_date"]).astype("datetime64[ns]")
        return df
    raise ValueError("source must be 'bigquery' or 'local'")


def existing_files(uri: str) -> set[str]:
    """Parquet files under gs://bucket/prefix or a local folder, relative to it (dt=.../name.parquet)."""
    if uri.startswith("gs://"):
        from google.cloud import storage

        bucket, _, prefix = uri.removeprefix("gs://").partition("/")
        prefix = prefix.rstrip("/") + "/"
        blobs = storage.Client(project=settings.PROJECT).list_blobs(bucket, prefix=prefix)
        return {b.name.removeprefix(prefix) for b in blobs if b.name.endswith(".parquet")}
    root = Path(uri)
    return {str(p.relative_to(root)) for p in root.glob("dt=*/*.parquet")} if root.exists() else set()


def existing_sessions(uri: str) -> set[str]:
    """dt=YYYY-MM-DD partitions already written under gs://bucket/prefix or a local folder."""
    return {part.removeprefix("dt=") for name in existing_files(uri) for part in name.split("/")
            if part.startswith("dt=")}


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
