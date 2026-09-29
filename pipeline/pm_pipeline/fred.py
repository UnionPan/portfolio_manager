"""FRED observations with every vintage (ALFRED), for point-in-time features.

Macro series get revised: the CPI print you see today for March is not what
was published in April. Each row carries [realtime_start, realtime_end], the
window during which that value was the published one, so a backtest can ask
"what was known on date D" instead of peeking at later revisions.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any

import pyarrow as pa

from pm_pipeline.lake import MACRO_SCHEMA
from pm_pipeline.robinhood import TRANSIENT_ERRORS, Transport, urllib_transport

BASE = "https://api.stlouisfed.org/fred"
PAGE = 100_000        # FRED's maximum page size
MAX_VINTAGES = 1_900  # FRED rejects real-time windows spanning > 2,000 vintages
OPEN_END = date(9999, 12, 31)

# FRED ID -> what it is. Mirrors core.data.MACRO_SERIES plus volatility-relevant extras.
SERIES = {
    "VIXCLS": "CBOE VIX, daily close",
    "VXNCLS": "CBOE Nasdaq-100 volatility index",
    "OVXCLS": "CBOE crude oil volatility index",
    "DFF": "effective federal funds rate",
    "DGS3MO": "3-month Treasury yield",
    "DGS2": "2-year Treasury yield",
    "DGS10": "10-year Treasury yield",
    "T10Y2Y": "10y minus 2y Treasury spread",
    "T5YIE": "5-year breakeven inflation",
    "BAMLH0A0HYM2": "ICE BofA US high-yield OAS",
    "DTWEXBGS": "broad trade-weighted dollar",
    "DCOILWTICO": "WTI crude oil spot",
    "NFCI": "Chicago Fed financial conditions (weekly)",
    "STLFSI4": "St. Louis Fed financial stress (weekly)",
    "ICSA": "initial jobless claims (weekly)",
    "PAYEMS": "nonfarm payrolls (monthly)",
    "UNRATE": "unemployment rate (monthly)",
    "CPIAUCSL": "CPI, all urban (monthly)",
    "CPILFESL": "core CPI (monthly)",
    "GDPC1": "real GDP (quarterly)",
}


class FredError(RuntimeError):
    pass


RETRIES = 3                  # FRED returns occasional 502s; retry each request
RETRY_STATUSES = (429, 500, 502, 503, 504)
_sleep = time.sleep          # tests replace this


@lru_cache(maxsize=65_536)
def _date(s: str) -> date | None:
    # Cached: the same vintage dates repeat across hundreds of thousands of rows
    # (weekly indexes like NFCI revise their whole history every week).
    # FRED's open-ended vintage end is 9999-12-31, which Athena/Arrow handle fine.
    return date.fromisoformat(s) if s else None


def _get(path: str, params: dict[str, Any], series_id: str,
         transport: Transport) -> dict[str, Any]:
    qs = urllib.parse.urlencode({**params, "file_type": "json"})
    for attempt in range(RETRIES + 1):
        try:
            status, _, raw = transport("GET", f"{BASE}/{path}?{qs}",
                                       {"Accept": "application/json"}, None)
        except TRANSIENT_ERRORS as e:
            status, raw = 0, repr(e).encode()
        if status == 200:
            return json.loads(raw)
        if status not in (0, *RETRY_STATUSES) or attempt == RETRIES:
            # never echo the URL: it carries the API key
            raise FredError(f"{series_id}: HTTP {status or 'error'} after {attempt + 1} "
                            f"tries: {raw[:200]!r}")
        _sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def vintage_dates(series_id: str, api_key: str,
                  transport: Transport = urllib_transport) -> list[date]:
    """Every date on which FRED published a new version of the series."""
    out: list[date] = []
    while True:
        body = _get("series/vintagedates", {"series_id": series_id, "api_key": api_key,
                                            "limit": 10_000, "offset": len(out)},
                    series_id, transport)
        page = body.get("vintage_dates", [])
        out.extend(date.fromisoformat(d) for d in page)
        if not page or len(out) >= int(body.get("count", 0)):
            return out


def _windows(vintages: list[date], per_window: int) -> list[tuple[date, date]]:
    """Split the real-time axis into windows holding at most `per_window` vintages."""
    if not vintages:
        return [(date(1776, 7, 4), OPEN_END)]
    starts = vintages[::per_window]
    ends = [nxt - timedelta(days=1) for nxt in starts[1:]] + [OPEN_END]
    return list(zip(starts, ends, strict=True))


# (date, value, realtime_start, realtime_end): tuples keep 400k-row series small
Row = tuple[date, float | None, date, date]


def _merge_split_periods(rows: list[Row]) -> list[Row]:
    """Windows clip each value's real-time period at their edges; join the pieces."""
    rows.sort(key=lambda r: (r[0], r[2]))
    merged: list[Row] = []
    for r in rows:
        prev = merged[-1] if merged else None
        if (prev and prev[0] == r[0] and prev[1] == r[1]
                and prev[3] >= r[2] - timedelta(days=1)):
            merged[-1] = (prev[0], prev[1], prev[2], max(prev[3], r[3]))
        else:
            merged.append(r)
    return merged


def fetch_series(series_id: str, api_key: str, observation_start: str = "2000-01-01",
                 transport: Transport = urllib_transport,
                 ingested_at: datetime | None = None) -> pa.Table:
    """All observations since `observation_start`, each with the real-time
    period during which that value was the published one (MACRO_SCHEMA)."""
    ingested_at = ingested_at or datetime.now(UTC)
    windows = _windows(vintage_dates(series_id, api_key, transport), MAX_VINTAGES)
    rows: list[Row] = []
    for rt_start, rt_end in windows:
        offset = 0
        while True:
            body = _get("series/observations", {
                "series_id": series_id, "api_key": api_key,
                "observation_start": observation_start,
                "realtime_start": rt_start.isoformat(), "realtime_end": rt_end.isoformat(),
                "limit": PAGE, "offset": offset,
            }, series_id, transport)
            obs = body.get("observations", [])
            rows.extend(
                (_date(o["date"]), None if o["value"] in (".", "") else float(o["value"]),
                 _date(o["realtime_start"]), _date(o["realtime_end"]))
                for o in obs)
            offset += len(obs)
            if not obs or offset >= int(body.get("count", 0)):
                break
    merged = _merge_split_periods(rows)
    del rows
    n = len(merged)
    cols = list(zip(*merged, strict=True)) if merged else [[], [], [], []]
    return pa.table({
        "series_id": pa.array([series_id] * n, pa.string()),
        "date": pa.array(cols[0], pa.date32()),
        "value": pa.array(cols[1], pa.float64()),
        "realtime_start": pa.array(cols[2], pa.date32()),
        "realtime_end": pa.array(cols[3], pa.date32()),
        "ingested_at": pa.array([ingested_at] * n, MACRO_SCHEMA.field("ingested_at").type),
    }, schema=MACRO_SCHEMA)
