"""Cash dividends per symbol: ex-date and amount, from Yahoo Finance's chart API.

Robinhood's MCP tools have no dividend history, and total returns need it
(an ex-dividend day otherwise looks like a loss). Yahoo reports amounts per
share on today's share basis (adjusted for later splits), the same basis as
bars_1d, so a total return is (close + dividend) / previous close - 1.

The chart API is unofficial: if it starts refusing requests, the job fails
and the alarm says so; the previous table stays in place.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from datetime import UTC, date, datetime
from datetime import time as dtime
from typing import Any
from zoneinfo import ZoneInfo

from pm_pipeline.robinhood import TRANSIENT_ERRORS, Transport, urllib_transport

URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
ET = ZoneInfo("America/New_York")
RETRIES = 3
RETRY_STATUSES = (429, 500, 502, 503, 504)
HEADERS = {"User-Agent": "Mozilla/5.0 (portfolio-manager data pipeline)", "Accept": "application/json"}
_sleep = time.sleep  # tests replace this


class DividendsError(RuntimeError):
    pass


def yahoo_symbol(symbol: str) -> str:
    """Yahoo writes share classes with a dash: BRK.B -> BRK-B."""
    return symbol.replace(".", "-")


def _epoch(day: date) -> int:
    return int(datetime.combine(day, dtime(0, 0), tzinfo=UTC).timestamp())


def fetch_dividends(symbol: str, start: date, end: date, ingested_at: datetime,
                    transport: Transport = urllib_transport) -> list[dict[str, Any]]:
    """Every cash dividend with an ex-date in [start, end]."""
    qs = urllib.parse.urlencode({"period1": _epoch(start), "period2": _epoch(end) + 86400,
                                 "interval": "1d", "events": "div"})
    url = f"{URL.format(symbol=urllib.parse.quote(yahoo_symbol(symbol)))}?{qs}"
    status, raw = 0, b""
    for attempt in range(RETRIES + 1):
        try:
            status, _, raw = transport("GET", url, HEADERS, None)
        except TRANSIENT_ERRORS as e:
            status, raw = 0, repr(e).encode()
        if status == 200 or (status not in RETRY_STATUSES and status != 0):
            break
        if attempt < RETRIES:
            _sleep(2.0 * 2 ** attempt)
    if status != 200:
        raise DividendsError(f"{symbol}: HTTP {status} {raw[:160]!r}")
    chart = json.loads(raw).get("chart", {})
    if chart.get("error"):
        raise DividendsError(f"{symbol}: {chart['error']}")
    result = (chart.get("result") or [None])[0]
    if result is None:
        raise DividendsError(f"{symbol}: empty response")
    events = (result.get("events") or {}).get("dividends") or {}
    rows = []
    for ev in events.values():
        ex = datetime.fromtimestamp(int(ev["date"]), ET).date()
        if start <= ex <= end and ev.get("amount") is not None:
            rows.append({"symbol": symbol, "ex_date": ex, "amount": float(ev["amount"]),
                         "source": "yahoo", "ingested_at": ingested_at})
    return sorted(rows, key=lambda r: r["ex_date"])
