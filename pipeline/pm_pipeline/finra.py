"""FINRA consolidated short interest: shares sold short per stock, twice a month.

    rows = fetch_short_interest(["NVDA", "OKTA"], date(2017, 1, 1), date(2026, 10, 14), now)

The public Query API needs no key. A settlement date's figures are published about a
week later (FINRA's dissemination schedule), so a backtest may only use them from then
on; the table keeps the settlement date, and `ingested_at` shows when a row was seen.
FINRA revises figures now and then (revision_flag); the nightly rewrite keeps the
replaced table under history/ when that happens.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from typing import Any

from pm_pipeline import net
from pm_pipeline.robinhood import Transport, urllib_transport

URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
HEADERS = {"Content-Type": "application/json", "Accept": "application/json"}
PAGE = 5000         # the API's largest page
WINDOW_DAYS = 180   # one query per window: a multi-year query for the whole universe times out


def _int(v: Any) -> int | None:
    return None if v is None else int(v)


def _float(v: Any) -> float | None:
    return None if v is None else float(v)


def fetch_short_interest(symbols: list[str], start: date, end: date, ingested_at: datetime,
                         transport: Transport = urllib_transport) -> list[dict[str, Any]]:
    """Every settlement date in [start, end] for `symbols`, one row per symbol and date."""
    rows = []
    while start <= end:
        last = min(end, start + timedelta(days=WINDOW_DAYS - 1))
        rows += _fetch_window(symbols, start, last, ingested_at, transport)
        start = last + timedelta(days=1)
    return rows


def _fetch_window(symbols: list[str], start: date, end: date, ingested_at: datetime,
                  transport: Transport) -> list[dict[str, Any]]:
    rows, offset = [], 0
    while True:
        query = {"limit": PAGE, "offset": offset,
                 "domainFilters": [{"fieldName": "symbolCode", "values": symbols}],
                 "dateRangeFilters": [{"fieldName": "settlementDate", "startDate": start.isoformat(),
                                       "endDate": end.isoformat()}]}
        page = json.loads(net.fetch(URL, method="POST", headers=HEADERS, body=json.dumps(query).encode(),
                                    transport=transport) or b"[]")
        rows += [{"symbol": r["symbolCode"], "settlement_date": date.fromisoformat(r["settlementDate"]),
                  "short_shares": _int(r.get("currentShortPositionQuantity")),
                  "previous_short_shares": _int(r.get("previousShortPositionQuantity")),
                  "avg_daily_volume": _int(r.get("averageDailyVolumeQuantity")),
                  "days_to_cover": _float(r.get("daysToCoverQuantity")),
                  "change_pct": _float(r.get("changePercent")),
                  "revision_flag": r.get("revisionFlag"), "split_flag": r.get("stockSplitFlag"),
                  "source": "finra", "ingested_at": ingested_at} for r in page]
        if len(page) < PAGE:
            return rows
        offset += PAGE
