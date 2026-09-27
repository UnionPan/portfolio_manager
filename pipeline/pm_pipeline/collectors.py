"""Turn Robinhood MCP tool responses into lake rows.

Pure functions over an `McpClient`-like object (anything with
`call_tool(name, arguments) -> dict`), so they are tested offline with fakes.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import UTC, date, datetime
from typing import Any, Protocol

from pm_pipeline.market import parse_ts, rfc3339, session_window_utc

log = logging.getLogger(__name__)

SOURCE = "robinhood"
BARS_BATCH = 10     # get_equity_historicals / get_index_historicals: max 10 per call
QUOTES_BATCH = 20   # get_equity_quotes: closes are dropped above 20 (we don't need them)


class ToolCaller(Protocol):
    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


def _chunks(items: list[str], n: int) -> Iterator[list[str]]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _float(v: Any) -> float | None:
    return None if v in (None, "") else float(v)


def _bar_rows(symbol: str, bars: list[dict[str, Any]], start: datetime, end: datetime,
              asset_class: str, ingested_at: datetime) -> list[dict[str, Any]]:
    rows = []
    for b in bars:
        if b.get("interpolated"):  # gap fill: no information
            continue
        ts = parse_ts(b["begins_at"])
        if ts is None or not (start <= ts < end):
            continue
        # equity bars carry *_price fields, index bars carry *_value fields
        sfx = "_price" if "open_price" in b else "_value"
        rows.append({
            "symbol": symbol,
            "ts": ts,
            "open": float(b["open" + sfx]),
            "high": float(b["high" + sfx]),
            "low": float(b["low" + sfx]),
            "close": float(b["close" + sfx]),
            "volume": int(float(b.get("volume") or 0)),
            "session": b.get("session", "reg"),
            "asset_class": asset_class,
            "source": SOURCE,
            "ingested_at": ingested_at,
        })
    return rows


def fetch_equity_bars(client: ToolCaller, symbols: list[str], day: date,
                      ingested_at: datetime | None = None) -> tuple[list[dict], list[str]]:
    """1-minute regular-session bars for stocks/ETFs on `day`.

    Prices are raw (adjustment_type='none'): the value as it traded that day.
    Returns (rows, symbols that came back with no real bars).
    """
    start, end = session_window_utc(day)
    ingested_at = ingested_at or datetime.now(UTC)
    rows: list[dict] = []
    empty: list[str] = []
    for batch in _chunks(symbols, BARS_BATCH):
        data = client.call_tool("get_equity_historicals", {
            "symbols": batch, "start_time": rfc3339(start), "end_time": rfc3339(end),
            "interval": "minute", "bounds": "regular", "adjustment_type": "none",
        })["data"]
        seen = set()
        for res in data.get("results", []):
            sym = res["symbol"].upper()
            seen.add(sym)
            got = _bar_rows(sym, res.get("bars", []), start, end, "stock", ingested_at)
            if not got:
                empty.append(sym)
            rows.extend(got)
        empty.extend(s for s in batch if s not in seen)
    return rows, empty


def resolve_index_ids(client: ToolCaller, symbols: list[str]) -> dict[str, str]:
    if not symbols:
        return {}
    data = client.call_tool("get_indexes", {"symbols": ",".join(symbols)})["data"]
    return {i["symbol"].upper(): i["id"] for i in data.get("indexes", [])}


def fetch_index_bars(client: ToolCaller, symbols: list[str], day: date,
                     ingested_at: datetime | None = None) -> tuple[list[dict], list[str]]:
    """1-minute bars for market indexes (VIX, SPX, NDX), volume 0."""
    ids = resolve_index_ids(client, symbols)
    missing = [s for s in symbols if s not in ids]
    if not ids:
        return [], missing
    by_id = {v: k for k, v in ids.items()}
    start, end = session_window_utc(day)
    ingested_at = ingested_at or datetime.now(UTC)
    rows: list[dict] = []
    for batch in _chunks(list(ids.values()), BARS_BATCH):
        data = client.call_tool("get_index_historicals", {
            "instrument_ids": batch, "start_time": rfc3339(start), "end_time": rfc3339(end),
            "interval": "minute",
        })["data"]
        for res in data.get("results", []):
            sym = (res.get("symbol") or by_id.get(res.get("instrument_id", ""), "")).upper()
            if not sym:
                continue
            got = _bar_rows(sym, res.get("bars", []), start, end, "index", ingested_at)
            if not got:
                missing.append(sym)
            rows.extend(got)
    return rows, missing


def fetch_quotes(client: ToolCaller, symbols: list[str],
                 snapshot_ts: datetime) -> tuple[list[dict], list[str]]:
    """Current bid/ask/last for `symbols`, stamped with `snapshot_ts`."""
    rows: list[dict] = []
    missing: list[str] = []
    for batch in _chunks(symbols, QUOTES_BATCH):
        data = client.call_tool("get_equity_quotes", {"symbols": batch})["data"]
        seen = set()
        for res in data.get("results", []):
            q = res.get("quote") or {}
            sym = (q.get("symbol") or "").upper()
            if not sym:
                continue
            seen.add(sym)
            prev_date = q.get("previous_close_date")
            rows.append({
                "snapshot_ts": snapshot_ts,
                "symbol": sym,
                "bid": _float(q.get("bid_price")),
                "ask": _float(q.get("ask_price")),
                "last_trade_price": _float(q.get("last_trade_price")),
                "last_trade_ts": parse_ts(q.get("venue_last_trade_time")),
                "bid_ts": parse_ts(q.get("venue_bid_time")),
                "ask_ts": parse_ts(q.get("venue_ask_time")),
                "previous_close": _float(q.get("previous_close")),
                "previous_close_date": date.fromisoformat(prev_date) if prev_date else None,
                "state": q.get("state"),
                "source": SOURCE,
            })
        missing.extend(s for s in batch if s not in seen)
    return rows, missing


def market_is_live(quote_rows: list[dict], now: datetime, max_age_s: float = 900) -> bool:
    """True if any symbol printed a regular-session trade in the last `max_age_s`.
    False on holidays and before the open, when last_trade_ts is yesterday's."""
    stamps = [r["last_trade_ts"] for r in quote_rows if r.get("last_trade_ts")]
    return any((now - ts).total_seconds() <= max_age_s for ts in stamps)
