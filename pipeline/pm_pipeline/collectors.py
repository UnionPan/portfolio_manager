"""Turn Robinhood MCP tool responses into lake rows.

Pure functions over an `McpClient`-like object (anything with
`call_tool(name, arguments) -> dict`), so they are tested offline with fakes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

from pm_pipeline.market import parse_ts, rfc3339, session_window_utc

log = logging.getLogger(__name__)

SOURCE = "robinhood"
BARS_BATCH = 10     # get_equity_historicals / get_index_historicals: max 10 per call
QUOTES_BATCH = 20   # get_equity_quotes: closes are dropped above 20 (we don't need them)
RATINGS_BATCH = 75  # get_equity_analyst_ratings: max 75 per call
INDEX_WINDOW_DAYS = 730  # get_index_historicals rejects day-bar ranges over ~1,000 days


class ToolCaller(Protocol):
    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


def chunks(items: list[str], n: int) -> Iterator[list[str]]:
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
    for batch in chunks(symbols, BARS_BATCH):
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
    for batch in chunks(list(ids.values()), BARS_BATCH):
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


def fetch_quotes(client: ToolCaller, symbols: list[str], snapshot_ts: datetime,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC),
                 ) -> tuple[list[dict], list[str]]:
    """Current bid/ask/last for `symbols`.

    `snapshot_ts` is the scheduled slot (for grouping); `observed_at` is when
    each batch's response actually arrived, which is the time the data is
    known as of. Use `observed_at` for point-in-time joins.
    """
    rows: list[dict] = []
    missing: list[str] = []
    for batch in chunks(symbols, QUOTES_BATCH):
        data = client.call_tool("get_equity_quotes", {"symbols": batch})["data"]
        observed_at = now()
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
                "observed_at": observed_at,
            })
        missing.extend(s for s in batch if s not in seen)
    return rows, missing


def market_is_live(quote_rows: list[dict], now: datetime, max_age_s: float = 900) -> bool:
    """True if any symbol printed a regular-session trade in the last `max_age_s`.
    False on holidays and before the open, when last_trade_ts is yesterday's."""
    stamps = [r["last_trade_ts"] for r in quote_rows if r.get("last_trade_ts")]
    return any((now - ts).total_seconds() <= max_age_s for ts in stamps)


# ---------------------------------------------------------------------- #
# Daily bars (official close and consolidated volume)
# ---------------------------------------------------------------------- #


def _daily_rows(symbol: str, bars: list[dict[str, Any]], asset_class: str, adjustment: str,
                ingested_at: datetime) -> list[dict[str, Any]]:
    rows = []
    for b in bars:
        if b.get("interpolated"):
            continue
        sfx = "_price" if "open_price" in b else "_value"
        rows.append({
            "symbol": symbol,
            "date": date.fromisoformat(b["begins_at"][:10]),
            "open": float(b["open" + sfx]),
            "high": float(b["high" + sfx]),
            "low": float(b["low" + sfx]),
            "close": float(b["close" + sfx]),
            "volume": int(float(b.get("volume") or 0)),
            "asset_class": asset_class,
            "adjustment": adjustment,
            "source": SOURCE,
            "ingested_at": ingested_at,
        })
    return rows


def fetch_daily_bars(client: ToolCaller, symbols: list[str], start: date, end: date,
                     ingested_at: datetime | None = None) -> tuple[list[dict], list[str]]:
    """Split-adjusted daily bars for stocks/ETFs over [start, end]: the official
    close and consolidated volume (unlike the 1-minute bars' partial volume)."""
    ingested_at = ingested_at or datetime.now(UTC)
    rows: list[dict] = []
    empty: list[str] = []
    for batch in chunks(symbols, BARS_BATCH):
        data = client.call_tool("get_equity_historicals", {
            "symbols": batch, "start_time": f"{start.isoformat()}T00:00:00Z",
            "end_time": f"{end.isoformat()}T23:59:59Z", "interval": "day",
            "bounds": "regular", "adjustment_type": "split",
        })["data"]
        seen = set()
        for res in data.get("results", []):
            sym = res["symbol"].upper()
            seen.add(sym)
            got = _daily_rows(sym, res.get("bars", []), "stock", "split", ingested_at)
            if not got:
                empty.append(sym)
            rows.extend(got)
        empty.extend(s for s in batch if s not in seen)
    return rows, empty


def fetch_index_daily_bars(client: ToolCaller, symbols: list[str], start: date, end: date,
                           ingested_at: datetime | None = None) -> tuple[list[dict], list[str]]:
    ids = resolve_index_ids(client, symbols)
    missing = [s for s in symbols if s not in ids]
    by_id = {v: k for k, v in ids.items()}
    ingested_at = ingested_at or datetime.now(UTC)
    rows: list[dict] = []
    for batch in chunks(list(ids.values()), BARS_BATCH):
        # Index history is served as calendar-day bars and a request may span
        # only ~1,000 of them ("granularity too small"), so walk in windows.
        w_start = start
        while w_start <= end:
            w_end = min(end, w_start + timedelta(days=INDEX_WINDOW_DAYS - 1))
            data = client.call_tool("get_index_historicals", {
                "instrument_ids": batch, "start_time": f"{w_start.isoformat()}T00:00:00Z",
                "end_time": f"{w_end.isoformat()}T23:59:59Z", "interval": "day",
            })["data"]
            for res in data.get("results", []):
                sym = (res.get("symbol") or by_id.get(res.get("instrument_id", ""), "")).upper()
                if sym:
                    rows.extend(_daily_rows(sym, res.get("bars", []), "index", "none", ingested_at))
            w_start = w_end + timedelta(days=1)
    return rows, missing


# ---------------------------------------------------------------------- #
# Earnings dates
# ---------------------------------------------------------------------- #

CALENDAR_AHEAD_DAYS = 31   # the calendar tool's maximum window
CALENDAR_BACK_DAYS = 7     # re-read the past week to pick up actual EPS


def _earnings_row(e: dict[str, Any], source: str, ingested_at: datetime) -> dict[str, Any] | None:
    report = e.get("report") or {}
    if not report.get("date") or e.get("year") is None or e.get("quarter") is None:
        return None
    eps = e.get("eps") or {}
    return {
        "symbol": e["symbol"].upper(),
        "fiscal_year": int(e["year"]),
        "fiscal_quarter": int(e["quarter"]),
        "report_date": date.fromisoformat(report["date"]),
        "timing": report.get("timing"),
        "verified": report.get("verified"),
        "eps_estimate": _float(eps.get("estimate")),
        "eps_actual": _float(eps.get("actual")),
        "source": source,
        "ingested_at": ingested_at,
    }


def dedupe_earnings(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (symbol, fiscal year, quarter). The calendar sometimes lists
    a report twice; prefer a verified entry, then one with an actual EPS, then
    the later one."""
    best: dict[tuple, dict] = {}
    for r in rows:
        k = (r["symbol"], r["fiscal_year"], r["fiscal_quarter"])
        cur = best.get(k)
        rank = (bool(r["verified"]), r["eps_actual"] is not None)
        if cur is None or rank >= (bool(cur["verified"]), cur["eps_actual"] is not None):
            best[k] = r
    return sorted(best.values(), key=lambda r: (r["symbol"], r["report_date"]))


def fetch_earnings_calendar(client: ToolCaller, symbols: set[str], today: date,
                            ingested_at: datetime | None = None) -> list[dict[str, Any]]:
    """Reports from the past week through the next 31 days, for `symbols` only."""
    ingested_at = ingested_at or datetime.now(UTC)
    rows = []
    for days in (CALENDAR_AHEAD_DAYS, -CALENDAR_BACK_DAYS):
        data = client.call_tool("get_earnings_calendar", {
            "start_date": today.isoformat(), "days": days, "filter": "high_market_cap",
        })["data"]
        for e in data.get("results", []):
            if e.get("symbol", "").upper() in symbols:
                row = _earnings_row(e, "calendar", ingested_at)
                if row:
                    rows.append(row)
    return dedupe_earnings(rows)


def fetch_earnings_history(client: ToolCaller, symbols: list[str],
                           ingested_at: datetime | None = None) -> list[dict[str, Any]]:
    """The trailing 8 quarters plus the next one, one symbol per call."""
    ingested_at = ingested_at or datetime.now(UTC)
    rows = []
    for sym in symbols:
        data = client.call_tool("get_earnings_results", {"symbol": sym})["data"]
        for e in data.get("results", []):
            row = _earnings_row(e, "history", ingested_at)
            if row:
                rows.append(row)
    return dedupe_earnings(rows)


def _int(v: Any) -> int | None:
    return None if v in (None, "") else int(v)


def fetch_analyst_ratings(client: ToolCaller, symbols: list[str], today: date,
                          ingested_at: datetime) -> list[dict[str, Any]]:
    """Today's buy/hold/sell counts and price targets; symbols without coverage are left out."""
    rows = []
    for batch in chunks(symbols, RATINGS_BATCH):
        data = client.call_tool("get_equity_analyst_ratings", {"symbols": batch})["data"]
        for r in data.get("results", []):
            rating = r.get("ratings")
            if not rating:
                continue
            rows.append({
                "symbol": r["symbol"].upper(), "snapshot_date": today,
                "buy": _int(rating.get("num_buy_ratings")), "hold": _int(rating.get("num_hold_ratings")),
                "sell": _int(rating.get("num_sell_ratings")),
                "target_high": _float(rating.get("high_price_target")),
                "target_low": _float(rating.get("low_price_target")),
                "target_mean": _float(rating.get("mean_price_target")),
                "updated_at": parse_ts(rating.get("updated_at")),
                "source": SOURCE, "ingested_at": ingested_at,
            })
    return rows
