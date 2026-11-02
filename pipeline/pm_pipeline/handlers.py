"""Lambda entry points. One job each, all idempotent.

    token_keeper   daily 08:00 ET   renew the Robinhood session if < N days left,
                                     then check the last session's data is complete
    collect_quotes every 5 min RTH  bid/ask/last snapshot for the universe
    end_of_day     16:30 ET         1-minute bars (stocks, ETFs, indexes), merge
                                     the day's quote snapshots, universe snapshot
    daily_history  07:00 ET Tue-Sat official daily bars since 2016 (rewritten) through
                                     the previous session, and an earnings snapshot
    macro          18:00 ET         FRED series with all vintages
    dividends      06:30 ET Tue-Sat cash dividends since 2016 (Yahoo)
    fundamentals   Sat 05:00 ET     every XBRL fact in the stocks' SEC filings (append-only)
    insider_trades 06:45 ET Tue-Sat Form 4 transactions filed in the past week (append-only)
    short_interest 07:15 ET Tue-Sat FINRA short interest, the last 120 days refetched
    analyst_ratings 18:15 ET Mon-Fri today's analyst ratings and price targets (Robinhood)
    account_snapshot Mon 07:00 ET   the account's positions, cash and maintenance ratios,
                                     overwriting account/latest.json (no history)

Events are optional overrides, handy for backfills and tests:
    end_of_day      {"dates": ["2026-09-24"]} or {"backfill_days": 25}
    collect_quotes  {"force": true, "dry_run": true, "prefix": "_test/quotes"}
    token_keeper    {"force_refresh": true}
    daily_history   {"earnings_history": true}   (also runs automatically the first time)
    macro           {"series": ["VIXCLS"]}
    fundamentals    {"symbols": ["NVDA"]}
    insider_trades  {"quarters": ["2016q1", ...]} (history from SEC's bulk files) or {"since": "2026-07-01"}
    short_interest  {"start": "2017-01-01"}
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from pm_pipeline import account, audit, collectors, finra, fred, lake, net, sec
from pm_pipeline import dividends as divs
from pm_pipeline.market import is_regular_session, now_et, parse_ts, weekdays_back
from pm_pipeline.robinhood import (
    McpClient,
    RobinhoodAuthError,
    TokenStore,
    Transport,
    refresh,
    urllib_transport,
)
from pm_pipeline.universe import Instrument, index_symbols, load_universe, tradable_symbols

log = logging.getLogger()
log.setLevel(logging.INFO)


class DataFreshnessError(RuntimeError):
    """The last session's data is missing or incomplete: raised so the alarm fires."""


# Completeness thresholds for the token keeper's daily check
MIN_SYMBOL_COVERAGE = 0.95   # share of stocks/ETFs that must have bars
MIN_SESSION_BARS = 200       # SPY minute bars; a 13:00 half-day close has 210
MIN_SNAPSHOT_COVERAGE = 0.8  # quote snapshots vs. one per 5 minutes of session
DAILY_FROM = date(2016, 1, 1)
MAX_DAILY_SHRINK = 0.9       # never replace bars_1d with a table under 90% of its size


@dataclass
class Deps:
    lake: lake.Lake
    tokens: TokenStore
    mcp_factory: Callable[[str], Any]
    fred_key: Callable[[], str]
    universe: list[Instrument]
    clock: Callable[[], datetime]
    refresh_below_s: float
    refresh_fn: Callable = refresh
    http: Transport = urllib_transport   # plain HTTP (Yahoo, SEC, FINRA)
    sec_contact: str = ""                # SEC wants a contact in the User-Agent


@lru_cache(maxsize=1)
def _default_deps() -> Deps:
    import boto3

    ssm = boto3.client("ssm")
    fred_param = os.environ["FRED_KEY_PARAMETER"]
    return Deps(
        lake=lake.Lake(os.environ["DATA_BUCKET"], boto3.client("s3")),
        tokens=TokenStore(os.environ["TOKEN_PARAMETER"], ssm),
        mcp_factory=lambda token: McpClient(token),
        fred_key=lambda: ssm.get_parameter(Name=fred_param, WithDecryption=True)[
            "Parameter"]["Value"],
        universe=load_universe(),
        clock=lambda: datetime.now(UTC),
        refresh_below_s=float(os.environ.get("REFRESH_BELOW_DAYS", "2")) * 86400,
        sec_contact=os.environ["SEC_CONTACT"],
    )


# Tests replace this with a factory returning fakes.
deps_factory: Callable[[], Deps] = _default_deps


def _client(d: Deps) -> Any:
    state = d.tokens.load()
    if state.seconds_left(d.clock().timestamp()) <= 0:
        raise RobinhoodAuthError(
            "Robinhood access token expired: the token keeper has not renewed it. "
            "Run scripts/pipeline_setup.py login."
        )
    client = d.mcp_factory(state.access_token)
    client.initialize()
    return client


# ---------------------------------------------------------------------- #
# token_keeper
# ---------------------------------------------------------------------- #


def token_keeper(event: dict | None, context: Any = None) -> dict[str, Any]:
    event = event or {}
    d = deps_factory()
    now = d.clock()
    state = d.tokens.load()
    before_s = state.seconds_left(now.timestamp())
    refreshed = False
    if event.get("force_refresh") or before_s < d.refresh_below_s:
        state = d.refresh_fn(state)
        d.tokens.save(state)  # save first: the old refresh token is now dead
        refreshed = True
    client = d.mcp_factory(state.access_token)
    client.initialize()
    last_session = _last_completed_session(client, now)

    problems = _data_problems(d.lake, last_session, tradable_symbols(d.universe))
    result = {
        "refreshed": refreshed,
        "days_left_before": round(before_s / 86400, 2),
        "days_left": round(state.seconds_left(now.timestamp()) / 86400, 2),
        "last_session": last_session.isoformat(),
        "freshness_problems": problems,
    }
    log.info("token_keeper %s", result)
    if problems:
        raise DataFreshnessError("; ".join(problems))
    return result


def _last_completed_session(client: Any, now: datetime) -> date:
    """The ET date of SPY's last regular-session trade, minus today while the
    session is still open. (quote.previous_close_date lags one session on
    weekends, so it is not used.)"""
    spy = client.call_tool("get_equity_quotes", {"symbols": ["SPY"]})
    last_trade = parse_ts(spy["data"]["results"][0]["quote"]["venue_last_trade_time"])
    session = now_et(last_trade).date()
    if session == now_et(now).date() and is_regular_session(now):
        session = max(d for d in weekdays_back(session, 2) if d < session)
    return session


def _data_problems(lk: lake.Lake, session: date, tradable: list[str]) -> list[str]:
    """Check that `session` landed and is complete. Tables that have not started
    collecting yet (no data before `session`) are skipped."""
    problems: list[str] = []
    need = MIN_SYMBOL_COVERAGE * len(tradable)
    spy_bars = None

    days = lk.partitions(lake.BARS)
    if any(d < session for d in days):
        if session not in days:
            problems.append(f"bars_1m has no partition for {session}")
        else:
            key = lake.partition_prefix(lake.BARS, session) + "bars.parquet"
            syms = lk.get(key, columns=["symbol"]).column("symbol").to_pylist()
            covered = len(set(syms) & set(tradable))
            if covered < need:
                problems.append(f"bars_1m {session}: only {covered}/{len(tradable)} symbols")
            if "SPY" in tradable:
                spy_bars = syms.count("SPY")
                if spy_bars < MIN_SESSION_BARS:
                    problems.append(f"bars_1m {session}: SPY has only {spy_bars} minute bars")

    qdays = lk.partitions(lake.QUOTES)
    if any(d < session for d in qdays):
        if session not in qdays:
            problems.append(f"quotes has no partition for {session}")
        else:
            snaps: set = set()
            for key in lk.keys(lake.partition_prefix(lake.QUOTES, session)):
                snaps.update(lk.get(key, columns=["snapshot_ts"]).column("snapshot_ts").to_pylist())
            expected = (spy_bars or 390) // 5
            if len(snaps) < MIN_SNAPSHOT_COVERAGE * expected:
                problems.append(f"quotes {session}: only {len(snaps)} of ~{expected} snapshots")

    if lk.exists(lake.DAILY_FILE):
        t = lk.get(lake.DAILY_FILE, columns=["symbol", "date"])
        dates = t.column("date").to_pylist()
        on_day = {s for s, d_ in zip(t.column("symbol").to_pylist(), dates, strict=True)
                  if d_ == session}
        covered = len(on_day & set(tradable))
        if covered < need:
            problems.append(f"bars_1d {session}: only {covered}/{len(tradable)} symbols")

    edays = lk.partitions(lake.EARNINGS)
    if edays and max(edays) < session:
        problems.append(f"earnings: newest snapshot is {max(edays)}, older than {session}")
    return problems


# ---------------------------------------------------------------------- #
# collect_quotes
# ---------------------------------------------------------------------- #


def collect_quotes(event: dict | None, context: Any = None) -> dict[str, Any]:
    event = event or {}
    d = deps_factory()
    now = d.clock().replace(second=0, microsecond=0)
    force = bool(event.get("force"))
    if not force and not is_regular_session(now):
        return {"skipped": "outside the regular session"}

    client = _client(d)
    rows, missing = collectors.fetch_quotes(client, tradable_symbols(d.universe), now)
    if not force and not collectors.market_is_live(rows, now):
        return {"skipped": "market closed (no trades in the last 15 minutes)", "quotes": len(rows)}

    day = now_et(now).date()
    prefix = event.get("prefix", lake.QUOTES)
    key = f"{prefix}/dt={day.isoformat()}/{now_et(now):%H%M}.parquet"
    result = {"key": key, "quotes": len(rows), "missing": missing, "calls": client.calls}
    if event.get("dry_run"):
        result["dry_run"] = True
        result["sample"] = {k: str(v) for k, v in rows[0].items()} if rows else None
    else:
        result["bytes"] = d.lake.put(key, lake.to_table(rows, lake.QUOTES_SCHEMA))
    log.info("collect_quotes %s", {k: v for k, v in result.items() if k != "sample"})
    return result


# ---------------------------------------------------------------------- #
# end_of_day
# ---------------------------------------------------------------------- #


def _days_from_event(event: dict, today: date) -> list[date]:
    if event.get("dates"):
        return sorted(date.fromisoformat(s) for s in event["dates"])
    if event.get("backfill_days"):
        return weekdays_back(today, int(event["backfill_days"]))
    return [today]


def end_of_day(event: dict | None, context: Any = None) -> dict[str, Any]:
    event = event or {}
    d = deps_factory()
    now = d.clock()
    today = now_et(now).date()
    days = _days_from_event(event, today)
    client = _client(d)
    tradable = tradable_symbols(d.universe)
    indexes = index_symbols(d.universe)

    per_day = {}
    for day in days:
        eq_rows, eq_empty = collectors.fetch_equity_bars(client, tradable, day, now)
        # A session is a day stocks traded. Indexes alone don't count: CBOE
        # publishes VIX on some exchange holidays (e.g. Labor Day).
        ix_rows, ix_empty = (collectors.fetch_index_bars(client, indexes, day, now)
                             if eq_rows else ([], []))
        rows = eq_rows + ix_rows
        info: dict[str, Any] = {"bars": len(rows)}
        if rows:
            key = lake.partition_prefix(lake.BARS, day) + "bars.parquet"
            info["bytes"] = d.lake.put(key, lake.to_table(rows, lake.BARS_SCHEMA))
            info["symbols"] = len({r["symbol"] for r in rows})
            info["no_bars"] = sorted(set(eq_empty + ix_empty))
        else:
            info["note"] = "no session (holiday, weekend, or outside Robinhood's history)"
        info["quotes_compacted"] = compact_quotes(d.lake, day)
        per_day[day.isoformat()] = info

    universe = _universe_table(d.universe, today)
    key = f"{lake.UNIVERSE}/universe.parquet"
    prev = lake.conform(d.lake.get(key), lake.UNIVERSE_SCHEMA) if d.lake.exists(key) else None
    d.lake.keep_if_changed(lake.UNIVERSE, prev, universe, now)
    d.lake.put(key, universe)
    result = {"days": per_day, "calls": client.calls}
    log.info("end_of_day %s", {k: {kk: vv for kk, vv in v.items() if kk != "no_bars"}
                              for k, v in per_day.items()})
    return result


def compact_quotes(lk: lake.Lake, day: date) -> int:
    """Merge a day's 5-minute snapshot files into quotes.parquet. Returns the
    number of snapshot files merged (0 if there was nothing new)."""
    prefix = lake.partition_prefix(lake.QUOTES, day)
    keys = lk.keys(prefix)
    daily_key = prefix + lake.QUOTES_DAILY_FILE
    snapshots = [k for k in keys if k != daily_key]
    if not snapshots:
        return 0
    tables = [lake.conform(lk.get(k), lake.QUOTES_SCHEMA) for k in keys]
    merged = pa.concat_tables(tables)
    # de-duplicate (snapshot_ts, symbol), keeping the last copy
    seen: dict[tuple, int] = {}
    snap = merged.column("snapshot_ts").to_pylist()
    sym = merged.column("symbol").to_pylist()
    for i, k in enumerate(zip(snap, sym, strict=True)):
        seen[k] = i
    merged = merged.take(sorted(seen.values(), key=lambda i: (snap[i], sym[i])))
    lk.put(daily_key, merged)
    lk.delete(snapshots)
    return len(snapshots)


def _universe_table(universe: list[Instrument], today: date) -> pa.Table:
    return lake.to_table([{
        "symbol": i.symbol, "name": i.name, "asset_class": i.asset_class,
        "sector": i.sector, "reason": i.reason, "snapshot_date": today, "history_start": i.history_start,
        "industry": i.industry or None, "theme": i.theme or None,
    } for i in universe], lake.UNIVERSE_SCHEMA)


# ---------------------------------------------------------------------- #
# daily_history
# ---------------------------------------------------------------------- #


class DailyBarsNotPublishedError(RuntimeError):
    """Robinhood has not published the last session's daily bar yet."""


class HistoryChangedError(RuntimeError):
    """A rewrite of bars_1d changed or removed past bars (not a split): raised after saving, so the
    alarm fires. The table it replaced is kept under history/bars_1d/."""


def daily_history(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Rewrite bars_1d (official daily bars since 2016, split-adjusted as of
    today) and write today's earnings-dates snapshot.

    Robinhood publishes a day's daily bar some time after that evening (it was
    missing at 17:00 ET), so this runs the next morning. If the last completed
    session's bar is still missing, everything else is saved and the job fails,
    so the alarm names the right cause."""
    event = event or {}
    d = deps_factory()
    now = d.clock()
    today = now_et(now).date()
    client = _client(d)

    tables: list[pa.Table] = []
    empty: list[str] = []
    for batch in collectors.chunks(tradable_symbols(d.universe), collectors.BARS_BATCH):
        rows, e = collectors.fetch_daily_bars(client, batch, DAILY_FROM, today, now)
        tables.append(lake.to_table(rows, lake.DAILY_SCHEMA))
        empty.extend(e)
    ix_rows, ix_missing = collectors.fetch_index_daily_bars(
        client, index_symbols(d.universe), DAILY_FROM, today, now)
    tables.append(lake.to_table(ix_rows, lake.DAILY_SCHEMA))
    session = _last_completed_session(client, now)
    # never store a bar for a session that is still in progress
    daily = pa.concat_tables(tables)
    daily = daily.filter(pc.less_equal(daily["date"], pa.scalar(session, pa.date32())))
    spy_dates = [x for s, x in zip(daily.column("symbol").to_pylist(),
                                   daily.column("date").to_pylist(), strict=True) if s == "SPY"]
    latest = max(spy_dates) if spy_dates else None
    prev = lake.conform(d.lake.get(lake.DAILY_FILE), lake.DAILY_SCHEMA) if d.lake.exists(lake.DAILY_FILE) else None
    if prev is not None and daily.num_rows < MAX_DAILY_SHRINK * prev.num_rows:
        raise RuntimeError(f"bars_1d would shrink from {prev.num_rows:,} to {daily.num_rows:,} rows "
                           f"(missing: {empty + ix_missing}); kept the previous file")
    kept = d.lake.keep_if_changed(lake.DAILY, prev, daily, now)   # before the overwrite: splits, corrections
    daily_bytes = d.lake.put(lake.DAILY_FILE, daily)
    changes = audit.diff_daily(prev, daily) if prev is not None else None
    if changes is not None and kept is not None:
        d.lake.put_json(f"{lake.AUDIT}/{lake.DAILY}/{kept}.json", changes)

    stocks = [i.symbol for i in d.universe if i.asset_class == "stock"]
    earnings = collectors.fetch_earnings_calendar(client, set(stocks), today, now)
    with_history = bool(event.get("earnings_history")) or not d.lake.partitions(lake.EARNINGS)
    if with_history:
        earnings = collectors.dedupe_earnings(
            collectors.fetch_earnings_history(client, stocks, now) + earnings)
    ekey = lake.partition_prefix(lake.EARNINGS, today) + "earnings.parquet"
    d.lake.put(ekey, lake.to_table(earnings, lake.EARNINGS_SCHEMA))

    result = {
        "daily_rows": daily.num_rows, "daily_bytes": daily_bytes,
        "no_daily_bars": sorted(set(empty + ix_missing)),
        "earnings_rows": len(earnings), "earnings_history": with_history,
        "earnings_key": ekey, "calls": client.calls,
        "last_session": session.isoformat(),
        "latest_daily_bar": latest.isoformat() if latest else None,
        "history_kept": kept, "changes": audit.summary(changes) if changes else None,
    }
    log.info("daily_history %s", result)
    if changes is not None and audit.needs_attention(changes):
        raise HistoryChangedError(
            f"bars_1d history changed: {audit.summary(changes)}. Saved anyway; the table it replaced "
            f"is in {lake.history_key(lake.DAILY, kept)}, details in {lake.AUDIT}/{lake.DAILY}/{kept}.json")
    if latest is not None and latest < session:
        raise DailyBarsNotPublishedError(
            f"daily bar for {session} not published yet (latest is {latest}); "
            "the rest was saved. Re-run pm-daily-history later.")
    return result


# ---------------------------------------------------------------------- #
# dividends
# ---------------------------------------------------------------------- #

DIVIDEND_PAUSE_S = 0.25        # between symbols: ~180 requests a run, politely spaced
MAX_DIVIDEND_FAILURES = 0.1    # above this share of symbols failing, Yahoo is refusing us


def dividends(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Rewrite the dividends table (every ex-date since 2016 for stocks and ETFs).

    A symbol whose request fails keeps its rows from the previous table, so a
    transient error never erases history. If more than 10% of symbols fail,
    nothing is written and the job fails (the alarm fires)."""
    d = deps_factory()
    now = d.clock()
    today = now_et(now).date()
    symbols = (event or {}).get("symbols") or tradable_symbols(d.universe)
    rows, failed = [], {}
    for sym in symbols:
        try:
            rows += divs.fetch_dividends(sym, DAILY_FROM, today, now, transport=d.http)
        except Exception as e:  # keep going; decide at the end
            failed[sym] = str(e)[:160]
        net.pause(DIVIDEND_PAUSE_S)
    if len(failed) > MAX_DIVIDEND_FAILURES * len(symbols):
        raise RuntimeError(f"dividends: {len(failed)} of {len(symbols)} symbols failed, kept the "
                           f"previous table; e.g. {dict(list(failed.items())[:3])}")
    table = lake.to_table(rows, lake.DIVIDENDS_SCHEMA)
    carried = 0
    prev = None
    if d.lake.exists(lake.DIVIDENDS_FILE):
        prev = lake.conform(d.lake.get(lake.DIVIDENDS_FILE), lake.DIVIDENDS_SCHEMA)
        keep = prev.filter(pc.is_in(prev["symbol"], pa.array(sorted(failed), pa.string())))
        carried = keep.num_rows
        table = pa.concat_tables([table, keep])
    d.lake.keep_if_changed(lake.DIVIDENDS, prev, table, now)
    size = d.lake.put(lake.DIVIDENDS_FILE, table)
    result = {"rows": table.num_rows, "bytes": size, "symbols": len(symbols),
              "with_dividends": len(set(table.column("symbol").to_pylist())),
              "failed": failed, "carried_over": carried}
    log.info("dividends %s", result)
    return result


# ---------------------------------------------------------------------- #
# macro
# ---------------------------------------------------------------------- #


MACRO_STALE_SESSIONS = 3       # a series alarms only after this many weekday runs without a successful fetch


def _weekdays_since(last: date, today: date) -> int:
    """Weekdays after `last`, through `today`: the macro runs a series has missed."""
    return sum((last + timedelta(days=i)).weekday() < 5 for i in range(1, (today - last).days + 1))


def _last_fetched(d: Deps, key: str) -> date | None:
    """The New York day a series' file was last written (every row carries that run's ingested_at)."""
    if not d.lake.exists(key):
        return None
    latest = pc.max(d.lake.get(key, columns=["ingested_at"])["ingested_at"]).as_py()
    return now_et(latest).date() if latest else None


def macro(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Rewrite each FRED series with every vintage. A failed fetch keeps the previous file; it only
    raises (and the alarm fires) once a series has gone MACRO_STALE_SESSIONS runs without an update,
    so a FRED outage of a day or two doesn't page."""
    event = event or {}
    d = deps_factory()
    now = d.clock()
    key = d.fred_key()
    written, failed = {}, {}
    for series_id in event.get("series") or list(fred.SERIES):
        try:
            table = fred.fetch_series(series_id, key, ingested_at=now)
            d.lake.put(f"{lake.MACRO}/{series_id}.parquet", table)
            written[series_id] = table.num_rows
            del table  # the weekly-revised indexes run to 400k rows
        except Exception as e:  # keep going; report every failure at the end
            failed[series_id] = str(e)[:200]
    today = now_et(now).date()
    stale = {}
    for series_id, error in failed.items():
        last = _last_fetched(d, f"{lake.MACRO}/{series_id}.parquet")
        if last is None or _weekdays_since(last, today) >= MACRO_STALE_SESSIONS:
            stale[series_id] = {"last_fetched": str(last) if last else None, "error": error}
    result = {"written": written, "failed": failed, "stale": stale}
    log.info("macro %s", result)
    if stale:
        raise RuntimeError(f"FRED series not updated in {MACRO_STALE_SESSIONS} runs: {stale}")
    return result


# ---------------------------------------------------------------------- #
# The account, for the weekly risk check
# ---------------------------------------------------------------------- #

ACCOUNT_KEY = "account/latest.json"


def account_snapshot(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Overwrite account/latest.json with the account as of now; no history is kept. GCP can't
    reach Robinhood, so the weekly risk check (docs/risk.md) reads this file from the mirror."""
    d = deps_factory()
    client = _client(d)
    snapshot = account.fetch(client, d.http, d.clock())
    d.lake.put_json(ACCOUNT_KEY, snapshot)
    result = {"positions": len(snapshot["positions"]), "key": ACCOUNT_KEY, "calls": client.calls}
    log.info("account_snapshot %s", result)
    return result


# ---------------------------------------------------------------------- #
# Filings and alt data: fundamentals, insider trades, short interest, analyst ratings
# ---------------------------------------------------------------------- #

MAX_FILING_FAILURES = 0.1      # above this share of symbols failing, the source is refusing us
INSIDER_LOOKBACK_DAYS = 7      # filings re-checked each day (catches late days and retries)
SHORT_INTEREST_FROM = date(2017, 1, 1)
SHORT_INTEREST_LOOKBACK_DAYS = 120   # refetched nightly: new dates and FINRA's revisions


def _stocks(d: Deps, event: dict) -> list[str]:
    return event.get("symbols") or [i.symbol for i in d.universe if i.asset_class == "stock"]


def _read(d: Deps, key: str, schema: pa.Schema) -> pa.Table | None:
    return lake.conform(d.lake.get(key), schema) if d.lake.exists(key) else None


def _check_failures(job: str, failed: dict[str, str], total: int) -> None:
    if len(failed) > MAX_FILING_FAILURES * total:
        raise RuntimeError(f"{job}: {len(failed)} of {total} symbols failed, nothing written; "
                           f"e.g. {dict(list(failed.items())[:3])}")


def fundamentals(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Add every XBRL fact from the stocks' SEC filings that the table doesn't have yet.

    SEC's companyfacts document holds each company's full history, so the first run is the
    backfill. Rows already stored are never changed (lake.append_new_filings)."""
    event = event or {}
    d = deps_factory()
    now = d.clock()
    hdrs = sec.headers(d.sec_contact)
    ciks = sec.ticker_ciks(hdrs, d.http)
    symbols = [s for s in _stocks(d, event) if s in ciks]
    tables, failed = [], {}
    for sym in symbols:
        try:
            tables.append(sec.facts_table(sym, ciks[sym], sec.fetch_json(sec.facts_url(ciks[sym]), hdrs, d.http), now))
        except Exception as e:  # keep going; decide at the end
            failed[sym] = str(e)[:160]
    _check_failures("fundamentals", failed, len(symbols))
    prev = _read(d, lake.FUNDAMENTALS_FILE, lake.FUNDAMENTALS_SCHEMA)
    table, added = lake.append_new_filings(prev, pa.concat_tables(tables) if tables else
                                           lake.FUNDAMENTALS_SCHEMA.empty_table())
    size = d.lake.put(lake.FUNDAMENTALS_FILE, table) if added or prev is None else 0
    result = {"rows": table.num_rows, "filings_added": added, "bytes": size, "symbols": len(symbols),
              "not_on_edgar": sorted(set(_stocks(d, event)) - set(ciks)), "failed": failed}
    log.info("fundamentals %s", result)
    return result


def insider_trades(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Add Form 4 transactions about the stocks: by default the filings of the past week
    (one SEC request per company, then one per new filing); with {"quarters": [...]}
    whole quarters from SEC's bulk insider-transactions files (the history)."""
    event = event or {}
    d = deps_factory()
    now = d.clock()
    hdrs = sec.headers(d.sec_contact)
    ciks = sec.ticker_ciks(hdrs, d.http)
    symbols = [s for s in _stocks(d, event) if s in ciks]
    prev = _read(d, lake.INSIDER_FILE, lake.INSIDER_SCHEMA)
    known = set(prev.column("accession").to_pylist()) if prev is not None else set()
    rows, failed = [], {}
    if event.get("quarters"):
        by_cik = {ciks[s]: s for s in symbols}
        for quarter in event["quarters"]:
            rows += sec.dataset_rows(sec.fetch(sec.dataset_url(quarter), hdrs, d.http), by_cik, now)
    else:
        since = date.fromisoformat(event["since"]) if event.get("since") else (
            now_et(now).date() - timedelta(days=INSIDER_LOOKBACK_DAYS))
        for sym in symbols:
            try:
                filings = sec.recent_form4s(sec.fetch_json(sec.submissions_url(ciks[sym]), hdrs, d.http), since)
                for f in filings:
                    if f.accession not in known:
                        rows += sec.form4_rows(sec.fetch(f.url, hdrs, d.http), sym, f, now)
            except Exception as e:  # keep going; decide at the end
                failed[sym] = str(e)[:160]
        _check_failures("insider_trades", failed, len(symbols))
    table, added = lake.append_new_filings(prev, lake.to_table(rows, lake.INSIDER_SCHEMA))
    size = d.lake.put(lake.INSIDER_FILE, table) if added or prev is None else 0
    result = {"rows": table.num_rows, "filings_added": added, "bytes": size, "symbols": len(symbols),
              "not_on_edgar": sorted(set(_stocks(d, event)) - set(ciks)),
              "quarters": event.get("quarters"), "failed": failed}
    log.info("insider_trades %s", result)
    return result


def short_interest(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Refetch FINRA short interest for the stocks and ETFs over the last 120 days (or from
    {"start": ...}) and rewrite the table; when FINRA revised a stored figure, the replaced
    table is kept under history/ first."""
    event = event or {}
    d = deps_factory()
    now = d.clock()
    today = now_et(now).date()
    start = date.fromisoformat(event["start"]) if event.get("start") else max(
        SHORT_INTEREST_FROM, today - timedelta(days=SHORT_INTEREST_LOOKBACK_DAYS))
    symbols = tradable_symbols(d.universe)
    fresh = lake.to_table(finra.fetch_short_interest(symbols, start, today, now, transport=d.http),
                          lake.SHORT_INTEREST_SCHEMA)
    prev = _read(d, lake.SHORT_INTEREST_FILE, lake.SHORT_INTEREST_SCHEMA)
    table = fresh
    if prev is not None:  # keep everything before the refetched window
        older = prev.filter(pc.less(prev["settlement_date"], pa.scalar(start, pa.date32())))
        table = pa.concat_tables([older, fresh])
    kept = d.lake.keep_if_changed(lake.SHORT_INTEREST, prev, table, now)
    size = d.lake.put(lake.SHORT_INTEREST_FILE, table)
    result = {"rows": table.num_rows, "fetched": fresh.num_rows, "start": start.isoformat(), "bytes": size,
              "history_kept": kept}
    log.info("short_interest %s", result)
    return result


def analyst_ratings(event: dict | None, context: Any = None) -> dict[str, Any]:
    """Today's analyst ratings and price targets for the stocks, as a dated snapshot: the
    provider only shows the current numbers, so the history is what this job collects."""
    event = event or {}
    d = deps_factory()
    now = d.clock()
    today = now_et(now).date()
    client = _client(d)
    rows = collectors.fetch_analyst_ratings(client, _stocks(d, event), today, now)
    key = lake.partition_prefix(lake.ANALYST, today) + "analyst_ratings.parquet"
    size = d.lake.put(key, lake.to_table(rows, lake.ANALYST_SCHEMA))
    result = {"rows": len(rows), "key": key, "bytes": size, "calls": client.calls}
    log.info("analyst_ratings %s", result)
    return result
