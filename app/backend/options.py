"""Options tab endpoints: today's chains scored for every library strategy, the open option
positions, and the research behind the rules (core.options, docs/options.md).

    GET  /api/options/symbols             SPY, QQQ, every saved chain, and the trading universe to pick from
    GET  /api/options/screen/{symbol}     the market summary, smile and every strategy for any underlying
         ?expiration=YYYY-MM-DD           at that listed expiry (default: the one nearest a month out)
    GET  /api/options/positions           the account's open options with P&L, greeks and P(in the money)
    GET  /api/options/research            forecasts, the shock detector and the strategy backtest
    POST /api/options/refresh             drop the caches; the next call refetches

Chains come from Robinhood through the pipeline's read-only MCP token (core.options.chain):
the listed expiries per underlying, the quotes per expiry when one is asked for, each cached
for CHAIN_SECONDS and saved into the day's snapshot. Without a token the latest saved snapshot
is used, with only the expiries it holds, and the response says so. The forecast for SPY and QQQ is HAR-IV; for other underlyings
the vol pipeline's served champion when the Volatility tab has it, else HAR fit here. Nothing
here places, previews or routes an order.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from loguru import logger

from core.options import chain as ch
from core.options import data
from core.options import research as rs
from core.options import screen as sc

CHAIN_SECONDS = 5 * 60          # quotes move; a chain is refetched after five minutes
CONTEXT_SECONDS = 30 * 60       # forecasts change once a day
DEFAULT_SYMBOLS = ("SPY", "QQQ")
TICKER = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")   # BRK.B, BF-B; the symbol also names a snapshot folder


class Source:
    """What the tab reads, injectable for tests: the lake (daily bars, implied-vol indices),
    Robinhood (chains, open options), the saved snapshots and the research file."""

    def __init__(self, research_path: Path = rs.RESULT) -> None:
        self.research_path = research_path
        self._client: Any = None

    def daily(self, symbol: str) -> pd.DataFrame:
        return data.daily([symbol])

    def implied(self) -> pd.DataFrame:
        return data.implied_indices()

    def client(self) -> Any:
        if self._client is None:
            self._client = ch.mcp_client()
        return self._client

    def listing(self, symbol: str) -> dict[str, Any]:
        return ch.listing(self.client(), symbol)

    def live_chain(self, symbol: str, listed: dict[str, Any], expiries: list[str] | None) -> pd.DataFrame:
        chain = ch.fetch_chain(self.client(), symbol, now=dt.datetime.now(dt.UTC), expiries=expiries, listed=listed)
        ch.save(chain)
        return chain

    def saved_chain(self, symbol: str) -> pd.DataFrame | None:
        return ch.latest(symbol)

    def saved_symbols(self) -> list[str]:
        return ch.saved_symbols()

    def universe(self) -> pd.DataFrame:
        return data.universe()

    def positions(self) -> pd.DataFrame:
        return ch.option_positions(self.client())

    def research(self) -> dict[str, Any] | None:
        return json.loads(self.research_path.read_text()) if self.research_path.exists() else None


@dataclass
class _Cached:
    value: Any
    at: float


@dataclass(frozen=True)
class Quotes:
    chain: pd.DataFrame          # the requested expiry's quotes (or the default ones)
    source: str                  # "live" or "snapshot YYYY-MM-DD"
    listed: list[str]            # the expiries one can ask for from this source
    live_error: str | None       # why live quotes weren't used


class OptionsData:
    """Caches per underlying: the listed expiries and, per expiry, the quotes (CHAIN_SECONDS),
    and the forecast context (CONTEXT_SECONDS). `champion(symbol)` returns the served champion's
    variance over the next 21 sessions, or None."""

    def __init__(self, source: Source | None = None, *, champion: Callable[[str], float | None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.source = source or Source()
        self._champion = champion or (lambda symbol: None)
        self._clock = clock
        self._lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._listings: dict[str, _Cached] = {}             # the listing, or the error getting it
        self._chains: dict[tuple[str, str | None], _Cached] = {}   # (symbol, expiry or None = default)
        self._contexts: dict[str, _Cached] = {}
        self._implied: _Cached | None = None

    def refresh(self) -> None:
        with self._lock:
            self._listings.clear()
            self._chains.clear()
            self._contexts.clear()
            self._implied = None

    def implied(self) -> pd.DataFrame:
        with self._lock:
            if self._implied is None or self._clock() - self._implied.at > CONTEXT_SECONDS:
                self._implied = _Cached(self.source.implied(), self._clock())
            return self._implied.value

    def rate(self) -> float:
        imp = self.implied()
        return float(imp.dropna(subset=[data.RATE])[data.RATE].iloc[-1]) / 100

    def _symbol_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._locks.setdefault(key, threading.Lock())

    def _fresh(self, hit: _Cached | None) -> bool:
        return hit is not None and self._clock() - hit.at < CHAIN_SECONDS

    def quotes(self, symbol: str, expiration: str | None = None) -> Quotes:
        """The quotes for `expiration` (default: the listed expiry nearest a month out), live or
        from the saved snapshot; one fetch at a time per underlying."""
        with self._symbol_lock(f"chain:{symbol}"):
            hit = self._listings.get(symbol)
            if not self._fresh(hit):
                try:
                    value: Any = self.source.listing(symbol)
                except ch.NoChainError as exc:            # no options on the symbol: the caller's mistake
                    raise ValueError(str(exc)) from exc
                except Exception as exc:             # no AWS login, an expired token, Robinhood down
                    value = exc
                hit = self._listings[symbol] = _Cached(value, self._clock())
            if isinstance(hit.value, Exception):
                return self._saved(symbol, expiration, hit.value)
            listed = hit.value
            dates = sorted(listed["expiration_dates"])
            if expiration is not None and expiration not in dates:
                raise ValueError(f"{symbol} lists no {expiration} expiry")
            # the default view is the default fetch (the two expiries nearest a month out); the
            # screen picks the nearer one from the quotes' own date
            cached = self._chains.get((symbol, expiration))
            if not self._fresh(cached):
                try:
                    chain = self.source.live_chain(symbol, listed, None if expiration is None else [expiration])
                except ch.NoChainError as exc:
                    raise ValueError(str(exc)) from exc
                except Exception as exc:
                    return self._saved(symbol, expiration, exc)
                if chain.empty:
                    raise ValueError(f"{symbol}: Robinhood returned no quotes within the strike band")
                now = self._clock()
                cached = self._chains[(symbol, expiration)] = _Cached(chain, now)
                for e, g in chain.groupby("expiration"):     # picking a fetched expiry later costs nothing
                    self._chains[(symbol, str(e))] = _Cached(g.reset_index(drop=True), now)
            return Quotes(cached.value, "live", dates, None)

    def _saved(self, symbol: str, expiration: str | None, exc: Exception) -> Quotes:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning(f"options: no live {symbol} chain ({error}); using the saved snapshot")
        chain = self.source.saved_chain(symbol)
        if chain is None:
            raise HTTPException(status_code=503, detail=f"no live chain for {symbol} and no saved snapshot ({error})") from exc
        dates = sorted(chain["expiration"].astype(str).unique())
        day = pd.Timestamp(chain["fetched_at"].iloc[0]).date()
        if expiration is not None and expiration not in dates:
            raise HTTPException(status_code=503, detail=f"live quotes are down ({error}) and the {day} snapshot of "
                                                        f"{symbol} holds only {', '.join(dates)}") from exc
        return Quotes(chain, f"snapshot {day}", dates, error)

    def context(self, symbol: str) -> sc.Context:
        with self._symbol_lock(f"context:{symbol}"):
            return self._context(symbol)

    def _context(self, symbol: str) -> sc.Context:
        hit = self._contexts.get(symbol)
        if hit is not None and self._clock() - hit.at < CONTEXT_SECONDS:
            return hit.value
        champion = None if symbol in data.IMPLIED else self._champion(symbol)
        ctx = sc.context(self.source.daily(symbol), self.implied(), symbol, forecast_var=champion,
                         model="champion" if champion is not None else None)
        self._contexts[symbol] = _Cached(ctx, self._clock())
        return ctx



def _http(fn: Callable[[], Any], what: str) -> Any:
    try:
        return fn()
    except HTTPException:
        raise
    except ValueError as exc:        # a symbol without enough history or quotes
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:         # BigQuery down, credentials expired
        raise HTTPException(status_code=503, detail=f"could not load {what}: {exc}") from exc


def register(app: FastAPI, opt: OptionsData) -> None:
    @app.get("/api/options/symbols")
    def options_symbols() -> dict[str, Any]:
        saved = opt.source.saved_symbols()
        try:
            universe = opt.source.universe()[["symbol", "name", "theme"]].to_dict(orient="records")
        except Exception as exc:     # BigQuery down: the chips still work, the ticker box just can't suggest
            logger.warning(f"options: no trading universe ({type(exc).__name__}: {exc})")
            universe = []
        return rs.clean({"symbols": list(dict.fromkeys([*DEFAULT_SYMBOLS, *saved])), "indexed": list(data.IMPLIED),
                         "universe": universe})

    @app.get("/api/options/screen/{symbol}")
    def options_screen(symbol: str, expiration: str | None = None) -> dict[str, Any]:
        symbol = symbol.upper()
        if not TICKER.fullmatch(symbol):
            raise HTTPException(status_code=422, detail=f"not a ticker: {symbol[:20]!r}")
        if expiration is not None:
            try:
                expiration = dt.date.fromisoformat(expiration).isoformat()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"not a date: {expiration[:20]!r}") from exc

        def build() -> dict[str, Any]:
            ctx = opt.context(symbol)          # first: a symbol the lake lacks fails before Robinhood is asked
            q = opt.quotes(symbol, expiration)
            out = sc.screen(q.chain, ctx, rate=opt.rate(), expiration=expiration, listed=q.listed)
            # the backtest's record only where it speaks for this underlying and expiry
            out = rs.with_evidence(out, opt.source.research())
            return rs.clean({**out, "source": q.source, "live_error": q.live_error})

        return _http(build, f"the {symbol} screen")

    @app.get("/api/options/positions")
    def options_positions() -> dict[str, Any]:
        def build() -> dict[str, Any]:
            held_df = opt.source.positions()
            contexts = {}
            for symbol in sorted(set(held_df["symbol"])) if len(held_df) else []:
                try:
                    contexts[symbol] = opt.context(symbol)
                except Exception as exc:   # a symbol without enough history: listed without P(ITM)
                    logger.warning(f"options: no forecast for {symbol}: {exc}")
            return rs.clean({"positions": sc.positions(held_df, contexts, rate=opt.rate()) if len(held_df) else [],
                             "as_of": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")})

        return _http(build, "the option positions")

    @app.get("/api/options/research")
    def options_research() -> dict[str, Any]:
        research = opt.source.research()
        if research is None:
            raise HTTPException(status_code=404, detail="no options research yet: run `just options-research`")
        return research

    @app.post("/api/options/refresh")
    def options_refresh() -> dict[str, Any]:
        opt.refresh()
        return {"ok": True}
