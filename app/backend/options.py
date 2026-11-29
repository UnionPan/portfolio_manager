"""Options tab endpoints: today's chains scored for every library strategy, the open option
positions, and the research behind the rules (core.options, docs/options.md).

    GET  /api/options/symbols             the underlyings to pick from (SPY, QQQ and every saved chain)
    GET  /api/options/screen/{symbol}     the market summary, smile and every strategy for one underlying
    GET  /api/options/positions           the account's open options with P&L, greeks and P(in the money)
    GET  /api/options/research            forecasts, the shock detector and the strategy backtest
    POST /api/options/refresh             drop the caches; the next call refetches

Chains come from Robinhood through the pipeline's read-only MCP token (core.options.chain),
cached for CHAIN_SECONDS and saved as snapshots; without a token the latest saved snapshot is
used and the response says so. The forecast for SPY and QQQ is HAR-IV; for other underlyings
the vol pipeline's served champion when the Volatility tab has it, else HAR fit here. Nothing
here places, previews or routes an order.
"""

from __future__ import annotations

import datetime as dt
import json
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

    def live_chain(self, symbol: str) -> pd.DataFrame:
        chain = ch.fetch_chain(self.client(), symbol, now=dt.datetime.now(dt.UTC))
        ch.save(chain)
        return chain

    def saved_chain(self, symbol: str) -> pd.DataFrame | None:
        return ch.latest(symbol)

    def saved_symbols(self) -> list[str]:
        return ch.saved_symbols()

    def positions(self) -> pd.DataFrame:
        return ch.option_positions(self.client())

    def research(self) -> dict[str, Any] | None:
        return json.loads(self.research_path.read_text()) if self.research_path.exists() else None


@dataclass
class _Cached:
    value: Any
    at: float
    note: str = ""


class OptionsData:
    """Caches per underlying: the chain (CHAIN_SECONDS) and the forecast context
    (CONTEXT_SECONDS). `champion(symbol)` returns the served champion's variance over the next
    21 sessions, or None."""

    def __init__(self, source: Source | None = None, *, champion: Callable[[str], float | None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.source = source or Source()
        self._champion = champion or (lambda symbol: None)
        self._clock = clock
        self._lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._chains: dict[str, _Cached] = {}
        self._contexts: dict[str, _Cached] = {}
        self._implied: _Cached | None = None
        self._live_error: str | None = None

    def refresh(self) -> None:
        with self._lock:
            self._chains.clear()
            self._contexts.clear()
            self._implied = None
            self._live_error = None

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

    def chain(self, symbol: str) -> tuple[pd.DataFrame, str]:
        """(chain, "live" or "snapshot <date>"); one fetch at a time per underlying."""
        with self._symbol_lock(f"chain:{symbol}"):
            return self._chain(symbol)

    def _chain(self, symbol: str) -> tuple[pd.DataFrame, str]:
        hit = self._chains.get(symbol)
        if hit is not None and self._clock() - hit.at < CHAIN_SECONDS:
            return hit.value, hit.note
        try:
            chain, note = self.source.live_chain(symbol), "live"
            self._live_error = None
        except Exception as exc:   # no AWS login, an expired token, Robinhood down
            self._live_error = f"{type(exc).__name__}: {exc}"
            logger.warning(f"options: no live {symbol} chain ({self._live_error}); using the saved snapshot")
            chain = self.source.saved_chain(symbol)
            if chain is None:
                raise HTTPException(status_code=503, detail=f"no live chain for {symbol} and no saved snapshot "
                                                            f"({self._live_error})") from exc
            note = f"snapshot {pd.Timestamp(chain['fetched_at'].iloc[0]).date()}"
        self._chains[symbol] = _Cached(chain, self._clock(), note)
        return chain, note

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

    @property
    def live_error(self) -> str | None:
        return self._live_error


def _http(fn: Callable[[], Any], what: str) -> Any:
    try:
        return fn()
    except HTTPException:
        raise
    except ValueError as exc:        # a symbol without enough history or quotes
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:         # BigQuery down, credentials expired
        raise HTTPException(status_code=503, detail=f"{what} unavailable: {exc}") from exc


def register(app: FastAPI, opt: OptionsData) -> None:
    @app.get("/api/options/symbols")
    def options_symbols() -> dict[str, Any]:
        saved = opt.source.saved_symbols()
        return {"symbols": list(dict.fromkeys([*DEFAULT_SYMBOLS, *saved])), "indexed": list(data.IMPLIED)}

    @app.get("/api/options/screen/{symbol}")
    def options_screen(symbol: str) -> dict[str, Any]:
        symbol = symbol.upper()

        def build() -> dict[str, Any]:
            chain, source = opt.chain(symbol)
            out = sc.screen(chain, opt.context(symbol), rate=opt.rate())
            research = opt.source.research()
            # the backtest prices past options off a vol index, so it covers the indexed
            # underlyings only: a single stock gets no index evidence passed off as its own
            tested = research is not None and symbol in research["symbols"]
            evidence = {s["name"]: s for s in research["strategies"]} if tested else {}
            for row in out["strategies"]:
                ev = evidence.get(row["name"])
                row["backtest"] = None if ev is None else {
                    "sharpe": ev["static"]["sharpe"], "sharpe_gated": ev["gated"]["sharpe"],
                    "dd_vol": ev["static"]["dd_vol"], "dd_vol_gated": ev["gated"]["dd_vol"],
                    "win_rate": ev["win_rate"], "gated": ev["gated_by_shock"]}
            return rs.clean({**out, "backtested": tested, "gate": rs.gate_summary(research) if research else None,
                             "source": source,
                             "live_error": opt.live_error if source != "live" else None})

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
