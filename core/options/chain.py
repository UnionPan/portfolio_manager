"""Today's option chain and the account's open options, read-only from Robinhood.

    client = mcp_client()                                  # the pipeline's OAuth token (read-only)
    listed = listing(client, "SPY")                        # the chain id and every listed expiry
    chain = fetch_chain(client, "SPY", now=now)            # the expiries nearest 30 days out
    fetch_chain(client, "SPY", now=now, expiries=["2027-01-15"], listed=listed)       # chosen ones
    save(chain)                                            # data/cache/options/chains/SPY/<date>.parquet,
                                                           # merged with what was saved that day
    latest("SPY")                                          # the newest saved snapshot
    positions = option_positions(client)                   # the default account's open options

    python -m core.options.chain SPY QQQ SMH               # fetch and save today's snapshots

The client is anything with call_tool(name, arguments), the Robinhood MCP interface the
pipeline's collectors use (pipeline/pm_pipeline). Only read tools are called. Every fetch is
saved, so implied-vol history builds up from the first run on.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from core.options import pricing as px

ROOT = Path(__file__).resolve().parents[2]
CHAIN_DIR = ROOT / "data" / "cache" / "options" / "chains"
TARGET_DTE = 30
DTE_WINDOW = (14, 60)
QUOTE_BATCH = 100
BAND = 1.0          # log-moneyness: a 5-delta wing on a 120%-vol name a month out sits near -0.55
COLUMNS = ["symbol", "expiration", "strike", "kind", "bid", "ask", "mark", "iv", "delta", "gamma", "theta",
           "vega", "open_interest", "volume", "quote_time", "spot", "spot_time", "fetched_at"]


class ToolCaller(Protocol):
    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


def mcp_client() -> ToolCaller:
    """The Robinhood MCP client with the pipeline's access token from SSM (needs `aws login`).
    Reads the token only: the token-keeper Lambda alone refreshes it."""
    import boto3

    sys.path.insert(0, str(ROOT / "pipeline"))
    from pm_pipeline import robinhood as rh

    state = rh.TokenStore("/pm/robinhood/oauth", boto3.client("ssm")).load()
    if state.seconds_left() <= 0:
        raise rh.RobinhoodAuthError("the pipeline's Robinhood token has expired; see docs/data-pipeline.md")
    client = rh.McpClient(state.access_token)
    client.initialize()
    return client


class NoChainError(LookupError):
    """Robinhood lists no options for the symbol, or none at the requested expiry."""


def _f(v: Any) -> float:
    return float(v) if v not in (None, "") else np.nan


def _pages(client: ToolCaller, tool: str, args: dict[str, Any], key: str) -> list[dict[str, Any]]:
    out, cursor = [], None
    while True:
        data = client.call_tool(tool, {**args, **({"cursor": cursor} if cursor else {})})["data"]
        out += data.get(key) or []
        cursor = data.get("next")
        if not cursor:
            return out


def expirations(dates: list[str], today: dt.date, *, target: int = TARGET_DTE,
                window: tuple[int, int] = DTE_WINDOW, n: int = 2) -> list[str]:
    """The `n` listed expiries inside the window closest to `target` days out, nearest first."""
    dte = {d: (dt.date.fromisoformat(d) - today).days for d in dates}
    inside = [d for d, days in dte.items() if window[0] <= days <= window[1]]
    return sorted(inside, key=lambda d: (abs(dte[d] - target), d))[:n]


def spot(client: ToolCaller, symbol: str) -> tuple[float, str]:
    """The last regular-session trade (options trade in the regular session) and its time."""
    q = client.call_tool("get_equity_quotes", {"symbols": [symbol]})["data"]["results"][0]["quote"]
    return float(q["last_trade_price"]), str(q.get("venue_last_trade_time") or "")


def quotes(client: ToolCaller, ids: list[str]) -> dict[str, dict[str, Any]]:
    out = {}
    for i in range(0, len(ids), QUOTE_BATCH):
        for row in client.call_tool("get_option_quotes", {"instrument_ids": ids[i:i + QUOTE_BATCH]})["data"]["results"]:
            q = row.get("quote") or row
            out[q["instrument_id"]] = q
    return out


def listing(client: ToolCaller, symbol: str) -> dict[str, Any]:
    """The symbol's option chain: its id and expiration_dates (every listed expiry)."""
    symbol = symbol.upper()
    chains = client.call_tool("get_option_chains", {"underlying_symbol": symbol})["data"]["chains"]
    chain = next((c for c in chains if c["symbol"] == symbol), None)
    if chain is None:
        raise NoChainError(f"Robinhood lists no options on {symbol}")
    return chain


def fetch_chain(client: ToolCaller, symbol: str, *, now: dt.datetime, expiries: list[str] | None = None,
                n_expirations: int = 2, band: float = BAND, listed: dict[str, Any] | None = None) -> pd.DataFrame:
    """Every listed strike within `band` (log-moneyness) of spot, with quotes, implied vols and
    greeks, for `expiries` or else the `n_expirations` nearest TARGET_DTE days out. `listed`
    (from listing) saves the chain lookup when the caller already has it."""
    symbol = symbol.upper()
    chain = listed or listing(client, symbol)
    if expiries is None:
        exps = expirations(chain["expiration_dates"], now.date(), n=n_expirations)
        if not exps:
            raise NoChainError(f"{symbol} has no expiry {DTE_WINDOW[0]}-{DTE_WINDOW[1]} days out")
    else:
        exps = list(expiries)
        if missing := sorted(set(exps) - set(chain["expiration_dates"])):
            raise NoChainError(f"{symbol} lists no {', '.join(missing)} expiry")
    s, s_time = spot(client, symbol)
    instruments = [i for e in exps
                   for i in _pages(client, "get_option_instruments", {"chain_id": chain["id"], "expiration_dates": e},
                                   "instruments")
                   if abs(np.log(float(i["strike_price"]) / s)) <= band]
    q = quotes(client, [i["id"] for i in instruments])
    rows = []
    for i in instruments:
        qi = q.get(i["id"], {})
        rows.append({"symbol": symbol, "expiration": i["expiration_date"], "strike": float(i["strike_price"]),
                     "kind": px.CALL if i["type"] == "call" else px.PUT,
                     "bid": _f(qi.get("bid_price")), "ask": _f(qi.get("ask_price")),
                     "mark": _f(qi.get("mark_price")), "iv": _f(qi.get("implied_volatility")),
                     "delta": _f(qi.get("delta")), "gamma": _f(qi.get("gamma")), "theta": _f(qi.get("theta")),
                     "vega": _f(qi.get("vega")), "open_interest": _f(qi.get("open_interest")),
                     "volume": _f(qi.get("volume")), "quote_time": qi.get("updated_at"),
                     "spot": s, "spot_time": s_time, "fetched_at": now.isoformat()})
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values(["expiration", "kind", "strike"]).reset_index(drop=True)


def snapshot_day(chain: pd.DataFrame) -> str:
    """The New York day a chain was fetched on, which names its snapshot."""
    return pd.Timestamp(chain["fetched_at"].iloc[0]).tz_convert("America/New_York").date().isoformat()


def save(chain: pd.DataFrame, root: Path = CHAIN_DIR) -> Path:
    """The day's snapshot, one file per underlying and New York day: the expiries in `chain`
    replace their earlier quotes that day, the others already saved stay."""
    path = root / str(chain["symbol"].iloc[0]) / f"{snapshot_day(chain)}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        kept = pd.read_parquet(path)
        kept = kept[~kept["expiration"].isin(chain["expiration"].unique())]
        if len(kept):
            chain = pd.concat([kept, chain], ignore_index=True).sort_values(["expiration", "kind", "strike"])
    chain.to_parquet(path, index=False)
    return path


def latest(symbol: str, root: Path = CHAIN_DIR) -> pd.DataFrame | None:
    files = sorted((root / symbol.upper()).glob("*.parquet"))
    return pd.read_parquet(files[-1]) if files else None


def saved_symbols(root: Path = CHAIN_DIR) -> list[str]:
    return sorted(p.name for p in root.iterdir() if any(p.glob("*.parquet"))) if root.exists() else []


def option_positions(client: ToolCaller) -> pd.DataFrame:
    """The default account's open option positions with today's quote: symbol, expiration,
    strike, kind, quantity (negative = short), average premium per share, mark, iv, delta."""
    accounts = client.call_tool("get_accounts", {})["data"]["accounts"]
    acct = next((a for a in accounts if a.get("is_default")), None)
    if acct is None:
        return pd.DataFrame()
    held = _pages(client, "get_option_positions", {"account_number": acct["account_number"], "nonzero": True},
                  "positions")
    if not held:
        return pd.DataFrame()
    ids = [p["option_id"] for p in held]
    inst = {i["id"]: i for i in client.call_tool("get_option_instruments", {"ids": ",".join(ids)})["data"]["instruments"]}
    q = quotes(client, ids)
    rows = []
    for p in held:
        i, qi = inst.get(p["option_id"], {}), q.get(p["option_id"], {})
        qty = _f(p["quantity"]) * (-1 if p.get("type") == "short" else 1)
        mult = _f(p.get("trade_value_multiplier")) or 100.0
        rows.append({"symbol": p["chain_symbol"], "expiration": p["expiration_date"],
                     "strike": _f(i.get("strike_price")), "kind": px.CALL if i.get("type") == "call" else px.PUT,
                     "quantity": qty, "multiplier": mult,
                     "average_price": abs(_f(p.get("average_price"))) / mult,
                     "mark": _f(qi.get("mark_price")), "iv": _f(qi.get("implied_volatility")),
                     "delta": _f(qi.get("delta")), "opened_at": p.get("opened_at")})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    symbols = [s.upper() for s in (argv if argv is not None else sys.argv[1:])] or ["SPY", "QQQ"]
    client = mcp_client()
    now = dt.datetime.now(dt.UTC)
    for symbol in symbols:
        chain = fetch_chain(client, symbol, now=now)
        path = save(chain)
        print(f"{symbol}: {len(chain)} quotes, expiries {', '.join(sorted(chain['expiration'].unique()))} -> "
              f"{path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
