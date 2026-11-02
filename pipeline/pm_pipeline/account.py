"""The brokerage account, for the weekly risk check (docs/risk.md, section 2).

    snapshot = account.fetch(client, transport, now)   # balances, positions, maintenance ratios

Read-only: three Robinhood MCP calls (accounts, portfolio, positions) and Robinhood's public
instrument data for each position's maintenance ratio. Only the default account is read, and
only its number's last four digits are kept.
"""

from __future__ import annotations

import json
import urllib.parse
from datetime import datetime
from typing import Any

from pm_pipeline import net
from pm_pipeline.collectors import ToolCaller
from pm_pipeline.robinhood import Transport

INSTRUMENTS_URL = "https://api.robinhood.com/instruments/?symbol={}"


def _float(v: Any) -> float | None:
    return None if v in (None, "") else float(v)


def maintenance_ratio(symbol: str, transport: Transport) -> float | None:
    """The share of a long position's value Robinhood requires as equity (0.25 base, higher for
    volatile names); None if Robinhood doesn't list the symbol. Raises if the request fails."""
    raw = net.fetch(INSTRUMENTS_URL.format(urllib.parse.quote(symbol)), transport=transport)
    rows = json.loads(raw).get("results") or []
    return _float(rows[0].get("maintenance_ratio")) if rows else None


def fetch(client: ToolCaller, transport: Transport, now: datetime) -> dict[str, Any]:
    """The default account as of `now`: balances (cash is negative for a margin loan) and each
    position with its maintenance ratio. Shorts have negative quantities."""
    accounts = client.call_tool("get_accounts", {})["data"]["accounts"]
    acct = next((a for a in accounts if a.get("is_default")), None)
    if acct is None:
        raise RuntimeError("Robinhood lists no default account")
    number = acct["account_number"]
    portfolio = client.call_tool("get_portfolio", {"account_number": number})["data"]
    held = client.call_tool("get_equity_positions", {"account_number": number})["data"].get("positions", [])
    positions = []
    for p in held:
        quantity = _float(p.get("quantity")) or 0.0
        if quantity == 0:
            continue
        symbol = p["symbol"].upper()
        positions.append({"symbol": symbol, "quantity": -abs(quantity) if p.get("type") == "short" else quantity,
                          "average_buy_price": _float(p.get("average_buy_price")),
                          "maintenance_ratio": maintenance_ratio(symbol, transport)})
    return {"as_of": now.isoformat(), "account": number[-4:], "type": acct.get("type"),
            "cash": _float(portfolio.get("cash")), "total_value": _float(portfolio.get("total_value")),
            "equity_value": _float(portfolio.get("equity_value")),
            "buying_power": _float((portfolio.get("buying_power") or {}).get("buying_power")),
            "positions": sorted(positions, key=lambda p: p["symbol"])}
