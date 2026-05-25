"""The research agent's toolbox: read-only data tools + a memo writer.

Each tool wraps a `core.*` function and returns a compact, JSON-serializable
dict of *numbers the agent is allowed to cite*. We deliberately summarize
(period return, latest close, vol, headline ratios) rather than dumping raw
frames: the model should reason over a handful of grounded figures, not a wall
of prices. Every figure here is traceable back to a real fetch.

`build_research_toolbox(memo_dir)` wires these into a `Toolbox`. The memo tool
closes over `memo_dir` so the agent can only write where the caller allows.
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.tools.base import Tool, Toolbox
from core import data, fundamentals

# Trading days per year, for annualizing daily vol.
_TRADING_DAYS = 252


def _round(x: Any, n: int = 4) -> Any:
    """Round floats for compact, stable JSON; pass non-numerics through."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, n)


def _date_window(lookback_days: int, start: str | None, end: str | None) -> tuple[str, str]:
    end_d = pd.Timestamp(end).date() if end else date.today()
    start_d = pd.Timestamp(start).date() if start else end_d - timedelta(days=lookback_days)
    return start_d.isoformat(), end_d.isoformat()


# ---------------------------------------------------------------------- #
# Tool functions
# ---------------------------------------------------------------------- #


def get_prices(
    ticker: str,
    lookback_days: int = 30,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Price action over a window: start/last close, % change, range, vol."""
    ticker = ticker.upper().strip()
    start_s, end_s = _date_window(lookback_days, start, end)
    px = data.get_prices(ticker, start=start_s, end=end_s)
    if ticker not in px.columns or px[ticker].dropna().empty:
        return {"ticker": ticker, "error": f"no price data for {ticker} in {start_s}..{end_s}"}

    s = px[ticker].dropna()
    rets = s.pct_change().dropna()
    ann_vol = float(rets.std() * np.sqrt(_TRADING_DAYS)) if len(rets) > 1 else float("nan")
    first, last = float(s.iloc[0]), float(s.iloc[-1])
    recent = {d.date().isoformat(): _round(v, 2) for d, v in s.tail(7).items()}
    return {
        "ticker": ticker,
        "start_date": s.index[0].date().isoformat(),
        "end_date": s.index[-1].date().isoformat(),
        "n_obs": len(s),
        "first_close": _round(first, 2),
        "last_close": _round(last, 2),
        "pct_change": _round((last / first - 1) * 100, 2),
        "period_high": _round(float(s.max()), 2),
        "period_low": _round(float(s.min()), 2),
        "annualized_vol_pct": _round(ann_vol * 100, 2),
        "recent_closes": recent,
    }


def get_fundamentals(ticker: str) -> dict[str, Any]:
    """Latest annual financials + headline ratios from SEC XBRL (+ valuation
    ratios using the most recent close). ETFs and some financials won't map."""
    ticker = ticker.upper().strip()
    fund = fundamentals.get_fundamentals(ticker)
    latest = fund.latest()
    if not latest:
        return {"ticker": ticker, "error": f"no XBRL fundamentals for {ticker} (ETF/foreign filer?)"}

    price = None
    try:
        end_s = date.today().isoformat()
        start_s = (date.today() - timedelta(days=10)).isoformat()
        px = data.get_prices(ticker, start=start_s, end=end_s)
        if ticker in px.columns and not px[ticker].dropna().empty:
            price = float(px[ticker].dropna().iloc[-1])
    except Exception:
        price = None

    ratios = fundamentals.financial_ratios(fund, price=price)
    ratios_d = {k: _round(v) for k, v in ratios.dropna().to_dict().items()}
    latest_d = {k: _round(v, 2) for k, v in latest.items()}
    return {
        "ticker": ticker,
        "entity_name": fund.entity_name,
        "latest_price": _round(price, 2) if price is not None else None,
        "latest_annual": latest_d,
        "ratios": ratios_d,
    }


def get_news(ticker: str, limit: int = 10) -> dict[str, Any]:
    """Recent news headlines + per-ticker sentiment (Alpha Vantage)."""
    ticker = ticker.upper().strip()
    df = data.get_news(ticker, limit=limit)
    if df.empty:
        return {"ticker": ticker, "n_articles": 0, "articles": []}
    articles = []
    for _, row in df.head(limit).iterrows():
        pub = row.get("published")
        articles.append(
            {
                "published": pub.isoformat() if pd.notna(pub) else "",
                "title": row.get("title", ""),
                "source": row.get("source", ""),
                "url": row.get("url", ""),
                "summary": str(row.get("summary", ""))[:300],
                "ticker_sentiment_score": _round(row.get("ticker_sentiment_score")),
                "ticker_sentiment_label": row.get("ticker_sentiment_label", ""),
            }
        )
    return {"ticker": ticker, "n_articles": len(articles), "articles": articles}


def read_filing(
    ticker: str,
    form: str = "10-K",
    keyword: str | None = None,
    max_chars: int = 6000,
) -> dict[str, Any]:
    """Plain-text excerpt of the latest 10-K / 10-Q / 8-K. If `keyword` is
    given, the excerpt is centered on the first match."""
    return data.get_filing_text(
        ticker, form=form, keyword=keyword, max_chars=int(max_chars)
    )


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _make_write_memo(memo_dir: Path):
    def write_memo_to_file(filename: str, content: str) -> dict[str, Any]:
        """Write the finished research memo (markdown) into the memos folder."""
        memo_dir.mkdir(parents=True, exist_ok=True)
        stem = _SAFE_NAME.sub("-", Path(filename).stem).strip("-") or "memo"
        path = memo_dir / f"{stem}.md"
        path.write_text(content, encoding="utf-8")
        return {"status": "written", "path": str(path), "chars": len(content)}

    return write_memo_to_file


# ---------------------------------------------------------------------- #
# Schemas + assembly
# ---------------------------------------------------------------------- #

_TICKER = {"type": "string", "description": "US equity/ETF ticker, e.g. NVDA"}

_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_prices": {
        "type": "object",
        "properties": {
            "ticker": _TICKER,
            "lookback_days": {
                "type": "integer",
                "description": "Calendar days back from today (default 30). Ignored if start given.",
            },
            "start": {"type": "string", "description": "ISO date YYYY-MM-DD (optional)."},
            "end": {"type": "string", "description": "ISO date YYYY-MM-DD (optional, default today)."},
        },
        "required": ["ticker"],
    },
    "get_fundamentals": {
        "type": "object",
        "properties": {"ticker": _TICKER},
        "required": ["ticker"],
    },
    "get_news": {
        "type": "object",
        "properties": {
            "ticker": _TICKER,
            "limit": {"type": "integer", "description": "Max articles (default 10)."},
        },
        "required": ["ticker"],
    },
    "read_filing": {
        "type": "object",
        "properties": {
            "ticker": _TICKER,
            "form": {
                "type": "string",
                "enum": ["10-K", "10-Q", "8-K"],
                "description": "Filing type (default 10-K).",
            },
            "keyword": {
                "type": "string",
                "description": "Center the excerpt on the first match of this term (optional).",
            },
            "max_chars": {"type": "integer", "description": "Excerpt length (default 6000)."},
        },
        "required": ["ticker"],
    },
    "write_memo_to_file": {
        "type": "object",
        "properties": {
            "filename": {"type": "string", "description": "Memo file name (slugified; .md added)."},
            "content": {"type": "string", "description": "Full markdown memo body."},
        },
        "required": ["filename", "content"],
    },
}

_DESCRIPTIONS = {
    "get_prices": "Price action for one ticker over a window: latest/first close, "
    "% change, high/low, annualized volatility, and recent daily closes.",
    "get_fundamentals": "Latest annual financials (revenue, net income, FCF, EBITDA, "
    "net debt, shares) and headline + valuation ratios from SEC XBRL filings.",
    "get_news": "Recent news headlines with summaries and per-ticker sentiment scores.",
    "read_filing": "Plain-text excerpt of the most recent 10-K, 10-Q, or 8-K, "
    "optionally centered on a keyword.",
    "write_memo_to_file": "Save the finished research memo as markdown. Call this "
    "LAST, once, with the complete memo.",
}


def build_research_toolbox(memo_dir: str | Path) -> Toolbox:
    """Assemble the read-only research toolbox writing memos into `memo_dir`."""
    memo_dir = Path(memo_dir)
    fns = {
        "get_prices": get_prices,
        "get_fundamentals": get_fundamentals,
        "get_news": get_news,
        "read_filing": read_filing,
        "write_memo_to_file": _make_write_memo(memo_dir),
    }
    tools = [
        Tool(name=name, description=_DESCRIPTIONS[name], parameters=_SCHEMAS[name], fn=fn)
        for name, fn in fns.items()
    ]
    return Toolbox(tools)
