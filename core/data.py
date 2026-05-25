"""Data layer: prices, returns, macro, filings.

Every public function returns a pandas DataFrame or Series with a sensible
index. Raw API objects never escape this module. All callers (notebooks,
agents, the dashboard) talk to this module, not to yfinance/FRED/EDGAR directly.

Sources, all free:
    - prices, dividends, splits, basic fundamentals : yfinance (Yahoo)
    - macro time series                             : FRED (St. Louis Fed)
    - filings metadata                              : SEC EDGAR
    - news (Phase 4)                                : Alpha Vantage free tier

Caching: every fetcher is wrapped in `parquet_cache` and writes to
`data/cache/<subdir>/`. Pass `force_refresh=True` to bypass.
"""

from __future__ import annotations

import html as html_lib
import os
import re
from datetime import date, datetime, timedelta
from typing import Literal

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from core.cache import parquet_cache

load_dotenv()

# ---------------------------------------------------------------------- #
# Constants
# ---------------------------------------------------------------------- #

BENCHMARKS = {
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq-100 ETF",
    "IWM": "Russell 2000 ETF",
    "VTI": "Total US Market ETF",
    "AGG": "US Aggregate Bond ETF",
    "GLD": "Gold ETF",
}

# Commonly-used FRED series IDs with human-readable aliases.
# Add to this as needed. https://fred.stlouisfed.org/
MACRO_SERIES = {
    "fed_funds":       "DFF",          # effective federal funds rate, daily
    "ust_10y":         "DGS10",        # 10-year Treasury constant maturity
    "ust_2y":          "DGS2",         # 2-year Treasury
    "ust_3m":          "DGS3MO",       # 3-month Treasury
    "yield_curve_10y_2y": "T10Y2Y",    # 10y - 2y spread (recession indicator)
    "vix":             "VIXCLS",       # CBOE Volatility Index, daily close
    "cpi":             "CPIAUCSL",     # CPI, all urban, SA, monthly
    "core_cpi":        "CPILFESL",     # core CPI, monthly
    "unemployment":    "UNRATE",       # U-3 unemployment, monthly
    "real_gdp":        "GDPC1",        # real GDP, quarterly
    "credit_spread":   "BAMLH0A0HYM2", # ICE BofA US high yield OAS
    "dxy":             "DTWEXBGS",     # broad trade-weighted dollar
}


# ---------------------------------------------------------------------- #
# Prices & returns
# ---------------------------------------------------------------------- #


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=8))
def _yf_download(tickers: list[str], start: str, end: str, interval: str) -> pd.DataFrame:
    """Thin retry wrapper around yfinance.download."""
    df = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if df.empty:
        raise RuntimeError(f"yfinance returned empty frame for {tickers}")
    return df


@parquet_cache(ttl=timedelta(hours=1), subdir="prices")
def get_prices(
    tickers: list[str] | str,
    start: str | date,
    end: str | date | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Adjusted close prices.

    Returns a DataFrame indexed by date, one column per ticker. Single ticker
    in / single column out (the column is named with the ticker, not 'Close').

    Parameters
    ----------
    tickers : str | list[str]
        Single ticker or list. Case-insensitive.
    start, end : date-like
        Inclusive of `start`, exclusive of `end` (yfinance convention). If
        `end` is None, defaults to today.
    interval : str
        yfinance interval string: '1d', '1wk', '1mo', '1h', etc.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = sorted({t.upper().strip() for t in tickers})
    start_s = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_s = pd.Timestamp(end or datetime.now().date() + timedelta(days=1)).strftime("%Y-%m-%d")

    raw = _yf_download(tickers, start_s, end_s, interval)

    # yfinance returns a MultiIndex column frame for >1 ticker, a flat one for 1.
    # Normalize to: DatetimeIndex, columns = tickers, values = adj close.
    if isinstance(raw.columns, pd.MultiIndex):
        # auto_adjust=True means 'Close' is already adjusted
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index()
    missing = set(tickers) - set(prices.columns)
    if missing:
        logger.warning(f"prices missing for: {missing}")
    return prices


def get_returns(
    tickers: list[str] | str,
    start: str | date,
    end: str | date | None = None,
    interval: str = "1d",
    log: bool = False,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Periodic returns derived from `get_prices`.

    Arithmetic by default (`r = p_t / p_{t-1} - 1`). Set `log=True` for
    log returns. The first row (NaN from the diff) is dropped.
    """
    px = get_prices(tickers, start, end, interval, force_refresh=force_refresh)
    if log:
        import numpy as np
        rets = np.log(px / px.shift(1))
    else:
        rets = px.pct_change()
    return rets.dropna(how="all")


# ---------------------------------------------------------------------- #
# Earnings calendar (yfinance)
# ---------------------------------------------------------------------- #

_EARNINGS_COLMAP = {
    "EPS Estimate": "eps_estimate",
    "Reported EPS": "eps_reported",
    "Surprise(%)": "surprise_pct",
}


@parquet_cache(ttl=timedelta(hours=12), subdir="earnings")
def get_earnings_calendar(ticker: str, limit: int = 12) -> pd.DataFrame:
    """Past and upcoming earnings dates for a ticker, via yfinance.

    Returns a DataFrame indexed by `earnings_date` (most-recent first) with
    columns: eps_estimate, eps_reported, surprise_pct. Future dates have NaN in
    the reported columns — that's how you spot the *next* earnings date. Returns
    an empty (correctly-typed) frame if Yahoo has no earnings data (e.g. ETFs).
    """
    ticker = ticker.upper().strip()
    cols = ["eps_estimate", "eps_reported", "surprise_pct"]
    try:
        raw = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    except Exception as exc:
        logger.warning(f"earnings calendar unavailable for {ticker}: {exc}")
        raw = None
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="earnings_date"))

    df = raw.rename(columns=_EARNINGS_COLMAP)
    df = df[[c for c in cols if c in df.columns]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "earnings_date"
    return df.sort_index(ascending=False)


def next_earnings_date(ticker: str, today: date | None = None) -> pd.Timestamp | None:
    """The next scheduled earnings date at/after `today` (None if unknown)."""
    cal = get_earnings_calendar(ticker)
    if cal.empty:
        return None
    cutoff = pd.Timestamp(today or datetime.now().date())
    upcoming = cal.index[cal.index >= cutoff]
    return upcoming.min() if len(upcoming) else None


# ---------------------------------------------------------------------- #
# Macro (FRED)
# ---------------------------------------------------------------------- #


def _fred_key() -> str:
    key = os.getenv("FRED_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "FRED_API_KEY not set. Get one free at "
            "https://fred.stlouisfed.org/docs/api/api_key.html "
            "and add it to .env."
        )
    return key


@parquet_cache(ttl=timedelta(hours=6), subdir="macro")
def get_fred_series(
    series_id: str,
    start: str | date | None = None,
    end: str | date | None = None,
) -> pd.Series:
    """One FRED series as a date-indexed pandas Series.

    Pass either a raw FRED series ID ('DGS10') or a key from MACRO_SERIES
    ('ust_10y'). The series name is the FRED ID.
    """
    series_id = MACRO_SERIES.get(series_id, series_id)
    from fredapi import Fred

    fred = Fred(api_key=_fred_key())
    s = fred.get_series(series_id, observation_start=start, observation_end=end)
    s.name = series_id
    s.index = pd.to_datetime(s.index)
    return s.dropna()


def get_fred_multi(
    series: list[str],
    start: str | date | None = None,
    end: str | date | None = None,
) -> pd.DataFrame:
    """Multiple FRED series joined on a daily date index (outer join).

    Mixed-frequency series (daily DGS10 + monthly CPI) are forward-filled
    onto the union of dates — handy for plotting and feature engineering,
    less appropriate for regression. The caller is responsible for resampling.
    """
    cols = {}
    for s in series:
        cols[s] = get_fred_series(s, start, end)
    df = pd.DataFrame(cols)
    # Use the human-readable name if MACRO_SERIES had an alias
    rename = {v: k for k, v in MACRO_SERIES.items() if v in df.columns}
    df = df.rename(columns=rename)
    return df


# ---------------------------------------------------------------------- #
# SEC EDGAR (filings metadata only — Phase 1 stub)
# ---------------------------------------------------------------------- #


def _edgar_headers() -> dict[str, str]:
    """SEC requires a descriptive User-Agent. Without it they 403."""
    ua = os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
    if not ua:
        raise RuntimeError(
            "SEC_EDGAR_USER_AGENT not set. Add a line like\n"
            '  SEC_EDGAR_USER_AGENT="Your Name (you@example.com)"\n'
            "to .env. SEC requires this for all EDGAR API calls."
        )
    return {"User-Agent": ua, "Accept": "application/json"}


def ticker_to_cik(ticker: str) -> str:
    """Resolve an equity ticker to its zero-padded 10-digit SEC CIK.

    Downloads SEC's ticker→CIK map (cached by requests' own connection; the
    file is small and rarely changes). Shared by `get_filings` and
    `core.fundamentals`. Raises ValueError if the ticker isn't found.
    """
    ticker = ticker.upper().strip()
    r = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=_edgar_headers(),
        timeout=15,
    )
    r.raise_for_status()
    for row in r.json().values():
        if row["ticker"].upper() == ticker:
            return str(row["cik_str"]).zfill(10)
    raise ValueError(f"no CIK found on EDGAR for ticker {ticker!r}")


# SIC ranges that mark a financial filer (banks, insurers, brokers, REITs, etc.)
# whose financial statements don't fit a standard industrial template.
_FINANCIAL_SIC_RANGE = (6000, 6999)


def get_company_metadata(ticker: str) -> dict[str, str | int | bool]:
    """SEC submissions metadata for a ticker: SIC sector, fiscal year-end, type.

    Returns a flat dict: {cik, name, sic, sic_description, is_financial,
    fiscal_year_end, entity_type, exchanges, category}. `is_financial` is True
    when the SIC code falls in 6000-6999 (finance/insurance/real estate) — used
    by `core.fundamentals` to pick the right statement template. Values are ''
    / 0 when SEC doesn't report them.
    """
    ticker = ticker.upper().strip()
    cik = ticker_to_cik(ticker)
    r = requests.get(
        f"https://data.sec.gov/submissions/CIK{cik}.json",
        headers=_edgar_headers(),
        timeout=15,
    )
    r.raise_for_status()
    j = r.json()
    sic_raw = str(j.get("sic", "")).strip()
    sic = int(sic_raw) if sic_raw.isdigit() else 0
    lo, hi = _FINANCIAL_SIC_RANGE
    return {
        "ticker": ticker,
        "cik": cik,
        "name": j.get("name", ""),
        "sic": sic,
        "sic_description": j.get("sicDescription", ""),
        "is_financial": lo <= sic <= hi,
        "fiscal_year_end": j.get("fiscalYearEnd", ""),
        "entity_type": j.get("entityType", ""),
        "exchanges": ", ".join(j.get("exchanges", []) or []),
        "category": j.get("category", ""),
    }


@parquet_cache(ttl=timedelta(days=1), subdir="filings")
def get_filings(
    ticker: str,
    filing_types: list[str] | None = None,
    limit: int = 20,
) -> pd.DataFrame:
    """Recent SEC filings for a ticker.

    Returns a DataFrame with columns:
        form, filing_date, accession, primary_doc, primary_doc_description, url

    Metadata only — for the structured financial facts, use
    `core.fundamentals.get_fundamentals`, which hits the XBRL companyfacts API.
    """
    filing_types = filing_types or ["10-K", "10-Q", "8-K"]
    ticker = ticker.upper().strip()
    cik = ticker_to_cik(ticker)

    # Pull recent filings
    r = requests.get(
        f"https://data.sec.gov/submissions/CIK{cik}.json",
        headers=_edgar_headers(),
        timeout=15,
    )
    r.raise_for_status()
    recent = r.json()["filings"]["recent"]

    df = pd.DataFrame(
        {
            "form": recent["form"],
            "filing_date": pd.to_datetime(recent["filingDate"]),
            "accession": recent["accessionNumber"],
            "primary_doc": recent["primaryDocument"],
            "primary_doc_description": recent["primaryDocDescription"],
        }
    )
    df = df[df["form"].isin(filing_types)].head(limit).reset_index(drop=True)
    df["url"] = df.apply(
        lambda r: (
            "https://www.sec.gov/Archives/edgar/data/"
            f"{int(cik)}/{r['accession'].replace('-', '')}/{r['primary_doc']}"
        ),
        axis=1,
    )
    df["ticker"] = ticker
    df["cik"] = cik
    return df


# ---------------------------------------------------------------------- #
# Convenience: portfolio-aware loaders
# ---------------------------------------------------------------------- #


def get_portfolio_returns(
    portfolio_tickers: list[str],
    start: str | date,
    end: str | date | None = None,
    include_benchmark: str | None = "SPY",
    log: bool = False,
) -> pd.DataFrame:
    """Returns for portfolio tickers + (optionally) a benchmark column.

    Convenience for the most common research call: "give me returns for what
    I hold plus SPY so I can regress."
    """
    tickers = list(portfolio_tickers)
    if include_benchmark and include_benchmark not in tickers:
        tickers.append(include_benchmark)
    return get_returns(tickers, start, end, log=log)


SnapshotKind = Literal["daily", "weekly", "monthly"]


def resample_returns(returns: pd.DataFrame, kind: SnapshotKind = "weekly") -> pd.DataFrame:
    """Compound daily returns to weekly/monthly. Used by long-horizon backtests."""
    rule = {"daily": "D", "weekly": "W-FRI", "monthly": "ME"}[kind]
    return (1 + returns).resample(rule).prod() - 1


# ---------------------------------------------------------------------- #
# News (Alpha Vantage free tier)
# ---------------------------------------------------------------------- #


def _alpha_vantage_key() -> str:
    key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "ALPHA_VANTAGE_API_KEY not set. Get one free at "
            "https://www.alphavantage.co/support/#api-key and add it to .env."
        )
    return key


@parquet_cache(ttl=timedelta(hours=1), subdir="news")
def get_news(ticker: str, limit: int = 20) -> pd.DataFrame:
    """Recent news articles for a ticker via Alpha Vantage NEWS_SENTIMENT.

    Returns a DataFrame (most-recent first) with columns:
        published, title, source, summary, url, overall_sentiment_label,
        ticker_sentiment_score, ticker_sentiment_label

    `ticker_sentiment_*` are Alpha Vantage's per-article sentiment *for this
    specific ticker* (a number in roughly [-1, 1] and a bucketed label), which
    is more useful than the article-wide `overall_sentiment_label`. Free tier
    is rate-limited (~25 req/day) so results are cached for an hour.
    """
    ticker = ticker.upper().strip()
    r = requests.get(
        "https://www.alphavantage.co/query",
        params={
            "function": "NEWS_SENTIMENT",
            "tickers": ticker,
            "sort": "LATEST",
            "limit": limit,
            "apikey": _alpha_vantage_key(),
        },
        timeout=20,
    )
    r.raise_for_status()
    payload = r.json()

    # Alpha Vantage signals throttling / errors via "Note" / "Information"
    # keys rather than HTTP status codes.
    if "feed" not in payload:
        msg = payload.get("Note") or payload.get("Information") or str(payload)[:200]
        raise RuntimeError(f"Alpha Vantage returned no feed for {ticker}: {msg}")

    rows = []
    for art in payload["feed"][:limit]:
        ts = art.get("time_published", "")
        published = pd.to_datetime(ts, format="%Y%m%dT%H%M%S", errors="coerce")
        # Per-ticker sentiment lives in a nested list keyed by ticker.
        tsent = next(
            (t for t in art.get("ticker_sentiment", []) if t.get("ticker") == ticker),
            {},
        )
        rows.append(
            {
                "published": published,
                "title": art.get("title", ""),
                "source": art.get("source", ""),
                "summary": art.get("summary", ""),
                "url": art.get("url", ""),
                "overall_sentiment_label": art.get("overall_sentiment_label", ""),
                "ticker_sentiment_score": pd.to_numeric(
                    tsent.get("ticker_sentiment_score"), errors="coerce"
                ),
                "ticker_sentiment_label": tsent.get("ticker_sentiment_label", ""),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("published", ascending=False).reset_index(drop=True)
    df["ticker"] = ticker
    return df


# ---------------------------------------------------------------------- #
# SEC filing full text
# ---------------------------------------------------------------------- #

# Crude but dependency-free HTML→text: drop script/style blocks, then tags.
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_BLANKLINES_RE = re.compile(r"\n\s*\n\s*\n+")


def _html_to_text(html: str) -> str:
    """Strip HTML to readable plain text without a parser dependency.

    Good enough for pulling an excerpt out of a SEC filing for an LLM to read;
    not a substitute for a real parser if you need structure.
    """
    text = _SCRIPT_STYLE_RE.sub(" ", html)
    text = _TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)
    text = _WS_RE.sub(" ", text)
    text = _BLANKLINES_RE.sub("\n\n", text)
    return text.strip()


def get_filing_text(
    ticker: str,
    form: str = "10-K",
    keyword: str | None = None,
    max_chars: int = 8000,
) -> dict[str, str]:
    """Plain-text excerpt of the latest filing of `form` for `ticker`.

    Returns a dict: {ticker, form, filing_date, url, excerpt}. `excerpt` is the
    stripped document text, truncated to `max_chars`. If `keyword` is given, the
    excerpt is centered on the first case-insensitive match instead of the head
    of the document — handy for "what does the latest 10-K say about <topic>".

    Returns an `excerpt` of '' (empty) if no filing of that form is found, so
    callers / tools can report 'no filing' rather than raise.
    """
    ticker = ticker.upper().strip()
    filings = get_filings(ticker, filing_types=[form], limit=1)
    if filings.empty:
        return {"ticker": ticker, "form": form, "filing_date": "", "url": "", "excerpt": ""}

    row = filings.iloc[0]
    url = str(row["url"])
    r = requests.get(url, headers={"User-Agent": _edgar_headers()["User-Agent"]}, timeout=30)
    r.raise_for_status()
    text = _html_to_text(r.text)

    if keyword:
        pos = text.lower().find(keyword.lower())
        if pos != -1:
            half = max_chars // 2
            start = max(0, pos - half)
            text = text[start : start + max_chars]
        else:
            text = text[:max_chars]
    else:
        text = text[:max_chars]

    return {
        "ticker": ticker,
        "form": form,
        "filing_date": str(pd.Timestamp(row["filing_date"]).date()),
        "url": url,
        "excerpt": text,
    }
