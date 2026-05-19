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

import os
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


@parquet_cache(ttl=timedelta(days=1), subdir="filings")
def get_filings(
    ticker: str,
    filing_types: list[str] | None = None,
    limit: int = 20,
) -> pd.DataFrame:
    """Recent SEC filings for a ticker.

    Returns a DataFrame with columns:
        form, filing_date, accession, primary_doc, primary_doc_description, url

    Phase 1 only fetches metadata. Phase 3 will add a `parse_filing` that
    pulls the XBRL financial facts out of the primary document.
    """
    filing_types = filing_types or ["10-K", "10-Q", "8-K"]
    ticker = ticker.upper().strip()

    # Resolve ticker → CIK
    r = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=_edgar_headers(),
        timeout=15,
    )
    r.raise_for_status()
    table = r.json()
    cik = None
    for row in table.values():
        if row["ticker"].upper() == ticker:
            cik = str(row["cik_str"]).zfill(10)
            break
    if cik is None:
        raise ValueError(f"no CIK found on EDGAR for ticker {ticker!r}")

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
