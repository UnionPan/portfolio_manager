"""Tests for core.data.

Network calls are monkeypatched so these run offline / in CI.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from core import cache as cache_mod
from core import data as data_mod


@pytest.fixture(autouse=True)
def isolate_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache_mod, "CACHE_DIR", tmp_path)


# ---- Prices --------------------------------------------------------- #


def _fake_yf_multi(tickers: list[str], *_args, **_kw) -> pd.DataFrame:
    """Build a fake yfinance MultiIndex frame for multiple tickers."""
    idx = pd.date_range("2025-01-02", periods=5, freq="B")
    cols = pd.MultiIndex.from_product([["Close"], sorted(tickers)])
    data = np.arange(5 * len(tickers), dtype=float).reshape(5, len(tickers)) + 100
    return pd.DataFrame(data, index=idx, columns=cols)


def _fake_yf_single(tickers: list[str], *_args, **_kw) -> pd.DataFrame:
    """Single-ticker yfinance returns a flat-column frame."""
    idx = pd.date_range("2025-01-02", periods=5, freq="B")
    return pd.DataFrame({"Close": np.linspace(100, 110, 5)}, index=idx)


def test_get_prices_multi_ticker_normalizes_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_mod, "_yf_download", _fake_yf_multi)
    px = data_mod.get_prices(["aapl", "spy"], start="2025-01-01", end="2025-01-10")
    assert list(px.columns) == ["AAPL", "SPY"]
    assert px.index.name is None or px.index.tz is None
    assert px.shape == (5, 2)


def test_get_prices_single_ticker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_mod, "_yf_download", _fake_yf_single)
    px = data_mod.get_prices("AAPL", start="2025-01-01", end="2025-01-10")
    assert list(px.columns) == ["AAPL"]


def test_get_prices_dedup_and_uppercases(monkeypatch: pytest.MonkeyPatch) -> None:
    called_with = {}

    def fake(tickers, start, end, interval):
        called_with["tickers"] = tickers
        return _fake_yf_multi(tickers)

    monkeypatch.setattr(data_mod, "_yf_download", fake)
    data_mod.get_prices(["aapl", "AAPL", "spy"], start="2025-01-01", end="2025-01-10")
    assert called_with["tickers"] == ["AAPL", "SPY"]


def test_get_returns_arithmetic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_mod, "_yf_download", _fake_yf_single)
    r = data_mod.get_returns("AAPL", start="2025-01-01", end="2025-01-10")
    assert r.shape[0] == 4  # 5 prices → 4 returns
    # Linear price ramp 100..110: returns are all positive
    assert (r["AAPL"] > 0).all()


def test_get_returns_log(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_mod, "_yf_download", _fake_yf_single)
    r = data_mod.get_returns("AAPL", start="2025-01-01", end="2025-01-10", log=True)
    assert r.shape[0] == 4


def test_resample_returns_weekly() -> None:
    idx = pd.date_range("2025-01-06", periods=10, freq="B")  # Mon-Fri x 2
    r = pd.DataFrame({"X": [0.01] * 10}, index=idx)
    weekly = data_mod.resample_returns(r, kind="weekly")
    # Two business weeks, compounded
    assert len(weekly) == 2
    np.testing.assert_allclose(weekly["X"].values, (1.01**5 - 1, 1.01**5 - 1))


# ---- Macro (FRED) --------------------------------------------------- #


def test_get_fred_series_uses_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Passing 'ust_10y' should resolve to DGS10 before calling Fred."""
    fake_fred = MagicMock()
    fake_fred.get_series.return_value = pd.Series(
        [4.5, 4.6, 4.7], index=pd.date_range("2025-01-01", periods=3)
    )

    monkeypatch.setenv("FRED_API_KEY", "fake")
    monkeypatch.setattr("fredapi.Fred", lambda api_key: fake_fred)

    s = data_mod.get_fred_series("ust_10y", start="2025-01-01")
    fake_fred.get_series.assert_called_once_with(
        "DGS10", observation_start="2025-01-01", observation_end=None
    )
    assert s.name == "DGS10"
    assert len(s) == 3


def test_get_fred_series_raises_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FRED_API_KEY"):
        data_mod.get_fred_series("DGS10")


# ---- EDGAR ---------------------------------------------------------- #


def test_get_filings_raises_without_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError, match="SEC_EDGAR_USER_AGENT"):
        data_mod.get_filings("AAPL")


def test_get_company_metadata_classifies_financial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Tester (t@example.com)")
    monkeypatch.setattr(data_mod, "ticker_to_cik", lambda t: "0000019617")
    resp = MagicMock()
    resp.json.return_value = {
        "name": "JPMorgan Chase & Co",
        "sic": "6022",
        "sicDescription": "State commercial banks",
        "fiscalYearEnd": "1231",
        "entityType": "operating",
        "exchanges": ["NYSE"],
        "category": "Large accelerated filer",
    }
    resp.raise_for_status.return_value = None
    monkeypatch.setattr(data_mod.requests, "get", lambda *a, **k: resp)

    meta = data_mod.get_company_metadata("JPM")
    assert meta["sic"] == 6022
    assert meta["is_financial"] is True
    assert meta["name"].startswith("JPMorgan")


def test_get_company_metadata_general_filer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Tester (t@example.com)")
    monkeypatch.setattr(data_mod, "ticker_to_cik", lambda t: "0000320193")
    resp = MagicMock()
    resp.json.return_value = {"name": "Apple Inc.", "sic": "3571",
                             "sicDescription": "Electronic computers"}
    resp.raise_for_status.return_value = None
    monkeypatch.setattr(data_mod.requests, "get", lambda *a, **k: resp)

    meta = data_mod.get_company_metadata("AAPL")
    assert meta["sic"] == 3571
    assert meta["is_financial"] is False


# ---- Earnings calendar ---------------------------------------------- #


def _fake_earnings_frame() -> pd.DataFrame:
    idx = pd.DatetimeIndex(
        [pd.Timestamp("2026-07-30"), pd.Timestamp("2026-04-30"), pd.Timestamp("2026-01-30")],
        name="Earnings Date",
    )
    return pd.DataFrame(
        {
            "EPS Estimate": [1.20, 1.10, 1.05],
            "Reported EPS": [float("nan"), 1.15, 1.08],  # first is upcoming
            "Surprise(%)": [float("nan"), 4.5, 2.9],
        },
        index=idx,
    )


def test_get_earnings_calendar_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ticker = MagicMock()
    fake_ticker.get_earnings_dates.return_value = _fake_earnings_frame()
    monkeypatch.setattr(data_mod.yf, "Ticker", lambda t: fake_ticker)

    df = data_mod.get_earnings_calendar("AAPL")
    assert list(df.columns) == ["eps_estimate", "eps_reported", "surprise_pct"]
    assert df.index.name == "earnings_date"
    # most-recent first
    assert df.index[0] == pd.Timestamp("2026-07-30")


def test_get_earnings_calendar_empty_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ticker = MagicMock()
    fake_ticker.get_earnings_dates.side_effect = RuntimeError("yahoo down")
    monkeypatch.setattr(data_mod.yf, "Ticker", lambda t: fake_ticker)

    df = data_mod.get_earnings_calendar("ZZZZ")
    assert df.empty
    assert list(df.columns) == ["eps_estimate", "eps_reported", "surprise_pct"]


def test_next_earnings_date(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ticker = MagicMock()
    fake_ticker.get_earnings_dates.return_value = _fake_earnings_frame()
    monkeypatch.setattr(data_mod.yf, "Ticker", lambda t: fake_ticker)

    nxt = data_mod.next_earnings_date("AAPL", today=pd.Timestamp("2026-05-22").date())
    assert nxt == pd.Timestamp("2026-07-30")


# ---- News & filing text --------------------------------------------- #


def test_get_news_parses_feed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "fake")
    resp = MagicMock()
    resp.json.return_value = {
        "feed": [
            {
                "title": "NVDA soars",
                "url": "http://x",
                "time_published": "20260521T133000",
                "source": "Reuters",
                "summary": "good news",
                "overall_sentiment_label": "Bullish",
                "ticker_sentiment": [
                    {"ticker": "NVDA", "ticker_sentiment_score": "0.55",
                     "ticker_sentiment_label": "Bullish"}
                ],
            }
        ]
    }
    resp.raise_for_status.return_value = None
    monkeypatch.setattr(data_mod.requests, "get", lambda *a, **k: resp)

    df = data_mod.get_news("nvda", limit=5)
    assert len(df) == 1
    assert df.iloc[0]["title"] == "NVDA soars"
    assert df.iloc[0]["ticker_sentiment_score"] == 0.55


def test_get_news_raises_on_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "fake")
    resp = MagicMock()
    resp.json.return_value = {"Note": "rate limited"}
    resp.raise_for_status.return_value = None
    monkeypatch.setattr(data_mod.requests, "get", lambda *a, **k: resp)
    with pytest.raises(RuntimeError, match="no feed"):
        data_mod.get_news("NVDA")


def test_get_filing_text_strips_html(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Tester (t@example.com)")
    filings = pd.DataFrame(
        {"form": ["10-K"], "filing_date": [pd.Timestamp("2026-02-01")],
         "url": ["http://sec/doc.htm"]}
    )
    monkeypatch.setattr(data_mod, "get_filings", lambda *a, **k: filings)
    resp = MagicMock()
    resp.text = "<html><body><p>Risk factors: competition &amp; rates.</p></body></html>"
    resp.raise_for_status.return_value = None
    monkeypatch.setattr(data_mod.requests, "get", lambda *a, **k: resp)

    out = data_mod.get_filing_text("META", form="10-K", keyword="Risk")
    assert "Risk factors" in out["excerpt"]
    assert "&" in out["excerpt"]  # entity unescaped
    assert "<p>" not in out["excerpt"]


def test_get_filing_text_no_filing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_mod, "get_filings", lambda *a, **k: pd.DataFrame())
    out = data_mod.get_filing_text("ZZZZ", form="10-K")
    assert out["excerpt"] == ""
