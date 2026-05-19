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
