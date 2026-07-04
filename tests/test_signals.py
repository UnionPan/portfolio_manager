"""Tests for core.signals — canonical technical / market-signal indicators.

Deterministic synthetic price series, fully offline. Each indicator is checked
against a hand-computable edge case (constant, monotone, or a constructed
crossover) so a regression in the math is caught, not just a shape change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import signals


def _series(values: list[float], start: str = "2024-01-02") -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq="B")
    return pd.Series(values, index=idx, name="TEST")


@pytest.fixture
def rising() -> pd.Series:
    """A strictly increasing price path (300 business days)."""
    return _series(list(100 * (1.001 ** np.arange(300))))


@pytest.fixture
def falling() -> pd.Series:
    return _series(list(100 * (0.999 ** np.arange(300))))


# ---- Simple moving average ---- #


def test_sma_matches_rolling_mean() -> None:
    px = _series([1, 2, 3, 4, 5])
    sma = signals.simple_moving_average(px, window=3)
    assert np.isnan(sma.iloc[1])
    assert sma.iloc[2] == pytest.approx(2.0)  # mean(1,2,3)
    assert sma.iloc[4] == pytest.approx(4.0)  # mean(3,4,5)


# ---- RSI ---- #


def test_rsi_bounds_and_extremes(rising: pd.Series, falling: pd.Series) -> None:
    up = signals.rsi(rising, window=14).dropna()
    down = signals.rsi(falling, window=14).dropna()
    assert (up >= 0).all() and (up <= 100).all()
    # Uninterrupted gains → RSI pinned near 100; uninterrupted losses → near 0.
    assert up.iloc[-1] > 99
    assert down.iloc[-1] < 1


# ---- MACD ---- #


def test_macd_zero_on_constant_series() -> None:
    px = _series([50.0] * 100)
    macd = signals.macd(px)
    assert set(macd.columns) == {"macd", "signal", "hist"}
    assert macd["macd"].iloc[-1] == pytest.approx(0.0, abs=1e-9)
    assert macd["hist"].iloc[-1] == pytest.approx(0.0, abs=1e-9)


# ---- Bollinger %B ---- #


def test_bollinger_pct_b_positions() -> None:
    # Flat then a spike: the spike day sits far above the band → %B > 1.
    px = _series([100.0] * 25 + [130.0])
    bb = signals.bollinger(px, window=20, n_std=2.0)
    assert {"lower", "mid", "upper", "pct_b"} <= set(bb.columns)
    assert bb["pct_b"].iloc[-1] > 1.0


def test_bollinger_pct_b_half_at_mid() -> None:
    rng = np.random.default_rng(0)
    px = _series(list(100 + rng.normal(0, 1, 60).cumsum()))
    bb = signals.bollinger(px, window=20, n_std=2.0)
    # %B = 0.5 exactly when price equals the moving average (mid band).
    on_mid = (px - bb["mid"]).abs().idxmin()
    assert bb.loc[on_mid, "pct_b"] == pytest.approx(0.5, abs=0.05)


# ---- Realized volatility ---- #


def test_realized_vol_zero_on_constant() -> None:
    px = _series([100.0] * 60)
    vol = signals.realized_vol(px, window=20)
    assert vol.dropna().iloc[-1] == pytest.approx(0.0, abs=1e-12)


def test_realized_vol_annualizes() -> None:
    rng = np.random.default_rng(1)
    rets = rng.normal(0, 0.01, 300)
    px = _series(list(100 * np.cumprod(1 + rets)))
    vol = signals.realized_vol(px, window=60, periods_per_year=252).dropna()
    # Roughly daily-std * sqrt(252); generous band for sampling noise.
    assert 0.10 < vol.iloc[-1] < 0.22


# ---- Momentum / trailing return ---- #


def test_trailing_return_manual() -> None:
    px = _series([100.0] * 10 + [110.0])  # 10 business days later, +10%
    assert signals.trailing_return(px, lookback=10) == pytest.approx(0.10)


def test_trailing_return_none_when_insufficient() -> None:
    px = _series([100.0, 101.0])
    assert signals.trailing_return(px, lookback=50) is None


# ---- Distance from trailing high ---- #


def test_distance_from_high_zero_at_new_high(rising: pd.Series) -> None:
    # Strictly rising → always at a new high → distance 0.
    assert signals.distance_from_high(rising, window=100) == pytest.approx(0.0)


def test_distance_from_high_negative_after_drop() -> None:
    px = _series([100.0, 120.0, 90.0])
    # Last close 90 vs trailing high 120 → -25%.
    assert signals.distance_from_high(px, window=10) == pytest.approx(-0.25)


# ---- compute_signals snapshot ---- #


def test_compute_signals_snapshot_fields(rising: pd.Series) -> None:
    market = _series(list(100 * (1.0005 ** np.arange(300))))
    snap = signals.compute_signals(rising, market=market)
    d = snap.to_dict()
    for key in (
        "ticker",
        "last_close",
        "rsi_14",
        "trend",
        "realized_vol_pct",
        "dist_from_high_pct",
        "beta",
    ):
        assert key in d
    assert d["ticker"] == "TEST"
    # Rising series with a rising market → uptrend, overbought RSI, beta finite.
    assert d["trend"] == "uptrend"
    assert d["rsi_signal"] == "overbought"
    assert np.isfinite(d["beta"])


def test_compute_signals_golden_cross_flag() -> None:
    # SMA50 above SMA200 on a long uptrend → golden cross True.
    up = _series(list(100 * (1.001 ** np.arange(300))))
    snap = signals.compute_signals(up)
    assert snap.golden_cross is True


def test_compute_signals_without_market_has_no_beta(rising: pd.Series) -> None:
    snap = signals.compute_signals(rising)
    assert snap.beta is None
    assert snap.to_dict()["beta"] is None
