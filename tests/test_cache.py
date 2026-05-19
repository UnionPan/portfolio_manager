"""Tests for the parquet cache decorator.

These don't touch the network — they verify the caching semantics work
(hit/miss, TTL expiry, force_refresh, Series round-trip).
"""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from core import cache as cache_mod
from core.cache import clear_cache, parquet_cache


@pytest.fixture(autouse=True)
def isolate_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point CACHE_DIR at a tmp dir per test so we don't pollute the project's cache."""
    monkeypatch.setattr(cache_mod, "CACHE_DIR", tmp_path)


def test_cache_hit_returns_same_data() -> None:
    call_count = {"n": 0}

    @parquet_cache(ttl=timedelta(hours=1))
    def fetch(a: int, b: int) -> pd.DataFrame:
        call_count["n"] += 1
        return pd.DataFrame({"sum": [a + b]})

    first = fetch(1, 2)
    second = fetch(1, 2)
    assert call_count["n"] == 1  # second call hit cache
    pd.testing.assert_frame_equal(first, second)


def test_cache_miss_on_different_args() -> None:
    call_count = {"n": 0}

    @parquet_cache(ttl=timedelta(hours=1))
    def fetch(a: int) -> pd.DataFrame:
        call_count["n"] += 1
        return pd.DataFrame({"a": [a]})

    fetch(1)
    fetch(2)
    fetch(3)
    assert call_count["n"] == 3


def test_force_refresh_bypasses_cache() -> None:
    call_count = {"n": 0}

    @parquet_cache(ttl=timedelta(hours=1))
    def fetch() -> pd.DataFrame:
        call_count["n"] += 1
        return pd.DataFrame({"x": [call_count["n"]]})

    fetch()
    fetch(force_refresh=True)
    assert call_count["n"] == 2


def test_ttl_expiry_triggers_refetch() -> None:
    call_count = {"n": 0}

    @parquet_cache(ttl=timedelta(milliseconds=50))
    def fetch() -> pd.DataFrame:
        call_count["n"] += 1
        return pd.DataFrame({"x": [1]})

    fetch()
    time.sleep(0.1)
    fetch()
    assert call_count["n"] == 2


def test_series_round_trip() -> None:
    """Series should come back as Series, not as a 1-column DataFrame."""

    @parquet_cache(ttl=timedelta(hours=1))
    def fetch() -> pd.Series:
        return pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2025-01-01", periods=3))

    first = fetch()
    second = fetch()
    assert isinstance(first, pd.Series)
    assert isinstance(second, pd.Series)
    # Parquet round-trip drops index frequency metadata; values must match.
    pd.testing.assert_series_equal(first, second, check_freq=False)


def test_clear_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    @parquet_cache(ttl=timedelta(hours=1), subdir="prices")
    def fetch(x: int) -> pd.DataFrame:
        return pd.DataFrame({"x": [x]})

    fetch(1)
    fetch(2)
    n = clear_cache("prices")
    assert n == 2
