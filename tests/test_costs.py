"""Tests for core.costs: spread estimates and the engine's cost term."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import costs


def _quotes() -> pd.DataFrame:
    rows = []
    for day in ("2026-10-01", "2026-10-02"):
        for hour, minute in ((10, 0), (10, 30), (11, 0), (15, 0), (15, 30)):
            ts = pd.Timestamp(f"{day} {hour:02d}:{minute:02d}", tz="America/New_York").tz_convert("UTC")
            rows.append({"symbol": "LIQ", "snapshot_ts": ts, "bid": 99.99, "ask": 100.01})   # 1 bp half-spread
            wide = 0.30 if hour == 15 else 2.0                                              # wider in the morning
            rows.append({"symbol": "ILL", "snapshot_ts": ts, "bid": 10 - wide / 2 / 10, "ask": 10 + wide / 2 / 10})
            rows.append({"symbol": "BAD", "snapshot_ts": ts, "bid": 0.0, "ask": 5.0})        # no bid: ignored
    return pd.DataFrame(rows)


def test_half_spreads_use_the_last_hour() -> None:
    s = costs.half_spreads(_quotes())
    assert s["LIQ"] == pytest.approx(1e-4)
    assert s["ILL"] == pytest.approx(0.0015, rel=1e-6)          # last hour, not the wide morning quotes
    assert "BAD" not in s.index
    assert costs.half_spreads(_quotes(), hour=None)["ILL"] > s["ILL"]


def test_cost_model() -> None:
    m = costs.CostModel.from_quotes(_quotes(), borrow={"ILL": 0.10})
    w_prev = pd.Series({"LIQ": 0.5, "ILL": 0.5})
    w = pd.Series({"LIQ": 0.8, "ILL": -0.1, "NEW": 0.3})
    expected_trade = 1e-4 * 0.3 + 0.0015 * 0.6 + costs.DEFAULT_HALF_SPREAD * 0.3
    expected_borrow = 0.10 * 0.1 * 5 / 252
    assert m.cost(w, w_prev, horizon=5) == pytest.approx(expected_trade + expected_borrow)
    b = m.breakdown(w, w_prev, horizon=5)
    assert b.loc["ILL", "borrow_cost"] == pytest.approx(expected_borrow) and b.loc["LIQ", "borrow_cost"] == 0
    assert m.cost(w_prev, w_prev, horizon=5) == 0.0              # no trade, no shorts: free
    assert np.allclose(m.spreads(["NEW"]), costs.DEFAULT_HALF_SPREAD)
