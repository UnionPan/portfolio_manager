"""Tests for the agent tools layer (agents.tools).

Core data functions are monkeypatched, so these run offline. We test that each
tool returns the compact JSON-able shape the agent relies on, that the Toolbox
routes/serializes correctly, and that tool exceptions are surfaced as error
payloads rather than crashing the loop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.tools import build_research_toolbox
from agents.tools import research_tools as rt
from agents.tools.base import Tool, Toolbox

# ---- individual tools ----------------------------------------------- #


def test_get_prices_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = pd.date_range("2026-01-02", periods=10, freq="B")
    prices = pd.DataFrame({"NVDA": np.linspace(100, 120, 10)}, index=idx)
    monkeypatch.setattr(rt.data, "get_prices", lambda *a, **k: prices)

    out = rt.get_prices("nvda", lookback_days=20)
    assert out["ticker"] == "NVDA"
    assert out["n_obs"] == 10
    assert out["first_close"] == 100.0
    assert out["last_close"] == 120.0
    assert out["pct_change"] == pytest.approx(20.0, abs=0.01)
    assert out["period_high"] == 120.0
    assert out["annualized_vol_pct"] is not None
    assert len(out["recent_closes"]) == 7


def test_get_prices_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rt.data, "get_prices", lambda *a, **k: pd.DataFrame())
    out = rt.get_prices("ZZZZ")
    assert "error" in out


def test_get_fundamentals(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFund:
        entity_name = "Apple Inc."

        def latest(self):
            return {"revenue": 4.0e11, "net_income": 1.0e11, "free_cash_flow": 9.0e10}

    monkeypatch.setattr(rt.fundamentals, "get_fundamentals", lambda *a, **k: FakeFund())
    monkeypatch.setattr(
        rt.fundamentals, "financial_ratios",
        lambda *a, **k: pd.Series({"pe": 30.0, "net_margin": 0.25, "roe": float("nan")}),
    )
    monkeypatch.setattr(rt.data, "get_prices",
                        lambda *a, **k: pd.DataFrame({"AAPL": [200.0, 201.0]}))

    out = rt.get_fundamentals("aapl")
    assert out["entity_name"] == "Apple Inc."
    assert out["ratios"]["pe"] == 30.0
    assert "roe" not in out["ratios"]  # NaN dropped
    assert out["latest_price"] == 201.0


def test_get_fundamentals_etf_no_data(monkeypatch: pytest.MonkeyPatch) -> None:
    class Empty:
        entity_name = ""

        def latest(self):
            return {}

    monkeypatch.setattr(rt.fundamentals, "get_fundamentals", lambda *a, **k: Empty())
    out = rt.get_fundamentals("SPY")
    assert "error" in out


def test_get_news(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame(
        {
            "published": [pd.Timestamp("2026-05-20 09:00")],
            "title": ["AMD launches chip"],
            "source": ["Reuters"],
            "url": ["http://x"],
            "summary": ["a" * 500],
            "ticker_sentiment_score": [0.42],
            "ticker_sentiment_label": ["Bullish"],
        }
    )
    monkeypatch.setattr(rt.data, "get_news", lambda *a, **k: df)
    out = rt.get_news("amd", limit=5)
    assert out["n_articles"] == 1
    art = out["articles"][0]
    assert art["title"] == "AMD launches chip"
    assert len(art["summary"]) == 300  # truncated
    assert art["ticker_sentiment_score"] == 0.42


def test_get_news_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rt.data, "get_news", lambda *a, **k: pd.DataFrame())
    out = rt.get_news("AMD")
    assert out["n_articles"] == 0 and out["articles"] == []


def test_read_filing(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"ticker": "META", "form": "10-K", "filing_date": "2026-02-01",
               "url": "http://sec", "excerpt": "Risk factors include competition."}
    monkeypatch.setattr(rt.data, "get_filing_text", lambda *a, **k: payload)
    out = rt.read_filing("meta", form="10-K", keyword="risk")
    assert out["excerpt"].startswith("Risk factors")


def test_write_memo_to_file(tmp_path: Path) -> None:
    tb = build_research_toolbox(tmp_path)
    result = json.loads(tb.call("write_memo_to_file", {"filename": "NVDA weekly!!", "content": "# Hi\n"}))
    assert result["status"] == "written"
    written = Path(result["path"])
    assert written.exists()
    assert written.name == "NVDA-weekly.md"  # slugified, .md added
    assert written.read_text() == "# Hi\n"


# ---- Toolbox -------------------------------------------------------- #


def test_toolbox_schemas_and_names(tmp_path: Path) -> None:
    tb = build_research_toolbox(tmp_path)
    assert set(tb.names) == {
        "get_prices", "get_fundamentals", "get_news", "read_filing", "write_memo_to_file"
    }
    schemas = tb.schemas()
    assert all(s["type"] == "function" for s in schemas)
    assert all("name" in s["function"] and "parameters" in s["function"] for s in schemas)


def test_toolbox_unknown_tool(tmp_path: Path) -> None:
    tb = build_research_toolbox(tmp_path)
    out = json.loads(tb.call("does_not_exist", {}))
    assert "error" in out
    assert tb.calls[-1].ok is False


def test_toolbox_tool_exception_is_caught() -> None:
    def boom(**_):
        raise ValueError("kaboom")

    tb = Toolbox([Tool("boom", "d", {"type": "object", "properties": {}}, boom)])
    out = json.loads(tb.call("boom", {}))
    assert "kaboom" in out["error"]
    assert tb.calls[-1].ok is False  # recorded as failure, loop survives


def test_toolbox_reset(tmp_path: Path) -> None:
    tb = build_research_toolbox(tmp_path)
    tb.call("write_memo_to_file", {"filename": "x", "content": "y"})
    assert tb.calls
    tb.reset()
    assert tb.calls == []
