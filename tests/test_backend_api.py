"""Tests for the FastAPI dashboard backend (app.backend).

Uses fastapi.testclient.TestClient with the data layer + Portfolio.from_csv
monkeypatched against a synthetic book (same pattern as test_portfolio_tools).
The agent endpoints are driven by a scripted fake completion_fn so they run
offline. We also assert no order/execution route exists.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import agents.tools.portfolio_tools as pt
from app.backend.main import create_app
from core.portfolio import Portfolio, Position

TICKERS = ["AAPL", "MSFT", "NVDA"]


@pytest.fixture
def synthetic_market(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-05-01", periods=260, freq="B")
    eq = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0006, 0.012, (260, 3)), axis=0),
        index=idx, columns=TICKERS,
    )
    spy = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0004, 0.010, (260, 1)), axis=0),
        index=idx, columns=["SPY"],
    )
    frame = pd.concat([eq, spy], axis=1)

    def fake_get_prices(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return frame[[c for c in cols if c in frame.columns]]

    def fake_get_returns(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return frame[[c for c in cols if c in frame.columns]].pct_change().dropna()

    monkeypatch.setattr(pt.data, "get_prices", fake_get_prices)
    monkeypatch.setattr(pt.data, "get_returns", fake_get_returns)

    port = Portfolio(
        positions=[
            Position("AAPL", 100, 150.0, dt.date(2024, 1, 1)),
            Position("MSFT", 50, 300.0, dt.date(2024, 1, 1)),
            Position("NVDA", 30, 400.0, dt.date(2024, 1, 1)),
        ],
        cash=5000.0, as_of=dt.date(2026, 5, 1),
    )
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))


def _client(tmp_path: Path, completion_fn=None) -> TestClient:
    memo_dir = tmp_path / "memos"
    proposal_dir = tmp_path / "proposals"
    memo_dir.mkdir()
    proposal_dir.mkdir()
    (memo_dir / "nvda-weekly.md").write_text("# NVDA weekly\nUp 5%.")
    (proposal_dir / "2026-05-01-rebalance.md").write_text("# Rebalance\nBuy AAPL.")
    app = create_app(
        positions_path=tmp_path / "positions.csv",
        memo_dir=memo_dir, proposal_dir=proposal_dir,
        completion_fn=completion_fn,
    )
    return TestClient(app)


# ---- data endpoints ------------------------------------------------- #


def test_health(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_holdings(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/holdings")
    assert r.status_code == 200
    body = r.json()
    assert body["n_positions"] == 3
    assert "CASH" in body["weights"]


def test_risk(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/risk?lookback_days=365")
    assert r.status_code == 200
    assert "sharpe" in r.json() and "beta_to_spy" in r.json()


def test_frontier_has_markers_and_current(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/frontier?n_points=6")
    assert r.status_code == 200
    body = r.json()
    assert len(body["frontier"]) == 6
    assert "max_sharpe" in body["markers"] and "min_variance" in body["markers"]
    assert body["current"] is not None and "vol_pct" in body["current"]


# ---- memos / proposals --------------------------------------------- #


def test_list_and_read_memos(tmp_path: Path, synthetic_market: None) -> None:
    client = _client(tmp_path)
    listing = client.get("/api/memos").json()
    assert any(m["name"] == "nvda-weekly.md" for m in listing)
    content = client.get("/api/memos/nvda-weekly.md").json()
    assert content["content"].startswith("# NVDA weekly")


def test_read_proposal(tmp_path: Path, synthetic_market: None) -> None:
    body = _client(tmp_path).get("/api/proposals/2026-05-01-rebalance.md").json()
    assert "Rebalance" in body["content"]


def test_path_traversal_blocked(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/memos/..%2f..%2fsecrets.md")
    assert r.status_code in (400, 404)


def test_missing_memo_404(tmp_path: Path, synthetic_market: None) -> None:
    r = _client(tmp_path).get("/api/memos/nope.md")
    assert r.status_code == 404


# ---- agent endpoints (scripted fake) -------------------------------- #


def _scripted_completion(responses):
    it = iter(responses)
    return lambda **_: next(it)


class _Obj(dict):
    __getattr__ = dict.get


def _resp(content=None, tool_calls=None) -> _Obj:
    return _Obj(choices=[_Obj(message=_Obj(content=content, tool_calls=tool_calls))])


def test_research_endpoint_runs_with_fake_model(tmp_path: Path, synthetic_market: None) -> None:
    fake = _scripted_completion([_resp(content="NVDA looks strong. (no tools)")])
    r = _client(tmp_path, completion_fn=fake).post("/api/research", json={"query": "nvda?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("NVDA looks strong")
    assert body["file"] is not None  # autosaved memo


def test_rebalance_endpoint_runs_with_fake_model(tmp_path: Path, synthetic_market: None) -> None:
    fake = _scripted_completion([_resp(content="Proposed tilt to AAPL.")])
    r = _client(tmp_path, completion_fn=fake).post("/api/rebalance", json={"query": "rebalance"})
    assert r.status_code == 200
    assert r.json()["file"] is not None


def test_no_order_or_money_routes(tmp_path: Path, synthetic_market: None) -> None:
    app = create_app(positions_path=tmp_path / "positions.csv",
                     memo_dir=tmp_path, proposal_dir=tmp_path)
    paths = " ".join(r.path for r in app.routes).lower()
    for banned in ("order", "buy", "sell", "trade", "transfer", "withdraw", "deposit", "execute"):
        assert banned not in paths, f"forbidden route fragment: {banned}"
