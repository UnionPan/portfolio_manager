"""Tests for the portfolio agent tools (agents.tools.portfolio_tools).

The price/return data layer and `Portfolio.from_csv` are monkeypatched, so
these run offline against a synthetic 3-asset book. We check the compact output
shapes, that weights are well-formed, that the rebalance is analysis-only, and
that Black-Litterman views tilt the optimizer.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import agents.tools.portfolio_tools as pt
from core.portfolio import OptionHolding, Portfolio, Position

TICKERS = ["AAPL", "MSFT", "NVDA"]


@pytest.fixture
def synthetic_market(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the data layer + Portfolio.from_csv with a deterministic book."""
    rng = np.random.default_rng(7)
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
        cash=5000.0,
        as_of=dt.date(2026, 5, 1),
    )
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))


@pytest.fixture
def toolbox(tmp_path: Path, synthetic_market: None):
    return pt.build_portfolio_toolbox("ignored.csv", tmp_path)


def _call(toolbox, name, args=None):
    return json.loads(toolbox.call(name, args or {}))


def test_toolbox_names(toolbox) -> None:
    assert set(toolbox.names) == {
        "load_portfolio", "risk_summary", "compute_efficient_frontier",
        "optimize_portfolio", "propose_rebalance", "stress_test",
        "factor_decomposition", "apply_views", "engine_proposal", "write_proposal_to_file",
    }


def test_load_portfolio(toolbox) -> None:
    out = _call(toolbox, "load_portfolio")
    assert out["n_positions"] == 3
    assert "CASH" in out["weights"]
    assert out["market_value"] > 0
    # today's move: shares x (last price - the session before), per position and in total
    px = pt.data.get_prices(TICKERS)
    shares = {"AAPL": 100, "MSFT": 50, "NVDA": 30}
    for t, n in shares.items():
        assert out["day_change"][t] == pytest.approx(n * (px[t].iloc[-1] - px[t].iloc[-2]), abs=0.01)
    assert out["day_pnl"] == pytest.approx(sum(out["day_change"].values()), abs=0.03)
    assert out["prices_date"] == str(px.index[-1].date())
    assert out["sectors"] == {"AAPL": "Electronic Technology", "MSFT": "Technology Services",
                              "NVDA": "Electronic Technology"}
    assert out["industries"]["NVDA"] == "Semiconductors" and out["industries"]["MSFT"] == "Packaged Software"
    assert out["themes"] == {"AAPL": "Mega-cap Platforms", "MSFT": "Mega-cap Platforms",
                             "NVDA": "Compute & Data-center Chips"}


def test_load_portfolio_prices_the_book_as_robinhood_shows_it(tmp_path: Path, synthetic_market: None) -> None:
    """After hours: the account value at the latest trades, today's move from Robinhood's previous
    close, and the risk tools still on daily closes."""
    from core.broker import LiveQuote

    quotes = {"AAPL": LiveQuote(200.0, 190.0, "extended", "2026-10-14T23:26:45Z"),
              "MSFT": LiveQuote(400.0, 410.0, "regular", "2026-10-14T20:00:00Z")}   # NVDA: no quote
    tools = pt._make_tools(Path("ignored.csv"), tmp_path, live_quotes=lambda tickers: quotes)
    out = tools["load_portfolio"]()
    nvda_close = float(pt.data.get_prices(["NVDA"])["NVDA"].iloc[-1])
    assert out["market_value"] == pytest.approx(100 * 200.0 + 50 * 400.0 + 30 * nvda_close + 5000.0, abs=0.01)
    assert out["day_change"]["AAPL"] == pytest.approx(100 * (200.0 - 190.0))
    assert out["day_change"]["MSFT"] == pytest.approx(50 * (400.0 - 410.0))
    assert (out["price_source"], out["priced_at"], out["price_note"]) == ("extended", "2026-10-14T23:26:45Z", None)
    quotes["AAPL"] = LiveQuote(200.0, 190.0, "overnight", "2026-10-15T02:36:40Z")   # one overnight trade names the book's source
    assert tools["load_portfolio"]()["price_source"] == "overnight"


def test_load_portfolio_falls_back_to_the_close_without_live_quotes(tmp_path: Path, synthetic_market: None) -> None:
    def expired(tickers):
        raise RuntimeError("The saved Robinhood login expired")

    out = pt._make_tools(Path("ignored.csv"), tmp_path, live_quotes=expired)["load_portfolio"]()
    closed = pt._make_tools(Path("ignored.csv"), tmp_path)["load_portfolio"]()
    assert out["market_value"] == closed["market_value"] and out["price_source"] == "close"
    assert "login expired" in out["price_note"] and closed["price_note"] is None


def test_sectors_fall_back_to_other(tmp_path: Path) -> None:
    (tmp_path / "u.csv").write_text("symbol,name,asset_class,sector,industry,theme,reason,history_start\n"
                                    "AAA,A,stock,Tech,Software,Cloud,x,\n")
    assert pt._classify(["AAA", "ZZZ"], tmp_path / "u.csv") == ({"AAA": "Tech", "ZZZ": "Other"},
                                                                {"AAA": "Software", "ZZZ": "Other"},
                                                                {"AAA": "Cloud", "ZZZ": "Other"})
    assert pt._classify(["AAA"], tmp_path / "missing.csv") == ({"AAA": "Other"},) * 3


def test_risk_summary(toolbox) -> None:
    out = _call(toolbox, "risk_summary", {"lookback_days": 365})
    for key in ("annualized_vol_pct", "sharpe", "max_drawdown_pct", "beta_to_spy"):
        assert key in out
    assert out["n_obs"] > 100
    # 95% VaR is the 5% tail of daily returns (a loss), and the expected shortfall is worse
    assert out["cvar_95_pct"] < out["var_95_pct"] < 0


def test_optimize_weights_sum_to_one(toolbox) -> None:
    out = _call(toolbox, "optimize_portfolio", {"objective": "max_sharpe"})
    assert abs(sum(out["weights"].values()) - 1.0) < 1e-6
    assert "expected_return_pct" in out and "sharpe" in out


def test_optimize_respects_max_weight(toolbox) -> None:
    out = _call(toolbox, "optimize_portfolio",
                {"objective": "min_variance", "max_weight": 0.5})
    assert all(w <= 0.5 + 1e-6 for w in out["weights"].values())


def test_propose_rebalance_is_analysis_only(toolbox) -> None:
    out = _call(toolbox, "propose_rebalance", {"objective": "min_variance"})
    assert len(out["trades"]) == 3
    assert "turnover_pct" in out
    assert "No order" in out["note"]
    for tr in out["trades"]:
        assert tr["action"] in {"BUY", "SELL", "HOLD"}
        assert {"ticker", "current_weight", "target_weight", "delta_weight"} <= tr.keys()


def test_stress_test(toolbox) -> None:
    out = _call(toolbox, "stress_test", {"market_shock_pct": -10.0})
    assert "portfolio_beta" in out
    assert "estimated_dollar_impact" in out
    assert "-10" in out["scenario"]


def test_apply_views_tilts_toward_bullish_name(toolbox) -> None:
    out = _call(toolbox, "apply_views", {
        "views": [{"assets": ["NVDA"], "weights": [1.0], "view_return": 0.30, "confidence": 0.7}],
    })
    assert abs(sum(out["optimal_weights"].values()) - 1.0) < 1e-6
    # A strongly bullish absolute view on NVDA should tilt toward it.
    assert out["tilt_vs_current"]["NVDA"] > 0


def test_write_proposal(toolbox, tmp_path: Path) -> None:
    out = _call(toolbox, "write_proposal_to_file",
                {"filename": "rebalance May!!", "content": "# Plan\n"})
    assert out["status"] == "written"
    written = Path(out["path"])
    assert written.exists() and written.name == "rebalance-May.md"


def test_compute_efficient_frontier(toolbox) -> None:
    out = _call(toolbox, "compute_efficient_frontier", {"n_points": 4})
    assert out["n_points"] == 4
    assert len(out["frontier"]) == 4
    assert all("achieved_vol_pct" in p for p in out["frontier"])


@pytest.fixture
def short_history_market(monkeypatch: pytest.MonkeyPatch) -> None:
    """A book where one holding is a 10-day-old IPO and one has no data at all.

    Without column filtering, the row-wise dropna() alignment reduces the
    common sample to zero rows and the covariance estimator blows up.
    """
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-05-01", periods=260, freq="B")
    cols = ["AAPL", "MSFT", "NVDA", "SPY"]
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0006, 0.012, (260, 4)), axis=0),
        index=idx, columns=cols,
    )
    prices["NEWIPO"] = np.nan
    prices.loc[prices.index[-11:], "NEWIPO"] = 100 * np.cumprod(
        1 + rng.normal(0.0, 0.02, 11)
    )
    prices["NODATA"] = np.nan
    rets = prices.pct_change(fill_method=None).iloc[1:]

    def fake_get_prices(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return prices[[c for c in cols if c in prices.columns]]

    def fake_get_returns(t, *a, **k):
        cols = [t] if isinstance(t, str) else list(t)
        return rets[[c for c in cols if c in rets.columns]]

    monkeypatch.setattr(pt.data, "get_prices", fake_get_prices)
    monkeypatch.setattr(pt.data, "get_returns", fake_get_returns)

    port = Portfolio(
        positions=[
            Position("AAPL", 100, 150.0),
            Position("MSFT", 50, 300.0),
            Position("NVDA", 30, 400.0),
            Position("NEWIPO", 10, 100.0),
            Position("NODATA", 19, 15.0),
        ],
        cash=5000.0,
        as_of=dt.date(2026, 5, 1),
    )
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))


@pytest.fixture
def short_history_toolbox(tmp_path: Path, short_history_market: None):
    return pt.build_portfolio_toolbox("ignored.csv", tmp_path)


def test_frontier_survives_short_history_holdings(short_history_toolbox) -> None:
    out = _call(short_history_toolbox, "compute_efficient_frontier", {"n_points": 4})
    assert "error" not in out
    assert len(out["frontier"]) == 4
    tickers_in_weights = set(out["frontier"][0]["weights"])
    assert tickers_in_weights == {"AAPL", "MSFT", "NVDA"}
    assert set(out["excluded_tickers"]) == {"NEWIPO", "NODATA"}


def test_risk_summary_survives_short_history_holdings(short_history_toolbox) -> None:
    out = _call(short_history_toolbox, "risk_summary", {"lookback_days": 365})
    assert "error" not in out
    assert out["n_obs"] > 100


def test_long_short_book_is_measured_at_its_real_size(tmp_path: Path, synthetic_market: None,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """A long/short book with a small net must not be scaled up by 1 / net."""
    port = Portfolio(positions=[Position("AAPL", 100, 150.0), Position("MSFT", -90, 300.0)],
                     cash=10_000.0, as_of=dt.date(2026, 5, 1))
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))
    tb = pt.build_portfolio_toolbox("ignored.csv", tmp_path)
    w = pd.Series(_call(tb, "load_portfolio")["weights"]).drop("CASH")
    out = _call(tb, "risk_summary", {"lookback_days": 365})
    # the synthetic names have ~19% vol each: the book cannot be far above that per unit of gross
    assert 0 < out["annualized_vol_pct"] < 25 * w.abs().sum()
    assert out["max_drawdown_pct"] > -60
    assert np.sign(pt._equity_weights(w)).tolist() == np.sign(w).tolist()


def test_holdings_count_an_option_as_the_stock_it_moves_like(tmp_path: Path, synthetic_market: None,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """The holdings every card reads: a short SPY put (no SPY shares held) is priced with the
    stocks, counts at its mark in the account value, and adds its delta exposure as an SPY weight."""
    spy = float(pt.data.get_prices(["SPY"])["SPY"].iloc[-1])
    put = OptionHolding("SPY", "2027-01-15", round(spy * 0.9), "put", -1, 100, 2.0, -0.2, spy)
    port = Portfolio(positions=[Position("AAPL", 100, 150.0)], cash=5000.0, as_of=dt.date(2026, 5, 1), options=[put])
    monkeypatch.setattr(Portfolio, "from_csv", classmethod(lambda cls, p: port))
    out = _call(pt.build_portfolio_toolbox("ignored.csv", tmp_path), "load_portfolio")
    assert out["options_value"] == pytest.approx(-200.0)
    assert out["options_exposure"] == pytest.approx(20 * spy, abs=0.01)
    assert out["weights"]["SPY"] == pytest.approx(20 * spy / out["market_value"], abs=1e-4)
    assert sum(out["weights"].values()) == pytest.approx(1.0, abs=1e-3)
    assert out["missing_prices"] == []
    closes = pt.data.get_prices(["SPY"])["SPY"]
    assert out["day_change"]["SPY"] == pytest.approx(put.value(closes.iloc[-1]) - put.value(closes.iloc[-2]), abs=0.01)


def _engine_market():
    """Two years of bars for the book's names plus two more, on one market factor."""
    from core.costs import CostModel
    from core.engine import Engine, MarketData

    rng = np.random.default_rng(3)
    n = 420
    dates = pd.bdate_range("2024-12-02", periods=n)
    mkt = rng.normal(0, 0.009, n)
    sectors = {"AAPL": "Mega-cap Tech", "MSFT": "Mega-cap Tech", "GOOG": "Mega-cap Tech",
               "NVDA": "Semiconductors", "AMD": "Semiconductors"}
    frames = []
    for i, sym in enumerate(sectors):
        sd = 0.01 + 0.003 * i
        close = 100 * np.exp(np.cumsum(mkt + rng.normal(0, sd, n)))
        open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.3 * sd, n))
        frames.append(pd.DataFrame({"symbol": sym, "date": dates, "open": open_,
                                    "high": np.maximum(open_, close) * (1 + abs(rng.normal(0, sd / 2, n))),
                                    "low": np.minimum(open_, close) * (1 - abs(rng.normal(0, sd / 2, n))),
                                    "close": close, "volume": 1_000_000}))
    universe = pd.DataFrame({"symbol": list(sectors), "name": list(sectors), "sector": list(sectors.values()),
                             "asset_class": "stock"})
    return Engine(MarketData(pd.concat(frames, ignore_index=True), universe, None, CostModel()))


def test_engine_proposal_is_explained_and_analysis_only(tmp_path: Path, synthetic_market: None) -> None:
    calls = []
    tb = pt.build_portfolio_toolbox("ignored.csv", tmp_path,
                                    engine_factory=lambda: calls.append(1) or _engine_market())
    out = _call(tb, "engine_proposal", {"max_weight": 0.3})
    assert "No order is placed" in out["note"]
    assert out["horizon_sessions"] == 3 and out["expected_return_source"].startswith("implied by the current book")
    assert out["vol_ann_pct"] == pytest.approx(max(out["vol_ann_model_pct"], out["vol_ann_flat_check_pct"]), abs=0.01)
    trades = {t["ticker"]: t for t in out["trades"]}
    assert trades and all(t["reason"] for t in trades.values())
    assert max(abs(t["target_pct"]) for t in trades.values()) <= 30 + 1e-6
    # a view moves the book toward it; mistakes come back as an error, not an exception
    bull = _call(tb, "engine_proposal", {"max_weight": 0.6, "gross": 2.0,
                                         "views": [{"assets": ["NVDA"], "weights": [1], "view_return": 0.03}]})
    nvda = next(t for t in bull["trades"] if t["ticker"] == "NVDA")
    assert nvda["trade_pct"] > 0 and "Black-Litterman" in bull["provenance"]["returns"]
    assert "error" in _call(tb, "engine_proposal", {"long_only": True, "max_weight": 0.1})
    assert len(calls) == 1                                   # market data loaded once
