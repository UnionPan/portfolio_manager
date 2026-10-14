"""Tests for core.engine: total returns, point-in-time views, models, the decision problem."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import black_litterman as bl
from core.costs import CostModel
from core.engine import Engine, LongOnly, LongShort, MarketData, PortfolioSpec, Universe, options
from core.engine.market import total_returns
from core.engine.optimize import solve

SECTORS = {"A1": "Semis", "A2": "Semis", "A3": "Semis", "B1": "Software", "B2": "Software", "B3": "Software"}


def _bars(n: int = 420, seed: int = 0, new: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    mkt = rng.normal(0, 0.009, n)
    semis = rng.normal(0, 0.007, n)
    frames = []
    for i, (sym, sec) in enumerate(SECTORS.items()):
        sd = 0.01 + 0.004 * i
        r = mkt + (semis if sec == "Semis" else 0) + rng.normal(0, sd, n) + 0.0004 * (i - 2)
        close = 50 * np.exp(np.cumsum(r))
        open_ = np.r_[50.0, close[:-1]] * np.exp(rng.normal(0, 0.3 * sd, n))
        frames.append(pd.DataFrame({"symbol": sym, "date": dates, "open": open_,
                                    "high": np.maximum(open_, close) * (1 + abs(rng.normal(0, sd / 2, n))),
                                    "low": np.minimum(open_, close) * (1 - abs(rng.normal(0, sd / 2, n))),
                                    "close": close, "volume": 1_000_000 * (i + 1)}))
    if new:   # a recent listing with too little history to optimize
        frames.append(pd.DataFrame({"symbol": "NEW", "date": dates[-30:], "open": 20.0, "high": 20.5,
                                    "low": 19.5, "close": 20.0 + np.arange(30) * 0.01, "volume": 500_000}))
    return pd.concat(frames, ignore_index=True)


def _universe() -> pd.DataFrame:
    rows = [{"symbol": s, "name": s, "sector": sec, "asset_class": "stock"} for s, sec in SECTORS.items()]
    rows.append({"symbol": "NEW", "name": "New", "sector": "Software", "asset_class": "stock"})
    return pd.DataFrame(rows)


@pytest.fixture
def market() -> MarketData:
    divs = pd.DataFrame({"symbol": ["B1"], "ex_date": [pd.bdate_range("2023-01-02", periods=420)[300]],
                         "amount": [1.0]})
    return MarketData(_bars(), _universe(), divs, CostModel(pd.Series({s: 2e-4 for s in SECTORS})))


def test_total_returns_add_dividends_and_stop_at_halts() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    bars = pd.DataFrame({"symbol": "X", "date": dates, "close": [100, 101, 99, 99, 100, 102.0],
                         "volume": [1, 1, 1, 0, 1, 1]})
    bars = bars.drop(index=4).assign(date=lambda d: d["date"].where(d.index != 5, pd.Timestamp("2024-01-22")))
    divs = pd.DataFrame({"symbol": ["X"], "ex_date": [dates[2]], "amount": [2.0]})
    r = total_returns(bars, divs)["X"]
    assert r.loc[dates[1]] == pytest.approx(0.01)
    assert r.loc[dates[2]] == pytest.approx((99 + 2) / 101 - 1)      # the dividend is part of the return
    assert np.isnan(r.loc[pd.Timestamp("2024-01-22")])               # after a 2-week break: unknown


def test_views_are_point_in_time(market: MarketData) -> None:
    t = market.sessions[350]
    v = market.view(t)
    assert v.total_returns.index.max() == t and v.variance["date"].max() == t
    assert "NEW" not in v.eligible(63) and "A1" in v.eligible(63)


def test_a_decision_never_depends_on_later_data(market: MarketData) -> None:
    t = market.sessions[380]
    spec = PortfolioSpec(horizon=3, constraints=LongOnly(max_weight=0.6), return_model="momentum")
    a = Engine(market).decide(spec, as_of=t)
    later = market.bars.copy()
    future = later["date"] > t
    rng = np.random.default_rng(9)
    for col in ("open", "high", "low", "close"):
        later.loc[future, col] = later.loc[future, col] * np.exp(rng.normal(0, 0.2, future.sum()))
    scrambled = MarketData(later, market.universe, market.dividends, market.costs)
    b = Engine(scrambled).decide(spec, as_of=t)
    pd.testing.assert_series_equal(a.weights.sort_index(), b.weights.sort_index(), atol=1e-8)
    assert a.inputs.provenance == b.inputs.provenance


def test_long_short_matches_the_closed_form_when_nothing_binds() -> None:
    rng = np.random.default_rng(1)
    names = list("abcd")
    x = rng.normal(size=(4, 4))
    cov = pd.DataFrame(x @ x.T * 1e-4 + np.eye(4) * 1e-4, index=names, columns=names)
    mu = pd.Series([0.004, -0.002, 0.001, 0.003], index=names)
    sol = solve(mu, cov, pd.Series(dtype=float), gamma=4.0,
                constraints=LongShort(gross=100, net=(-100, 100), max_weight=100),
                spreads=np.zeros(4), borrow=np.zeros(4), horizon=3)
    expected = np.linalg.solve(cov.to_numpy(), mu.to_numpy()) / 4.0
    assert np.allclose(sol.weights.to_numpy(), expected, atol=1e-5) and sol.binding == []


def test_long_only_constraints_and_costs(market: MarketData) -> None:
    eng = Engine(market)
    spec = PortfolioSpec(constraints=LongOnly(max_weight=0.3), return_model="zero")
    d = eng.decide(spec)
    w = d.weights
    assert w.min() >= -1e-9 and w.max() <= 0.3 + 1e-6 and w.sum() == pytest.approx(1.0, abs=1e-6)
    assert d.risk_by_name.sum() == pytest.approx(1.0) and "fully invested" in d.binding
    # minimum variance (mu = 0): no worse than equal weights
    ew = pd.Series(1 / len(d.inputs.symbols), index=d.inputs.symbols)
    assert d.variance <= ew @ d.inputs.cov @ ew + 1e-12
    # expensive trading: the proposal barely moves from the current book
    pricey = Engine(market, CostModel(pd.Series({s: 0.05 for s in SECTORS})))
    stay = pricey.decide(spec, w_prev=ew)
    assert stay.trades.abs().sum() < d.weights.sub(ew, fill_value=0).abs().sum()
    assert stay.trades.abs().sum() < 0.05


def test_frozen_names_and_universe_resolution(market: MarketData) -> None:
    eng = Engine(market)
    prev = pd.Series({"A1": 0.4, "NEW": 0.1, "CASH": 0.5})
    from core.engine.optimize import InfeasibleSpecError

    with pytest.raises(InfeasibleSpecError, match="needs more than 3 tickers x max weight 20%"):
        eng.decide(PortfolioSpec(universe=Universe(sectors=("Semis",)),
                                 constraints=LongShort(gross=1.0, net=(0.9, 1.0))), w_prev=prev)
    spec = PortfolioSpec(universe=Universe(sectors=("Semis",)),
                         constraints=LongShort(gross=1.0, net=(0.9, 1.0), max_weight=0.5))
    d = eng.decide(spec, w_prev=prev)
    assert set(d.inputs.symbols) == {"A1", "A2", "A3"}           # Semis; NEW is held but too new
    assert d.frozen.to_dict() == {"NEW": 0.1} and d.weights["NEW"] == 0.1
    assert d.weights.abs().sum() <= 1.0 + 1e-6 and 0.9 - 1e-6 <= d.weights.sum() <= 1.0 + 1e-6
    assert any("sessions of data" in reason for reason in d.inputs.dropped)
    top = eng.inputs(PortfolioSpec(universe=Universe(top_n=2)), held={"A1"})
    assert "A1" in top.symbols and len(top.symbols) == 3          # top 2 by dollar volume, plus the held name
    s = d.summary()
    assert s["frozen"] == ["NEW"] and s["horizon"] == 3 and "vol" in s["provenance"]
    assert set(d.table().columns) >= {"prev", "target", "trade", "risk_share", "mu", "risk", "spread"}


def test_models_and_views(market: MarketData) -> None:
    eng = Engine(market)
    opts = options()
    assert {"har_shrunk", "ewma", "champion"} <= set(opts["vol"]) and "qis" in opts["corr"]
    with pytest.raises(ValueError, match="unknown vol model"):
        eng.decide(PortfolioSpec(vol_model="nope"))
    with pytest.raises(ValueError, match="horizon"):
        PortfolioSpec(horizon=7)
    # a positive view on B3 raises its weight
    base = PortfolioSpec(constraints=LongShort(gross=2.0, net=(0.0, 1.0), max_weight=0.6), return_model="zero")
    view = PortfolioSpec(constraints=base.constraints, return_model="black_litterman",
                         return_params={"views": [bl.View(("B3",), (1.0,), 0.03, confidence=0.8)], "prior": "zero"})
    assert eng.decide(view).weights["B3"] > eng.decide(base).weights["B3"] + 0.05
    # with the book as the prior and nothing binding, the proposal is the book itself
    book = pd.Series({"A1": 0.3, "B2": 0.2, "B3": 0.1})
    keep = eng.decide(PortfolioSpec(constraints=LongShort(gross=2.0, net=(0.0, 1.0), max_weight=0.6)),
                      w_prev=book)
    assert np.allclose(keep.weights.reindex(book.index), book, atol=1e-4)
    assert keep.trades.abs().sum() < 1e-3
    # ...and a book that breaks a limit is moved to the closest risk-efficient book within it
    big = pd.Series({"A1": 0.5, "B2": 0.2})
    capped = eng.decide(PortfolioSpec(constraints=LongShort(gross=2.0, net=(0.0, 1.0), max_weight=0.3)),
                        w_prev=big)
    assert capped.weights["A1"] == pytest.approx(0.3, abs=1e-4) and "|weight| <= 30%" in capped.binding
    # every horizon and correlation model produces a valid covariance
    for h in (1, 21):
        for corr in ("qis", "ledoit_wolf", "sector_factor"):
            inp = eng.inputs(PortfolioSpec(horizon=h, corr_model=corr))
            assert np.linalg.eigvalsh(inp.cov.to_numpy()).min() > 0
    # longer horizons carry more variance
    v1 = eng.inputs(PortfolioSpec(horizon=1)).vol
    v21 = eng.inputs(PortfolioSpec(horizon=21)).vol
    assert (v21 > v1).all()


def test_every_trade_has_a_reason(market: MarketData) -> None:
    eng = Engine(market)
    book = pd.Series({"A1": 0.45, "B2": 0.2, "B3": 0.1, "A3": -0.1, "NEW": 0.05})
    loose = LongShort(gross=2.0, net=(0.0, 1.0), max_weight=0.3)
    # the book is optimal under its own implied returns: only the cap moves it
    d = eng.decide(PortfolioSpec(constraints=loose), w_prev=book)
    why = d.table()["reason"]
    assert why["A1"] == "trim to the 30% limit"
    assert why["NEW"].startswith("kept as is: under 63 sessions of data")
    assert why["B2"] == "hold: already where the model wants it"
    # more risk appetite than the book's: adds explained by expected return against risk
    d = eng.decide(PortfolioSpec(constraints=loose, gamma=2.0), w_prev=book)
    why = d.table()["reason"]
    assert why["B3"].startswith("add: expected return (+") and "outweighs the risk it adds" in why["B3"]
    # pure risk management, fully invested: risk cuts and the budget explain everything
    d = eng.decide(PortfolioSpec(return_model="zero", constraints=LongOnly(max_weight=0.4)), w_prev=book)
    t = d.table()
    assert t.loc["A1", "reason"] == "trim to the 40% limit"
    assert (t.loc[t["trade"] < -5e-4, "reason"].str.contains("limit|lowers portfolio risk")).all()
    assert all(r for r in t["reason"])
    # the reason is consistent with the marginal numbers it quotes
    np.testing.assert_allclose(t["gain"].dropna(), (t["mu"] - t["risk_prev"]).dropna())


def test_champion_vol_uses_the_served_forecasts_else_fits_its_pooling(market: MarketData) -> None:
    eng = Engine(market)
    spec = PortfolioSpec(vol_model="champion", universe=Universe(symbols=tuple(SECTORS)))
    fallback = eng.inputs(spec)                                   # nothing served: HAR fit here
    assert fallback.provenance["vol"].startswith("har_shrunk fit here (no served champion")

    t = market.session()
    served = pd.DataFrame({"symbol": list(SECTORS), "as_of": t, "horizon": 3, "variant": "har_sector",
                           "model_name": "vol-har-h3", "model_version": "7", "forecast_var": 0.004})
    market.forecasts = pd.concat([served, served.assign(variant="ewma", forecast_var=0.009)])
    eng = Engine(market)
    inp = eng.inputs(spec)
    assert inp.provenance["vol"] == "champion vol-har-h3 v7 (har_sector), served"
    assert np.allclose(inp.vol ** 2, 0.004)                       # the champion's, not EWMA's
    past = eng.inputs(spec, as_of=market.sessions[-30])            # another date: its pooling, fit here
    assert past.provenance["vol"].startswith("har_sector fit here")
