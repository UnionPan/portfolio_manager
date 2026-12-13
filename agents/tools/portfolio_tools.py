"""The portfolio agent's toolbox: optimize / stress / decompose over your book.

These tools wrap the Phase 2 quant core (`optimizer`, `risk`, `black_litterman`)
and read the real `positions.csv`. They are **analysis only**: the rebalance
tool returns target weights and the implied trade list, never an order. Like the
research tools, each returns a compact dict of citeable numbers, not raw frames.

`build_portfolio_toolbox(positions_path, proposal_dir)` wires these into a
`Toolbox`. The write tool closes over `proposal_dir` so the agent can only write
where the caller allows. `engine_proposal` runs the portfolio engine
(core/engine: forecast vols x shrunk correlations, trading costs, limits) and
explains every trade; it loads market data from BigQuery on first use.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.tools.base import Tool, Toolbox
from core import black_litterman as bl
from core import data, risk
from core.optimizer import Constraints, PortfolioOptimizer
from core.portfolio import Portfolio

_BENCHMARK = "SPY"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _round(x: Any, n: int = 4) -> Any:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, n)


def _round_weights(w: pd.Series, n: int = 4) -> dict[str, float]:
    return {k: _round(v, n) for k, v in w.items()}


UNIVERSE_CSV = Path(__file__).resolve().parents[2] / "pipeline" / "universe.csv"


CLASSES = ("sector", "industry", "theme")


def _classify(tickers: list[str], path: Path = UNIVERSE_CSV) -> tuple[dict[str, str], ...]:
    """Each ticker's FactSet sector and industry and its curated theme (docs/themes.md), from the
    collection universe (pipeline/universe.csv); "Other" for a ticker the universe doesn't have."""
    try:
        catalog = pd.read_csv(path, usecols=["symbol", *CLASSES]).set_index("symbol")
    except (OSError, ValueError):
        catalog = pd.DataFrame(columns=list(CLASSES))

    def column(name: str) -> dict[str, str]:
        known = catalog[name].dropna()
        return {t: str(known[t]) if t in known.index and known[t] else "Other" for t in tickers}

    return tuple(column(c) for c in CLASSES)


def _start_for(lookback_days: int) -> str:
    return (date.today() - timedelta(days=lookback_days)).isoformat()


def _snapshot(positions_path: Path) -> dict[str, Any]:
    """Load the book, mark it to market, and return current weights + value."""
    port = Portfolio.from_csv(positions_path)
    tickers = port.tickers
    px = data.get_prices(tickers, start=_start_for(10)).ffill()
    last = px.iloc[-1]
    prev = px.iloc[-2] if len(px) > 1 else last
    prices = {t: float(last[t]) for t in tickers if t in last.index and pd.notna(last[t])}
    prev_prices = {t: float(prev[t]) for t in prices if pd.notna(prev[t])}
    missing = [t for t in tickers if t not in prices]
    # Positions without a quote can't be valued; weights/MV cover the priced
    # subset and `missing` is surfaced to callers.
    priced = replace(port, positions=[p for p in port.positions if p.ticker in prices]) if missing else port
    weights_all = priced.weights(prices)
    market_value = priced.market_value(prices)
    return {
        "portfolio": port,
        "priced": priced,
        "prices": prices,
        "prev_prices": prev_prices,          # the session before `prices` (for today's move)
        "prices_date": str(px.index[-1].date()) if len(px) else None,
        "weights_all": weights_all,
        "market_value": market_value,
        "missing": missing,
    }


def _equity_weights(weights_all: pd.Series) -> pd.Series:
    """Drop CASH and scale the positions to a fully invested sleeve (gross 100%), the
    frame of the long-only optimizers. Dividing by gross, not net: a long/short book
    with 16% net divided by its net would read 6x levered (and flip sign if net < 0).
    Unchanged for a long-only book."""
    eq = weights_all.drop("CASH", errors="ignore")
    gross = eq.abs().sum()
    return eq / gross if gross > 0 else eq


def _account_weights(weights_all: pd.Series) -> pd.Series:
    """Positions as fractions of the account (cash earns ~0): what the book itself does."""
    return weights_all.drop("CASH", errors="ignore")


# A holding must cover at least this fraction of the lookback window to enter
# return-based analytics; below that (recent IPO, stale listing) it would wipe
# out the whole aligned sample via dropna().
_MIN_OBS_FRACTION = 0.5


def _equity_returns(tickers: list[str], lookback_days: int) -> pd.DataFrame:
    rets = data.get_returns(tickers, start=_start_for(lookback_days))
    rets = rets[[t for t in tickers if t in rets.columns]]
    min_obs = int(len(rets) * _MIN_OBS_FRACTION)
    return rets.loc[:, rets.notna().sum() >= min_obs].dropna()


def _constraints(long_only: bool, max_weight: float | None) -> Constraints:
    bounds = (0.0, max_weight) if max_weight is not None else None
    return Constraints(long_only=long_only, weight_bounds=bounds)


def _optimize_weights(
    opt: PortfolioOptimizer,
    objective: str,
    target: float | None,
    constraints: Constraints,
    rf: float,
) -> pd.Series:
    if objective == "max_sharpe":
        return opt.max_sharpe(rf=rf, constraints=constraints)
    if objective == "min_variance":
        return opt.min_variance(constraints=constraints)
    if objective == "target_vol":
        if target is None:
            raise ValueError("target_vol objective requires `target` (annualized vol)")
        return opt.target_volatility(target, constraints=constraints)
    if objective == "target_return":
        if target is None:
            raise ValueError("target_return objective requires `target` (annualized return)")
        return opt.target_return(target, constraints=constraints)
    raise ValueError(f"unknown objective {objective!r}")


# ---------------------------------------------------------------------- #
# Tool functions (closures bind positions_path)
# ---------------------------------------------------------------------- #


def _bigquery_engine() -> Any:
    from core.engine import Engine

    return Engine.from_bigquery()


LiveQuotes = Callable[[list[str]], dict[str, Any]]   # ticker -> core.broker.LiveQuote


def _live_prices(snap: dict[str, Any], live_quotes: LiveQuotes | None) -> dict[str, Any]:
    """The book priced as the Robinhood app shows it (latest trade, extended and overnight hours included, and
    today's move from Robinhood's previous close), or at the last daily close when there are no
    live quotes. Only for display: the risk tools stay on daily closes."""
    port: Portfolio = snap["portfolio"]
    closes = {"prices": snap["prices"], "prev": snap["prev_prices"], "source": "close", "at": None, "note": None}
    if live_quotes is None:
        return closes
    try:
        quotes = live_quotes(port.tickers)
    except Exception as exc:  # an expired Robinhood login, no network: the close still works
        return {**closes, "note": f"live prices unavailable ({str(exc)[:120]})"}
    if not quotes:
        return closes
    prices = {**snap["prices"], **{t: q.price for t, q in quotes.items()}}
    prev = {**snap["prev_prices"], **{t: q.previous_close for t, q in quotes.items() if q.previous_close}}
    sessions = {q.session for q in quotes.values()}
    source = next((s for s in ("overnight", "extended") if s in sessions), "live")
    stamps = [q.at for q in quotes.values() if q.at]
    return {"prices": prices, "prev": prev, "source": source,
            "at": max(stamps) if stamps else None, "note": None}


def _make_tools(positions_path: Path, proposal_dir: Path,
                engine_factory: Callable[[], Any] = _bigquery_engine,
                live_quotes: LiveQuotes | None = None) -> dict[str, Any]:
    engine_cache: dict[str, Any] = {}

    def load_portfolio() -> dict[str, Any]:
        """Current holdings, weights (incl. CASH), and market value: at the latest trade (after
        hours included) when live quotes are wired in, else at the last daily close."""
        snap = _snapshot(positions_path)
        port: Portfolio = snap["portfolio"]
        live = _live_prices(snap, live_quotes)
        prices, prev = live["prices"], live["prev"]
        priced = replace(port, positions=[p for p in port.positions if p.ticker in prices])
        pnl = priced.unrealized_pnl(prices) if prices else pd.Series(dtype=float)
        day = {p.ticker: p.shares * (prices[p.ticker] - prev[p.ticker])
               for p in priced.positions if p.ticker in prev}
        for o in priced.options:                     # an option's move joins its underlying's, as in the weights
            if o.underlying in prices and o.underlying in prev:
                day[o.underlying] = day.get(o.underlying, 0.0) + o.value(prices[o.underlying]) - o.value(prev[o.underlying])
        return {
            "as_of": str(port.as_of),
            "prices_date": snap["prices_date"],
            "price_source": live["source"],      # live, extended (pre/after hours), overnight or close
            "priced_at": live["at"],             # the newest live quote's time (UTC); None at the close
            "price_note": live["note"],
            "day_change": {k: _round(v, 2) for k, v in day.items()},   # $ per position since the prior close
            "day_pnl": _round(sum(day.values()), 2) if day else None,
            "market_value": _round(priced.market_value(prices), 2),
            "cash": _round(port.cash, 2),
            "options_value": _round(priced.options_value(prices), 2),        # the sync's marks moved by the deltas
            "options_exposure": _round(priced.options_exposure(prices), 2),  # the stock the options move like
            "n_positions": len(port.positions),
            "weights": _round_weights(priced.weights(prices)),
            "unrealized_pnl": {k: _round(v, 2) for k, v in pnl.items()},
            **dict(zip(("sectors", "industries", "themes"), _classify(port.tickers), strict=True)),
            "missing_prices": [t for t in port.tickers if t not in prices],
        }

    def risk_summary(lookback_days: int = 365) -> dict[str, Any]:
        """Annualized return / vol / Sharpe / drawdown / VaR of the book."""
        snap = _snapshot(positions_path)
        eq_w = _account_weights(snap["weights_all"])
        rets = _equity_returns(list(eq_w.index), lookback_days)
        if rets.empty:
            return {"error": "no return data for current holdings"}
        w = eq_w.reindex(rets.columns).fillna(0.0)
        port_ret = rets @ w
        bench = data.get_returns(_BENCHMARK, start=_start_for(lookback_days))[_BENCHMARK]
        return {
            "lookback_days": lookback_days,
            "n_obs": len(port_ret),
            "annualized_return_pct": _round(risk.annualized_return(port_ret) * 100, 2),
            "annualized_vol_pct": _round(risk.annualized_volatility(port_ret) * 100, 2),
            "sharpe": _round(risk.sharpe_ratio(port_ret)),
            "sortino": _round(risk.sortino_ratio(port_ret)),
            "max_drawdown_pct": _round(risk.max_drawdown(port_ret) * 100, 2),
            "var_95_pct": _round(risk.value_at_risk(port_ret, 0.05) * 100, 2),
            "cvar_95_pct": _round(risk.conditional_value_at_risk(port_ret, 0.05) * 100, 2),
            "beta_to_spy": _round(risk.beta(port_ret, bench)),
        }

    def compute_efficient_frontier(
        lookback_days: int = 365, n_points: int = 5, long_only: bool = True,
        max_weight: float | None = None,
    ) -> dict[str, Any]:
        """Representative efficient-frontier points over current holdings."""
        snap = _snapshot(positions_path)
        eq_w = _equity_weights(snap["weights_all"])
        rets = _equity_returns(list(eq_w.index), lookback_days)
        excluded = sorted(set(snap["missing"]) | (set(eq_w.index) - set(rets.columns)))
        if rets.empty or rets.shape[1] < 2:
            return {"error": "need >=2 holdings with usable return history to build a frontier",
                    "excluded_tickers": excluded}
        opt = PortfolioOptimizer(rets, cov_estimator="ledoit_wolf")
        fr = opt.efficient_frontier(n_points=n_points, constraints=_constraints(long_only, max_weight))
        points = [
            {
                "achieved_return_pct": _round(row["achieved_return"] * 100, 2),
                "achieved_vol_pct": _round(row["achieved_vol"] * 100, 2),
                "sharpe": _round(row["sharpe"]),
                "weights": {t: _round(row[t]) for t in rets.columns},
            }
            for _, row in fr.iterrows()
        ]
        return {"lookback_days": lookback_days, "n_points": len(points),
                "frontier": points, "excluded_tickers": excluded}

    def optimize_portfolio(
        objective: str = "max_sharpe", target: float | None = None,
        lookback_days: int = 365, long_only: bool = True,
        max_weight: float | None = None, rf: float = 0.0,
    ) -> dict[str, Any]:
        """Optimal weights for an objective (max_sharpe / min_variance /
        target_vol / target_return) over current holdings."""
        snap = _snapshot(positions_path)
        eq_w = _equity_weights(snap["weights_all"])
        rets = _equity_returns(list(eq_w.index), lookback_days)
        if rets.empty or rets.shape[1] < 2:
            return {"error": "need >=2 holdings with usable return history to optimize"}
        opt = PortfolioOptimizer(rets, cov_estimator="ledoit_wolf")
        w = _optimize_weights(opt, objective, target, _constraints(long_only, max_weight), rf)
        ann_ret = float(opt.mu @ w)
        ann_vol = float(np.sqrt(w.values @ opt.cov.values @ w.values))
        return {
            "objective": objective,
            "weights": _round_weights(w),
            "expected_return_pct": _round(ann_ret * 100, 2),
            "expected_vol_pct": _round(ann_vol * 100, 2),
            "sharpe": _round((ann_ret - rf) / ann_vol if ann_vol > 0 else float("nan")),
        }

    def propose_rebalance(
        objective: str = "max_sharpe", target: float | None = None,
        lookback_days: int = 365, long_only: bool = True,
        max_weight: float | None = None, rf: float = 0.0,
    ) -> dict[str, Any]:
        """Trade list to move from current weights to the optimal target.

        ANALYSIS ONLY — returns per-ticker weight deltas and dollar amounts for
        you to execute manually. Never places an order.
        """
        snap = _snapshot(positions_path)
        eq_w = _equity_weights(snap["weights_all"])
        rets = _equity_returns(list(eq_w.index), lookback_days)
        if rets.empty or rets.shape[1] < 2:
            return {"error": "need >=2 holdings with usable return history to rebalance"}
        opt = PortfolioOptimizer(rets, cov_estimator="ledoit_wolf")
        target_w = _optimize_weights(opt, objective, target, _constraints(long_only, max_weight), rf)

        mv = snap["market_value"]
        # Equity sleeve value (exclude cash) is what we're reallocating.
        equity_value = mv * float(eq_w.reindex(rets.columns).fillna(0.0).sum()) \
            if "CASH" in snap["weights_all"].index else mv
        cur = eq_w.reindex(rets.columns).fillna(0.0)
        trades = []
        for t in rets.columns:
            delta_w = float(target_w[t] - cur[t])
            trades.append({
                "ticker": t,
                "current_weight": _round(cur[t]),
                "target_weight": _round(float(target_w[t])),
                "delta_weight": _round(delta_w),
                "action": "BUY" if delta_w > 1e-4 else "SELL" if delta_w < -1e-4 else "HOLD",
                "approx_dollar_delta": _round(delta_w * equity_value, 2),
            })
        trades.sort(key=lambda r: abs(r["delta_weight"] or 0), reverse=True)
        return {
            "objective": objective,
            "turnover_pct": _round(float(np.abs(target_w.reindex(cur.index).fillna(0) - cur).sum()) * 100, 2),
            "trades": trades,
            "note": "Analysis only — execute manually in your broker. No order is placed.",
        }

    def stress_test(market_shock_pct: float = -10.0, lookback_days: int = 365) -> dict[str, Any]:
        """Estimate portfolio P&L under a market move, via beta to SPY."""
        snap = _snapshot(positions_path)
        eq_w = _account_weights(snap["weights_all"])
        rets = _equity_returns(list(eq_w.index), lookback_days)
        if rets.empty:
            return {"error": "no return data for current holdings"}
        w = eq_w.reindex(rets.columns).fillna(0.0)
        port_ret = rets @ w
        bench = data.get_returns(_BENCHMARK, start=_start_for(lookback_days))[_BENCHMARK]
        b = float(risk.beta(port_ret, bench))
        shock = market_shock_pct / 100.0
        est_port_move = b * shock
        return {
            "scenario": f"SPY {market_shock_pct:+.1f}%",
            "portfolio_beta": _round(b),
            "estimated_portfolio_move_pct": _round(est_port_move * 100, 2),
            "estimated_dollar_impact": _round(est_port_move * snap["market_value"], 2),
            "note": "First-order beta estimate; ignores idiosyncratic and convexity effects.",
        }

    def factor_decomposition(lookback_days: int = 504, n_factors: int = 3) -> dict[str, Any]:
        """Fama-French factor exposures (betas), alpha, and R² of the book."""
        snap = _snapshot(positions_path)
        eq_w = _account_weights(snap["weights_all"])
        rets = _equity_returns(list(eq_w.index), lookback_days)
        if rets.empty:
            return {"error": "no return data for current holdings"}
        w = eq_w.reindex(rets.columns).fillna(0.0)
        port_ret = rets @ w
        try:
            res = risk.fama_french_regression(port_ret, n_factors=n_factors)
        except Exception as exc:  # FF data fetch can fail offline
            return {"error": f"factor regression unavailable: {exc}"}
        return {
            "n_factors": n_factors,
            "lookback_days": lookback_days,
            "exposures": {k: _round(v) for k, v in res.dropna().to_dict().items()},
        }

    def apply_views(
        views: list[dict[str, Any]], lookback_days: int = 365,
        risk_aversion: float = 2.5, tau: float = 0.05, rf: float = 0.0,
        long_only: bool = True, max_weight: float | None = None,
    ) -> dict[str, Any]:
        """Black-Litterman: blend your views with the equilibrium prior, then
        optimize. `views` is a list of {assets, weights, view_return,
        confidence?} dicts (absolute or relative)."""
        snap = _snapshot(positions_path)
        eq_w = _equity_weights(snap["weights_all"])
        rets = _equity_returns(list(eq_w.index), lookback_days)
        if rets.shape[1] < 2:
            return {"error": "need >=2 priced holdings for Black-Litterman"}
        opt0 = PortfolioOptimizer(rets, cov_estimator="ledoit_wolf")
        cov = opt0.cov
        w_mkt = eq_w.reindex(cov.index).fillna(0.0)

        view_objs = []
        for v in views:
            view_objs.append(bl.View(
                assets=tuple(v["assets"]),
                weights=tuple(float(x) for x in v["weights"]),
                view_return=float(v["view_return"]),
                confidence=v.get("confidence"),
            ))
        res = bl.black_litterman(cov, w_mkt, view_objs, risk_aversion=risk_aversion, tau=tau, rf=rf)
        opt = PortfolioOptimizer.from_moments(res.posterior_mean, res.posterior_cov)
        w_bl = opt.max_sharpe(rf=rf, constraints=_constraints(long_only, max_weight))
        tilt = (w_bl - w_mkt.reindex(w_bl.index).fillna(0.0))
        return {
            "posterior_expected_return_pct": {k: _round(v * 100, 2) for k, v in res.posterior_mean.items()},
            "optimal_weights": _round_weights(w_bl),
            "tilt_vs_current": _round_weights(tilt),
        }

    def engine_proposal(
        horizon: int = 3, universe: str = "held", sectors: list[str] | None = None,
        top_n: int | None = None, vol_model: str = "har_shrunk", corr_model: str = "qis",
        return_model: str = "implied_book", views: list[dict[str, Any]] | None = None,
        gamma: float = 5.0, long_only: bool = False, gross: float = 1.5, net_min: float = 0.0,
        net_max: float = 1.0, max_weight: float = 0.15,
    ) -> dict[str, Any]:
        """Explained proposal from the portfolio engine. Analysis only: never an order."""
        from core.engine import LongOnly, LongShort, PortfolioSpec, Universe
        from core.engine.optimize import InfeasibleSpecError

        if "engine" not in engine_cache:
            engine_cache["engine"] = engine_factory()
        eng = engine_cache["engine"]
        params: dict[str, Any] = {}
        if views:
            return_model = "black_litterman"
            params = {"prior": "book", "views": [bl.View(
                assets=tuple(v["assets"]), weights=tuple(float(x) for x in v["weights"]),
                view_return=float(v["view_return"]), confidence=v.get("confidence")) for v in views]}
        try:
            spec = PortfolioSpec(
                universe=Universe(sectors=tuple(sectors or ()) if universe == "sectors" else (),
                                  held_only=universe == "held", top_n=top_n if universe != "held" else None),
                horizon=horizon, vol_model=vol_model, corr_model=corr_model, return_model=return_model,
                return_params=params, gamma=gamma,
                constraints=(LongOnly(max_weight=max_weight) if long_only else
                             LongShort(gross=gross, net=(net_min, net_max), max_weight=max_weight)))
            snap = _snapshot(positions_path)
            d = eng.decide(spec, w_prev=snap["weights_all"])
        except (InfeasibleSpecError, ValueError) as exc:
            return {"error": str(exc)}
        s = d.summary()
        t = d.table()
        moves = t[(t["trade"].abs() >= 5e-4) | t["frozen"] | t["reason"].str.startswith("held at")]
        held = snap["weights_all"].drop("CASH", errors="ignore")
        return {
            "as_of": s["as_of"], "horizon_sessions": s["horizon"],
            "expected_return_ann_pct": _round(s["expected_return_ann"] * 100, 2),
            "expected_return_source": {"implied_book": "implied by the current book, not a forecast",
                                       "zero": "cash rate only"}.get(spec.return_model, s["provenance"]["returns"]),
            "vol_ann_pct": _round(s["vol_ann"] * 100, 2),
            "vol_ann_model_pct": _round(s["vol_ann_model"] * 100, 2),
            "vol_ann_flat_check_pct": _round(s["vol_ann_flat"] * 100, 2),
            "gross_pct": {"now": _round(held.abs().sum() * 100, 1), "proposed": _round(s["gross"] * 100, 1)},
            "net_pct": {"now": _round(held.sum() * 100, 1), "proposed": _round(s["net"] * 100, 1)},
            "turnover_pct": _round(s["turnover"] * 100, 2), "cost_bp": _round(s["cost"] * 1e4, 2),
            "binding_limits": s["binding"],
            "trades": [{"ticker": sym, "now_pct": _round(r["prev"] * 100, 2), "target_pct": _round(r["target"] * 100, 2),
                        "trade_pct": _round(r["trade"] * 100, 2), "reason": r["reason"]}
                       for sym, r in moves.iterrows()],
            "risk_by_sector_pct": {k: _round(v * 100, 1) for k, v in d.risk_by_sector.sort_values(ascending=False).items()},
            "provenance": s["provenance"], "left_out": s["dropped"],
            "note": "Analysis only: a proposal for you to review and trade yourself. No order is placed.",
        }

    def write_proposal_to_file(filename: str, content: str) -> dict[str, Any]:
        """Write the finished rebalance proposal (markdown) to the proposals folder."""
        proposal_dir.mkdir(parents=True, exist_ok=True)
        stem = _SAFE_NAME.sub("-", Path(filename).stem).strip("-") or "proposal"
        path = proposal_dir / f"{stem}.md"
        path.write_text(content, encoding="utf-8")
        return {"status": "written", "path": str(path), "chars": len(content)}

    return {
        "load_portfolio": load_portfolio,
        "risk_summary": risk_summary,
        "compute_efficient_frontier": compute_efficient_frontier,
        "optimize_portfolio": optimize_portfolio,
        "propose_rebalance": propose_rebalance,
        "stress_test": stress_test,
        "factor_decomposition": factor_decomposition,
        "apply_views": apply_views,
        "engine_proposal": engine_proposal,
        "write_proposal_to_file": write_proposal_to_file,
    }


# ---------------------------------------------------------------------- #
# Schemas
# ---------------------------------------------------------------------- #

_LOOKBACK = {"type": "integer", "description": "Calendar days of history to use (default 365)."}
_OBJECTIVE = {
    "type": "string",
    "enum": ["max_sharpe", "min_variance", "target_vol", "target_return"],
    "description": "Optimization objective.",
}
_OPT_PROPS = {
    "objective": _OBJECTIVE,
    "target": {"type": "number", "description": "Annualized target for target_vol/target_return (decimal)."},
    "lookback_days": _LOOKBACK,
    "long_only": {"type": "boolean", "description": "Disallow shorts (default true)."},
    "max_weight": {"type": "number", "description": "Per-name cap, e.g. 0.25 (optional)."},
    "rf": {"type": "number", "description": "Risk-free rate, annualized decimal (default 0)."},
}

_SCHEMAS: dict[str, dict[str, Any]] = {
    "load_portfolio": {"type": "object", "properties": {}},
    "risk_summary": {"type": "object", "properties": {"lookback_days": _LOOKBACK}},
    "compute_efficient_frontier": {
        "type": "object",
        "properties": {
            "lookback_days": _LOOKBACK,
            "n_points": {"type": "integer", "description": "Frontier points (default 5)."},
            "long_only": {"type": "boolean"},
            "max_weight": {"type": "number"},
        },
    },
    "optimize_portfolio": {"type": "object", "properties": _OPT_PROPS},
    "propose_rebalance": {"type": "object", "properties": _OPT_PROPS},
    "stress_test": {
        "type": "object",
        "properties": {
            "market_shock_pct": {"type": "number", "description": "SPY move in %, e.g. -10."},
            "lookback_days": _LOOKBACK,
        },
    },
    "factor_decomposition": {
        "type": "object",
        "properties": {
            "lookback_days": _LOOKBACK,
            "n_factors": {"type": "integer", "enum": [3, 5], "description": "FF-3 or FF-5."},
        },
    },
    "apply_views": {
        "type": "object",
        "properties": {
            "views": {
                "type": "array",
                "description": "Black-Litterman views.",
                "items": {
                    "type": "object",
                    "properties": {
                        "assets": {"type": "array", "items": {"type": "string"}},
                        "weights": {"type": "array", "items": {"type": "number"},
                                    "description": "Pick coefficients, e.g. [1] absolute or [1,-1] relative."},
                        "view_return": {"type": "number", "description": "Annualized expected return (decimal)."},
                        "confidence": {"type": "number", "description": "Optional, in (0,1]."},
                    },
                    "required": ["assets", "weights", "view_return"],
                },
            },
            "lookback_days": _LOOKBACK,
            "risk_aversion": {"type": "number"},
            "tau": {"type": "number"},
            "rf": {"type": "number"},
            "long_only": {"type": "boolean"},
            "max_weight": {"type": "number"},
        },
        "required": ["views"],
    },
    "engine_proposal": {
        "type": "object",
        "properties": {
            "horizon": {"type": "integer", "enum": [1, 3, 5, 10, 21],
                        "description": "Holding period in sessions after trading at the next close (default 3)."},
            "universe": {"type": "string", "enum": ["held", "sectors", "all"],
                         "description": "Names the optimizer may trade: held names (default), whole sectors, or the whole trading universe. Held names outside it are left as they are."},
            "sectors": {"type": "array", "items": {"type": "string"}, "description": "For universe=sectors."},
            "top_n": {"type": "integer", "description": "Keep the N most liquid names (sectors/all)."},
            "vol_model": {"type": "string", "enum": ["har_shrunk", "har_sector", "har_stock", "ewma", "trailing"]},
            "corr_model": {"type": "string", "enum": ["qis", "ledoit_wolf", "sector_factor", "sample"]},
            "return_model": {"type": "string", "enum": ["implied_book", "zero", "shrunk_hist", "momentum", "reversal"],
                             "description": "implied_book (default) keeps the book's own bets; zero is pure risk reduction."},
            "views": {
                "type": "array",
                "description": "Black-Litterman views on top of the current book (overrides return_model).",
                "items": {
                    "type": "object",
                    "properties": {
                        "assets": {"type": "array", "items": {"type": "string"}},
                        "weights": {"type": "array", "items": {"type": "number"},
                                    "description": "[1] absolute or [1,-1] relative."},
                        "view_return": {"type": "number",
                                        "description": "Expected return over the holding period (decimal, not annualized)."},
                        "confidence": {"type": "number", "description": "Optional, in (0,1]."},
                    },
                    "required": ["assets", "weights", "view_return"],
                },
            },
            "gamma": {"type": "number", "description": "Risk aversion (default 5; the book is optimal at 5 under implied_book)."},
            "long_only": {"type": "boolean", "description": "Fully invested, no shorts (default false: long/short)."},
            "gross": {"type": "number", "description": "Long/short: max gross exposure, e.g. 1.5."},
            "net_min": {"type": "number"},
            "net_max": {"type": "number"},
            "max_weight": {"type": "number", "description": "Per-name cap, e.g. 0.15."},
        },
    },
    "write_proposal_to_file": {
        "type": "object",
        "properties": {
            "filename": {"type": "string", "description": "Proposal file name (slugified; .md added)."},
            "content": {"type": "string", "description": "Full markdown proposal."},
        },
        "required": ["filename", "content"],
    },
}

_DESCRIPTIONS = {
    "load_portfolio": "Current holdings, weights (incl. CASH), market value, and unrealized P&L.",
    "risk_summary": "Annualized return, vol, Sharpe, Sortino, drawdown, VaR/CVaR, and beta of the book.",
    "compute_efficient_frontier": "Representative efficient-frontier points over current holdings.",
    "optimize_portfolio": "Optimal weights for an objective (max_sharpe / min_variance / target_vol / target_return).",
    "propose_rebalance": "Trade list (weight + dollar deltas) from current to optimal weights. Analysis only — never an order.",
    "stress_test": "Estimate portfolio P&L under a market shock via beta to SPY.",
    "factor_decomposition": "Fama-French factor exposures, alpha, and R² of the portfolio.",
    "apply_views": "Black-Litterman: blend your views with the equilibrium prior and re-optimize.",
    "engine_proposal": ("Preferred for rebalance proposals: the portfolio engine on the real long/short book "
                        "(forecast vols x shrunk correlations, spreads and borrow, gross/net/per-name limits, "
                        "any holding horizon). Returns target weights with a plain reason for every trade, "
                        "the risk number with its flat-correlation check, and where every input came from. "
                        "Analysis only, never an order."),
    "write_proposal_to_file": "Save the finished rebalance proposal as markdown. Call LAST, once.",
}


def build_portfolio_toolbox(
    positions_path: str | Path,
    proposal_dir: str | Path,
    engine_factory: Callable[[], Any] = _bigquery_engine,
) -> Toolbox:
    """Assemble the portfolio toolbox bound to a positions file + output dir."""
    fns = _make_tools(Path(positions_path), Path(proposal_dir), engine_factory)
    tools = [
        Tool(name=name, description=_DESCRIPTIONS[name], parameters=_SCHEMAS[name], fn=fn)
        for name, fn in fns.items()
    ]
    return Toolbox(tools)
