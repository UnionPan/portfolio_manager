"""Paper-trading engine — a virtual book the portfolio agent can "execute" into.

The real broker is read-only and the agent never places orders; this is the
*safe sandbox* where a rebalance proposal can be applied to a simulated account
so you can track how the proposals would have done, without touching real money.

Design: a `PaperLedger` is just a persisted sequence of dated **target-weight
rebalances** (plus the starting capital and the cost model). Performance is not
stored — it's *computed* by replaying the ledger through the project's single
accounting core, `core.backtest.evaluate_weight_schedule`:

    targets (sparse, per rebalance)  ──forward-fill──▶  daily weight schedule
                                                              │
                                          evaluate_weight_schedule(+ costs, drift)
                                                              ▼
                                              net wealth → dollar equity curve

Reusing that core means paper P&L is consistent *by construction* with the
walk-forward backtests (same drift handling, same `TransactionCostModel`). The
one inherited convention to be aware of: like the backtester, this holds each
target as a maintained weight between rebalances (continuous rebalancing to the
target), not strict buy-and-hold share counts — fine for the low-to-mid
frequency this project targets, and identical to how the backtests are scored.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from core.backtest import BacktestResult, TransactionCostModel, evaluate_weight_schedule


@dataclass(frozen=True)
class PaperTrade:
    """One dated rebalance to a target weight vector (weights by ticker)."""

    date: str  # ISO YYYY-MM-DD, the date the target takes effect
    weights: dict[str, float]
    note: str = ""

    def __post_init__(self) -> None:
        # Validate the date parses; normalize is left to the ledger.
        pd.Timestamp(self.date)
        if not self.weights:
            raise ValueError("PaperTrade.weights must be non-empty")


@dataclass
class PaperLedger:
    """A persisted virtual account: starting capital, cost model, and the
    chronological list of target-weight rebalances applied to it."""

    initial_capital: float = 100_000.0
    commission_bps: float = 0.0
    slippage_bps: float = 5.0
    borrow_rate_annual: float = 0.0
    trades: list[PaperTrade] = field(default_factory=list)

    # ---- mutation -------------------------------------------------- #

    def record(self, date: str, weights: dict[str, float], note: str = "") -> PaperTrade:
        """Append a rebalance. Date must be >= the last recorded rebalance."""
        trade = PaperTrade(date=pd.Timestamp(date).strftime("%Y-%m-%d"),
                           weights={k.upper(): float(v) for k, v in weights.items()},
                           note=note)
        if self.trades and pd.Timestamp(trade.date) < pd.Timestamp(self.trades[-1].date):
            raise ValueError(
                f"rebalance date {trade.date} is before the last recorded "
                f"{self.trades[-1].date}; the ledger is append-only in time"
            )
        self.trades.append(trade)
        return trade

    # ---- views ----------------------------------------------------- #

    @property
    def tickers(self) -> list[str]:
        """Sorted union of every ticker the ledger has ever targeted."""
        seen: set[str] = set()
        for t in self.trades:
            seen.update(t.weights)
        return sorted(seen)

    def cost_model(self) -> TransactionCostModel:
        return TransactionCostModel(
            commission_bps=self.commission_bps,
            slippage_bps=self.slippage_bps,
            borrow_rate_annual=self.borrow_rate_annual,
        )

    # ---- persistence ----------------------------------------------- #

    def to_dict(self) -> dict:
        return {
            "initial_capital": self.initial_capital,
            "commission_bps": self.commission_bps,
            "slippage_bps": self.slippage_bps,
            "borrow_rate_annual": self.borrow_rate_annual,
            "trades": [{"date": t.date, "weights": t.weights, "note": t.note} for t in self.trades],
        }

    @classmethod
    def from_dict(cls, d: dict) -> PaperLedger:
        return cls(
            initial_capital=float(d.get("initial_capital", 100_000.0)),
            commission_bps=float(d.get("commission_bps", 0.0)),
            slippage_bps=float(d.get("slippage_bps", 5.0)),
            borrow_rate_annual=float(d.get("borrow_rate_annual", 0.0)),
            trades=[PaperTrade(date=t["date"], weights=dict(t["weights"]), note=t.get("note", ""))
                    for t in d.get("trades", [])],
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PaperLedger:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_schedule(ledger: PaperLedger, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Forward-fill the ledger's sparse targets into a daily weight schedule.

    Each trading day takes the most recent rebalance whose date is <= that day;
    days before the first rebalance are flat (all-zero = uninvested cash).
    Columns are `ledger.tickers`.
    """
    tickers = ledger.tickers
    sched = pd.DataFrame(0.0, index=index, columns=tickers)
    if not ledger.trades:
        return sched

    ordered = sorted(ledger.trades, key=lambda t: pd.Timestamp(t.date))
    trade_ts = [pd.Timestamp(t.date) for t in ordered]
    rows = []
    for day in index:
        k = bisect_right(trade_ts, day) - 1
        if k < 0:
            rows.append([0.0] * len(tickers))
        else:
            w = ordered[k].weights
            rows.append([float(w.get(tk, 0.0)) for tk in tickers])
    return pd.DataFrame(rows, index=index, columns=tickers)


@dataclass
class PaperResult:
    """Outcome of replaying a ledger against realized prices."""

    ledger: PaperLedger
    equity_curve: pd.Series           # dollar equity over time
    backtest: BacktestResult          # the underlying net-of-cost result
    schedule: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    @property
    def current_value(self) -> float:
        return float(self.equity_curve.iloc[-1])

    @property
    def current_weights(self) -> dict[str, float]:
        if self.schedule.empty:
            return {}
        return {k: float(v) for k, v in self.schedule.iloc[-1].items()}

    def summary(self, rf: float = 0.0) -> pd.Series:
        s = self.backtest.summary(rf=rf)
        s["current_value"] = self.current_value
        s["initial_capital"] = self.ledger.initial_capital
        s["total_return_pct"] = (self.current_value / self.ledger.initial_capital - 1.0) * 100
        return s


def evaluate_ledger(ledger: PaperLedger, prices: pd.DataFrame) -> PaperResult:
    """Replay the ledger against realized `prices` to get the equity curve.

    `prices` must contain every ticker the ledger targets (extra columns are
    ignored). The dollar equity curve is `initial_capital * net_wealth`, where
    net wealth comes from `evaluate_weight_schedule` (same costs/drift as the
    backtester).
    """
    missing = set(ledger.tickers) - set(prices.columns)
    if missing:
        raise ValueError(f"prices missing ledger tickers: {sorted(missing)}")

    returns = prices.pct_change().dropna(how="all")
    if returns.empty:
        raise ValueError("need at least two price rows to evaluate a ledger")

    schedule = build_schedule(ledger, returns.index)
    bt = evaluate_weight_schedule(
        schedule, returns, cost_model=ledger.cost_model(), name="paper"
    )
    equity = (ledger.initial_capital * bt.wealth).rename("equity")
    return PaperResult(ledger=ledger, equity_curve=equity, backtest=bt, schedule=schedule)
