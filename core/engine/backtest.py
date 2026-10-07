"""Walk-forward tests of the engine's inputs and decisions, point-in-time.

    res = risk_backtest(engine, CANDIDATES, horizon=3, start="2020-01-02")
    res.summary()      # per risk model and portfolio type: realized vol, bias, QLIKE, coverage
    res.compare("har_qis", "trailing_lw")   # paired test on minimum-variance realized risk

Risk (docs/portfolio-engine.md, success criterion 1): at each decision date t
(every `step` sessions), each candidate risk model's Σ̂ builds portfolios
whose predicted variance is compared with the realized simple return over
the holding window, R = Π(1 + r_s) - 1 over sessions t+2 .. t+1+H:

    gmv_long_only    minimum variance, fully invested, 0 <= w <= 10%
    gmv_long_short   minimum variance, net 100%, gross <= 200%, |w| <= 10%
    equal_weight     1/n
    book             20 discretionary-style books: 30 names, 20 long / 10 short, gross 150%, net 50%
    random           20 random dollar-neutral books (gross 100%)

Books are the same for every model. Each row keeps the model's wᵀΣ̂w and the
flat-correlation check (optimize.flat_covariance); the engine reports the
larger. bias = mean(R²) / mean(predicted): 1 is calibrated, above 1 means risk
was underestimated, with a 90% block-bootstrap interval over dates.
coverage: share of |R| beyond 1.96 predicted sd (~5% if calibrated and normal).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core import conventions as cv
from core import voleval as ev
from core.engine.engine import Engine
from core.engine.optimize import flat_covariance, solve
from core.engine.spec import LongOnly, LongShort, PortfolioSpec, Universe

PORTFOLIOS = ("gmv_long_only", "gmv_long_short", "equal_weight", "book", "random")
N_BOOKS = 20


@dataclass(frozen=True)
class RiskCandidate:
    name: str
    vol_model: str
    corr_model: str


CANDIDATES = (
    RiskCandidate("trailing_lw", "trailing", "ledoit_wolf"),      # what the dashboard used before
    RiskCandidate("ewma_qis", "ewma", "qis"),
    RiskCandidate("har_lw", "har_shrunk", "ledoit_wolf"),
    RiskCandidate("har_sector_factor", "har_shrunk", "sector_factor"),
    RiskCandidate("har_qis", "har_shrunk", "qis"),               # the recommendation (docs/covariance-options.md)
)


def window_returns(engine: Engine, t: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Daily total returns over the holding window, sessions t+2 .. t+1+H (empty if it has not ended)."""
    tr = engine.market.total_returns
    i = int(np.searchsorted(tr.index, np.datetime64(t)))
    window = tr.iloc[i + 1 + cv.LAG: i + 1 + cv.LAG + horizon]
    return window if len(window) == horizon else window.iloc[0:0]


def realized_returns(engine: Engine, t: pd.Timestamp, horizon: int) -> pd.Series:
    """Simple total return per symbol from the close of t+LAG to the close of t+LAG+H (empty if
    the window has not ended). A day without a trade (a halt) counts as flat, so which names
    halt later never decides which names a book at t may hold."""
    window = window_returns(engine, t, horizon)
    if window.empty:
        return pd.Series(dtype=float)
    return (1 + window.fillna(0.0)).prod() - 1


def bias_interval(rows: pd.DataFrame, predicted: str = "reported", *, block: int = 10,
                  draws: int = 1000, seed: int = 0) -> tuple[float, float]:
    """90% moving-block bootstrap interval of mean(R²) / mean(predicted), resampling dates."""
    by_t = rows.assign(r2=rows["realized"] ** 2).groupby("t")[["r2", predicted]].mean()
    n = len(by_t)
    if n < 2 * block:
        return float("nan"), float("nan")
    r2, pred = by_t["r2"].to_numpy(), by_t[predicted].to_numpy()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(draws, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    ratios = r2[idx].mean(1) / pred[idx].mean(1)
    lo, hi = np.percentile(ratios, [5, 95])
    return float(lo), float(hi)


LIVE_WINDOW = 126       # sessions (about half a year) in the live calibration check


@dataclass(frozen=True)
class Calibration:
    horizon: int
    portfolio: str
    sessions: int
    bias: float             # mean realized R² / mean reported variance
    lo: float               # 90% interval
    hi: float
    bias_model: float       # against the model's own variance (no flat-correlation check)


def calibration(scores: pd.DataFrame, horizon: int, portfolio: str = "book",
                window: int = LIVE_WINDOW) -> Calibration | None:
    """Reported risk against realized over the last `window` scored sessions of live
    scores (pm_ml.risk_scores: as_of, horizon, portfolio, predicted, reported, realized)."""
    s = scores[(scores["horizon"] == horizon) & (scores["portfolio"] == portfolio)]
    if s.empty:
        return None
    sessions = np.sort(s["as_of"].unique())[-window:]
    recent = s[s["as_of"].isin(sessions)].rename(columns={"as_of": "t"})
    r2 = recent["realized"] ** 2
    # windows overlap by H - 1 sessions, so resample blocks of at least 2H sessions
    lo, hi = bias_interval(recent, "reported", block=max(10, 2 * horizon))
    return Calibration(horizon, portfolio, len(sessions), float(r2.mean() / recent["reported"].mean()),
                       lo, hi, float(r2.mean() / recent["predicted"].mean()))


@dataclass
class RiskBacktest:
    horizon: int
    rows: pd.DataFrame               # ROW_COLUMNS
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rows = self.rows.assign(reported=np.maximum(self.rows["predicted"], self.rows["flat"]))

    def summary(self) -> pd.DataFrame:
        """Per portfolio type and candidate, scored on the reported risk (bias_model: the
        optimizer's own wᵀΣ̂w)."""
        ann = cv.TRADING_DAYS / self.horizon

        def stats(g: pd.DataFrame) -> pd.Series:
            r2, pred = g["realized"] ** 2, g["reported"]
            lo, hi = bias_interval(g)
            return pd.Series({
                "n": len(g), "realized_vol": float(np.sqrt(r2.mean() * ann)),
                "predicted_vol": float(np.sqrt(pred.mean() * ann)), "bias": float(r2.mean() / pred.mean()),
                "bias_lo": lo, "bias_hi": hi, "bias_model": float(r2.mean() / g["predicted"].mean()),
                "qlike": float(ev.qlike_rows(r2, pred).mean()),
                "coverage": float((g["realized"].abs() > 1.96 * np.sqrt(pred)).mean()),
            })
        return self.rows.groupby(["portfolio", "candidate"]).apply(stats)

    def compare(self, a: str, b: str, portfolio: str = "gmv_long_only") -> dict[str, float]:
        """Is a's realized risk lower than b's on the same dates? (paired, HAC errors)"""
        r = self.rows[self.rows["portfolio"] == portfolio]
        pa = r[r["candidate"] == a].set_index("t")["realized"] ** 2
        pb = r[r["candidate"] == b].set_index("t")["realized"] ** 2
        both = pd.concat([pa, pb], axis=1, keys=["a", "b"]).dropna()
        return ev.diebold_mariano(both["a"], both["b"], both.index, horizon=1)


def random_books(n_names: int, rng: np.random.Generator, n: int) -> np.ndarray:
    """Dollar-neutral, gross 100%, weights on every name."""
    w = rng.normal(size=(n, n_names))
    w -= w.mean(axis=1, keepdims=True)
    return w / np.abs(w).sum(axis=1, keepdims=True)


def discretionary_books(n_names: int, rng: np.random.Generator, n: int, *, longs: int = 20,
                        shorts: int = 10, long_weight: float = 1.0, short_weight: float = 0.5) -> np.ndarray:
    """Concentrated long/short books like a discretionary manager's: random names, Dirichlet sizes."""
    longs, shorts = min(longs, n_names // 2), min(shorts, n_names - n_names // 2)
    out = np.zeros((n, n_names))
    for k in range(n):
        pick = rng.choice(n_names, longs + shorts, replace=False)
        out[k, pick[:longs]] = rng.dirichlet(np.ones(longs)) * long_weight
        out[k, pick[longs:]] = -rng.dirichlet(np.ones(shorts)) * short_weight
    return out


ROW_COLUMNS = ["t", "candidate", "portfolio", "k", "names", "predicted", "flat", "realized"]
DEFAULT_UNIVERSE = Universe(asset_classes=("stock",), include_held=False, min_history=252)


def score_session(engine: Engine, t: pd.Timestamp, candidates: tuple[RiskCandidate, ...] = CANDIDATES, *,
                  horizon: int, universe: Universe = DEFAULT_UNIVERSE, max_weight: float = 0.10,
                  seed: int = 0) -> list[tuple]:
    """Rows (ROW_COLUMNS) for one decision date; empty if its holding window has not ended."""
    realized = realized_returns(engine, t, horizon)
    if realized.empty:
        return []
    inputs = {}
    for c in candidates:
        spec = PortfolioSpec(universe=universe, horizon=horizon, vol_model=c.vol_model,
                             corr_model=c.corr_model, return_model="zero")
        inputs[c.name] = engine.inputs(spec, as_of=t)
    # every candidate is scored on the same names (eligible at t, whatever happens later) and the same books
    names = sorted(set.intersection(*(set(x.symbols) for x in inputs.values())))
    if len(names) < 10:
        return []
    n = len(names)
    r = realized.reindex(names).fillna(0.0).to_numpy()
    zero, mu = np.zeros(n), pd.Series(0.0, index=names)
    rng = np.random.default_rng([seed, t.toordinal()])          # same books whenever this date is scored
    books = {"book": discretionary_books(n, rng, N_BOOKS), "random": random_books(n, rng, N_BOOKS)}
    rows = []
    for c in candidates:
        cov = inputs[c.name].cov.loc[names, names]
        sigma, flat = cov.to_numpy(), flat_covariance(cov).to_numpy()
        ports = {
            "gmv_long_only": solve(mu, cov, pd.Series(dtype=float), gamma=1.0, constraints=LongOnly(max_weight),
                                   spreads=zero, borrow=zero, horizon=horizon).weights.to_numpy(),
            "gmv_long_short": solve(mu, cov, pd.Series(dtype=float), gamma=1.0,
                                    constraints=LongShort(gross=2.0, net=(1.0, 1.0), max_weight=max_weight),
                                    spreads=zero, borrow=zero, horizon=horizon).weights.to_numpy(),
            "equal_weight": np.full(n, 1 / n),
        }
        for p, w in ports.items():
            rows.append((t, c.name, p, 0, n, float(w @ sigma @ w), float(w @ flat @ w), float(w @ r)))
        for p, ws in books.items():
            for k, w in enumerate(ws):
                rows.append((t, c.name, p, k, n, float(w @ sigma @ w), float(w @ flat @ w), float(w @ r)))
    return rows


def risk_backtest(engine: Engine, candidates: tuple[RiskCandidate, ...] = CANDIDATES, *, horizon: int,
                  start: str = "2020-01-02", end: str | None = None, step: int | None = None,
                  universe: Universe = DEFAULT_UNIVERSE, max_weight: float = 0.10, seed: int = 0) -> RiskBacktest:
    """score_session every `step` sessions (default max(H, 5)) from `start` until windows end after `end`."""
    step = step or max(horizon, 5)
    sessions = engine.market.sessions
    lo = int(np.searchsorted(sessions, np.datetime64(pd.Timestamp(start))))
    hi = int(np.searchsorted(sessions, np.datetime64(pd.Timestamp(end)), side="right")) if end else len(sessions)
    rows: list[tuple] = []
    for i in range(lo, hi - horizon - cv.LAG, step):
        rows += score_session(engine, pd.Timestamp(sessions[i]), candidates, horizon=horizon,
                              universe=universe, max_weight=max_weight, seed=seed)
    return RiskBacktest(horizon, pd.DataFrame(rows, columns=ROW_COLUMNS),
                        {"start": start, "end": end, "step": step, "candidates": [c.__dict__ for c in candidates]})
