# Portfolio engine: conventions

The contract for every forecast model, the optimizer and every backtest.
Notebook, dashboard and agents all go through the same engine, so they all obey this page.
Status: draft for review; nothing here is implemented yet unless marked.

## 1. Time and information

- t indexes NYSE trading sessions, taken from the official daily bars.
- ℱ_t is everything that exists by the **decision time τ_t = 09:00 ET on session t+1**: official bars through session t (published ~07:00 ET), 5-minute quotes through session t, earnings snapshots and FRED vintages as they were known at τ_t.
  Revised data is never used for an earlier decision.
- Models only ever receive data dated ≤ t; the engine slices the data before calling a model, so a model cannot look ahead by mistake.
- The universe is also point-in-time: a symbol is eligible at t only if it has traded by t (and, once we keep a dated universe history, only if it was in the universe then).

## 2. Execution and returns

- Trades execute at the **close of session t+1** (market-on-close or late in the day).
  One session passes between the information and the trade.
- Prices are a total-return index P_{i,s}: official close, split-adjusted, with dividends reinvested at the ex-date close.
  *(Gap: the lake has no dividends yet.)*
- Supported holding horizons: **H ∈ {1, 3, 5, 10, 21} sessions**; each has its own vol model, evaluation and (when promoted) published forecasts.
- For holding horizon H, the targets are, componentwise:
  - simple return R_{i,t,H} = P_{i,t+1+H} / P_{i,t+1} − 1
  - log return X_{i,t,H} = log(P_{i,t+1+H} / P_{i,t+1})
- Portfolio returns use simple returns: Rᵖ_{t,H} = wᵀR_{t,H} for weights held over the horizon (no rebalancing inside it).
- Population targets: μ_{t,H} = E[R_{t,H} | ℱ_t] and Σ_{t,H} = Cov(R_{t,H} | ℱ_t); finite second moments, no distributional assumptions.

## 3. The decision

ŵ_t = argmax over w ∈ 𝒲_t of  wᵀμ̂_{t,H} − (γ/2) wᵀΣ̂_{t,H} w − c_t(w − w⁻_t)

- w⁻_t: the pre-trade portfolio, drifted with prices to the latest known close (session t).
  Drift during session t+1 is unknown at τ_t and ignored.
- μ̂ is the expected return in excess of cash; the portfolio's expected total return is the cash return plus wᵀμ̂ (financing at the cash rate). Cash then drops out of the objective as a constant.
- γ > 0: risk aversion, in the same units as μ̂ and Σ̂ (both per horizon, not annualized).
- **Costs** c_t(Δw) = Σᵢ sᵢ|Δwᵢ| + Σᵢ bᵢ (H/252) max(−wᵢ, 0):
  sᵢ is the half-spread estimated from the 5-minute quotes (commissions are zero), bᵢ the annual short-borrow rate.
- **Constraint presets** for 𝒲_t:
  - *long-only*: 1ᵀw = 1, 0 ≤ wᵢ ≤ uᵢ
  - *long/short*: Σᵢ|wᵢ| ≤ G (gross), a ≤ 1ᵀw ≤ b (net), |wᵢ| ≤ uᵢ, cash = 1 − 1ᵀw earns the risk-free rate
- The engine only proposes target weights and a trade list. It never places orders.

## 4. Estimating μ and Σ

Each is chosen by name from a registry, per spec.

- **Σ̂_{t,H} = D R D**:
  - D = diag of forecast vols for the holding window (sessions t+2 .. t+1+H) from a vol model (HAR champion, its variants, EWMA).
  - R = correlation from a correlation model (QIS, Ledoit-Wolf, sector factors) on daily returns ≤ t.
- **μ̂_{t,H}** from a return model: zero, shrunk historical mean, momentum/reversal alphas (scaled IC × vol × score), Black-Litterman with written views.
- **Stated approximations, each tested out of sample:**
  1. The vol models forecast summed daily log-variance (Garman-Klass + overnight); this stands in for Var(R_{i,t,H}). The gap (squared mean, log vs simple) is second order for H ≤ ~10 and is checked by scoring forecasts against realized R²_{i,t,H}.
  2. Correlations from daily returns apply over H sessions (no serial correlation across days); checked with portfolio-level tests on R_{t,H}.
  3. The current vol model targets sessions t+1 .. t+3; under this convention it must target t+2 .. t+1+H (to change).

## 5. Evaluation

- **Inputs:**
  - μ̂: rank IC with realized R_{t,H}, calibration (realized on forecast), Diebold-Mariano tests against the zero forecast.
  - Σ̂: QLIKE of the diagonal against R², minimum-variance and random-portfolio tests on realized R_{t,H}.
- **Decisions:** walk-forward with point-in-time data, net of costs — realized utility, Sharpe, turnover, drawdown — against baselines (current book, equal weight, equal risk), with significance.
- Everything is logged to MLflow; production inputs are published daily and live-scored like the vol forecasts.

## 6. Success criteria

In the order they can be proven:

1. **Accurate risk.** The risk predicted for a proposed portfolio matches what is realized (portfolio-level calibration, per horizon), and the engine's portfolios carry less realized risk than today's method (trailing Ledoit-Wolf on yfinance returns).
   Measurable without any return forecast.
2. **Explainable proposals.** Every proposal shows its risk breakdown by sector and name, the reason for each trade (risk, view, cost), and the model names and versions behind the numbers.
3. **Better net performance.** Higher realized utility and Sharpe after costs than the current book and an equal-risk baseline, in point-in-time walk-forward backtests, with significance.
   Depends on return models proving themselves first; until then the default return model is zero (pure risk management).

## 7. The spec

One object picks everything above:

| Field | Examples |
|---|---|
| universe | a list, sectors, held names, top-n by liquidity |
| horizon H | one of 1, 3, 5, 10, 21 sessions |
| vol model | `har@champion`, `har_sector`, `ewma` |
| correlation model | `qis`, `ledoit_wolf`, `sector_factor` |
| return model | `zero`, `shrunk_hist`, `momentum`, `black_litterman(views)` |
| γ, costs, constraints | risk aversion; spread/borrow model; `long_only` or `long_short(G, a, b, u)` |
| as of | the decision date t |

## 8. Using the engine (notebooks; the dashboard and agents call the same code)

```python
import pandas as pd
from core.engine import Engine, PortfolioSpec, Universe, LongShort, LongOnly, options

eng = Engine.from_bigquery()          # ~8 s: bars (history_start applied), dividends, universe, quotes
options()                             # the model registries with descriptions

spec = PortfolioSpec(
    universe=Universe(held_only=True),                 # or sectors=(...), symbols=(...), top_n=40
    horizon=3,                                         # 1, 3, 5, 10 or 21 sessions
    vol_model="har_shrunk", corr_model="qis",
    return_model="implied_book",                       # your book as the prior; or zero, momentum, black_litterman, ...
    gamma=5.0,
    constraints=LongShort(gross=1.5, net=(0.0, 1.0), max_weight=0.15),
)
d = eng.decide(spec, w_prev=current_weights)           # weights as fractions of the account; CASH ignored
d.summary()                                            # expected return, vol, turnover, cost, binding limits, provenance
d.table()                                              # per name: prev, target, trade, risk share, vol, mu, risk, spread
d.risk_by_sector
eng.decide(spec, as_of="2025-04-08")                   # any past session: only data up to then is used
```

- `implied_book` backs out the returns that make the current book optimal (μ = γ Σ w_book, excess of cash), so with no limit binding the proposal is the book itself; limits, costs and any views move it from there.
  `zero` has no return premium at all and therefore tends toward cash.
- Held names with too little history are frozen at their weight; names the universe excludes are listed with the reason in `d.summary()["dropped"]`.
- An impossible spec raises `InfeasibleSpecError` with the reason (for example, too few names for the net exposure asked).
- HAR refits on a 21-session grid with targets that ended by the refit date; provenance says which.
