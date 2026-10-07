# Portfolio engine: conventions

The contract for every forecast model, the optimizer and every backtest.
Notebook, dashboard and agents all go through the same engine, so they all obey this page.
Implemented in `core/engine` (spec, point-in-time data, model registries, optimizer, risk backtests); section 9 has the measured risk accuracy.

## 1. Time and information

- t indexes NYSE trading sessions, taken from the official daily bars.
- ℱ_t is everything that exists by the **decision time τ_t = 09:00 ET on session t+1**: official bars through session t (published ~07:00 ET), 5-minute quotes through session t, earnings snapshots and FRED vintages as they were known at τ_t.
  Revised data is never used for an earlier decision.
- Models only ever receive data dated ≤ t; the engine slices the data before calling a model, so a model cannot look ahead by mistake.
- The universe is also point-in-time: a symbol is eligible at t only if it has traded by t (and, once we keep a dated universe history, only if it was in the universe then).

## 2. Execution and returns

- Trades execute at the **close of session t+1** (market-on-close or late in the day).
  One session passes between the information and the trade.
- Prices are a total-return index P_{i,s}: official close, split-adjusted, with dividends reinvested at the ex-date close (`pm_lake.dividends`).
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
  1. The vol models forecast summed daily log-variance (Garman-Klass + overnight); this stands in for Var(R_{i,t,H}).
     Measured (section 9): the proxy runs about 15-20% above close-to-close return variance at H ≤ 5 and about 5% at H = 21.
  2. Correlations from daily returns apply over H sessions (no serial correlation across days); checked with portfolio-level tests on R_{t,H} (section 9).

## 5. Evaluation

- **Inputs:**
  - μ̂: rank IC with realized R_{t,H}, calibration (realized on forecast), Diebold-Mariano tests against the zero forecast.
  - Σ̂: QLIKE of the diagonal against R², minimum-variance and random-portfolio tests on realized R_{t,H}.
- **Decisions:** walk-forward with point-in-time data, net of costs (realized utility, Sharpe, turnover, drawdown) against baselines (current book, equal weight, equal risk), with significance.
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
d.summary()                                            # expected return, vol (reported, section 9), turnover, cost, binding limits, provenance
d.table()                                              # per name: prev, target, trade, risk share, vol, mu, gain, spread, reason
d.risk_by_sector
eng.decide(spec, as_of="2025-04-08")                   # any past session: only data up to then is used
```

- `implied_book` backs out the returns that make the current book optimal (μ = γ Σ w_book, excess of cash), so with no limit binding the proposal is the book itself; limits, costs and any views move it from there.
  `zero` has no return premium at all and therefore tends toward cash.
- Held names with too little history are frozen at their weight; names the universe excludes are listed with the reason in `d.summary()["dropped"]`.
- An impossible spec raises `InfeasibleSpecError` with the reason (for example, too few names for the net exposure asked).
- HAR refits on a 21-session grid with targets that ended by the refit date; provenance says which.
- Every name in `d.table()` has a `reason` (`core/engine/explain.py`).
  Buying a little of name i at the current weights changes the objective by gain_i = μ_i − γ(Σw⁻)_i, against its half-spread (plus borrow when shorting).
  A trade that follows its own gain is explained by it, and by whether the view or risk drives it.
  Other trades are forced: a per-name cap, the budget, gross or net exposure, or the other trades (selling a name whose risk they raised offsets them; buying one whose risk they lowered diversifies).
  Held names the optimizer could not touch say why (too little data, or outside the chosen universe).
- With `implied_book`, the expected return is backed out of the book (μ = 5Σw), so it is not a forecast; γ below 5 adds risk to the same bets, above 5 trims them.

**Dashboard.** The Optimizer tab (`app/backend/engine.py`, `app/frontend/src/components/OptimizerTab.tsx`) runs `decide` on the book in `data/positions/positions.csv`.
Pick the universe (held names, sectors, the whole universe, top N by liquidity), the horizon, the three models, γ and the limits.
It shows the reported vol with the model and flat-check numbers, the trade list with reasons, risk by sector, provenance, and how the reported risk has held up (section 9, live once `risk-evaluate` has scored).
Market data is cached for 30 minutes; **Reload data** refreshes it.

**Agents.** The portfolio agent's `engine_proposal` tool (`agents/tools/portfolio_tools.py`) takes the same choices plus Black-Litterman views (expected return over the holding period) and returns the explained trade list.
Like everything here, it is analysis only: no tool or endpoint can place an order.

## 9. Risk accuracy (measured)

The question: when the engine says a book has 12% annualized vol, is that what it then does?

**How it is measured.**
`core.engine.backtest.risk_backtest` replays every decision date since 2020 (every max(H, 5) sessions) point-in-time.
Each risk model (vol model × correlation model) builds reference books on the stock universe (names with a year of history, about 140), and each book's predicted variance is compared with its realized squared return over the holding window:

| Book | What it is |
|---|---|
| `gmv_long_only` | minimum variance, fully invested, at most 10% per name |
| `gmv_long_short` | minimum variance, net 100%, gross at most 200%, at most 10% per name |
| `equal_weight` | 1/n |
| `book` | 20 discretionary-style books: 30 random names, 20 long and 10 short, gross 150%, net 50% |
| `random` | 20 random dollar-neutral books on every name |

Bias is mean(R²) / mean(predicted variance): 1 is calibrated, above 1 means the risk was understated.
Intervals are 90% block-bootstrap intervals over dates.
The comparison runs weekly in MLflow experiment `risk-model` (job `risk-backtest`).

**What we found** (2020-01 to 2026-09, as of 2026-10-07):

1. Diversified books are calibrated with every model (bias 0.8 to 1.1).
2. Optimized books are not: the model's own variance understates the realized variance of minimum-variance books by 1.5-1.8x long-only and 2.7-4.0x long/short.
   Every estimator shows it, including QIS.
3. An oracle check explains it.
   We re-scored the same books once with realized vols and once with realized correlations.
   The optimizer favors names whose vol is under-forecast and hedges that look better than they turn out to be (correlations matter more for long/short).
   With both replaced by their realized values, the bias is about 1.
4. Three fixes did not help: eigenvalue adjustment of the correlation matrix (QIS already corrects that bias), shrinking vols toward sector medians, and adding earnings-jump variance to names reporting in the window.
5. The fix that did help is a check the optimizer cannot exploit.
   The **flat-correlation check** keeps each name's vol and sets every pair to the universe's average correlation (`optimize.flat_covariance`), so a hedge gets only average credit.
   The engine reports the larger of the model's variance and the check: `d.summary()` has `vol_ann` (reported), `vol_ann_model` and `vol_ann_flat`.
   The optimizer itself still uses the model, which builds the lowest-risk books.

Realized over reported variance for the default risk model (HAR shrunk × QIS), with the model's own variance in the last row for comparison:

| Book | H=1 | H=3 | H=5 | H=10 | H=21 |
|---|---|---|---|---|---|
| discretionary-style | 0.85 (0.75-0.94) | 0.82 (0.76-0.89) | 0.84 (0.78-0.92) | 0.90 (0.78-0.99) | 1.01 (0.84-1.13) |
| equal weight | 0.96 (0.78-1.14) | 0.92 (0.77-1.08) | 0.90 (0.75-1.06) | 1.04 (0.80-1.23) | 1.12 (0.81-1.31) |
| min variance, long-only | 0.95 (0.70-1.22) | 1.08 (0.82-1.36) | 1.00 (0.80-1.22) | 1.17 (0.80-1.35) | 1.12 (0.68-1.33) |
| min variance, long/short | 1.21 (0.92-1.53) | 1.54 (1.13-2.03) | 1.44 (1.12-1.80) | 1.80 (1.23-2.17) | 1.72 (0.83-2.17) |
| min variance, long/short, model alone | 2.72 | 3.44 | 3.18 | 3.96 | 3.73 |

Decision dates: about 340 for H ≤ 5, 170 for H = 10, 80 for H = 21, so long-horizon intervals are wide.

**Which risk model builds the lowest-risk books.**
HAR × QIS has lower realized minimum-variance long-only risk than today's method, trailing Ledoit-Wolf: 14.5% vs 15.6% at H = 5 (p = 0.04) and 15.7% vs 17.0% at H = 10 (p = 0.07).
It also beats EWMA × QIS at H = 5 and 10 (p ≤ 0.02).
HAR × Ledoit-Wolf and HAR × sector factors are not significantly different, and no candidate beats the default at p < 0.05 at any horizon.
The default stays HAR × QIS.

**Known limits.**
- Heavily hedged long/short books are still understated by 1.2-1.8x in variance (10-35% in vol): read their reported vol as a floor.
- At H ≤ 5 diversified books are overstated by about 15% in variance (about 8% in vol), because the HAR vols forecast a range-based variance proxy that runs above close-to-close return variance.
  It is left as is: it errs on the safe side for a discretionary book, and lowering the vols would widen the gap for optimized books.
- A worst-case optimizer (minimize the larger of model and flat variance) lowered realized minimum-variance risk by 4-10% in an experiment, but its own reported risk is again understated.
  It is a candidate for the decision backtests (M5), not the default.

**Live.**
The `risk-evaluate` job scores the default model every session since 2025 at every horizon (`pm_ml.risk_scores`, MLflow `risk-model-live`).
If the whole 90% interval of realized over reported variance for the discretionary-style books, over the last 126 sessions, lies above 1.5 or below 0.67, it emails the single alert address.

## 10. Return models and net performance (measured)

**Signals** (`core/engine/signals.py`): 12-1 and 6-1 month momentum, 5-day reversal, distance from the 52-week high, low volatility.
A score at t uses returns up to t, and a name needs a year of history to be scored.

**Do they predict returns?**
Rank IC between the score at t and R over t+2 .. t+1+H, stocks with a year of history, every session from 2020-01 to 2026-09, with HAC t-statistics:

| Signal | H=1 | H=3 | H=5 | H=10 | H=21 |
|---|---|---|---|---|---|
| 12-1 momentum | 0.021 (t 3.6) | 0.028 (2.9) | 0.030 (2.5) | 0.033 (2.1) | 0.035 (1.7) |
| 6-1 momentum | 0.019 (3.5) | 0.025 (2.8) | 0.027 (2.4) | 0.027 (1.8) | 0.027 (1.5) |
| 52-week high | 0.014 (2.5) | 0.015 (1.7) | 0.017 (1.5) | 0.018 (1.2) | 0.026 (1.4) |
| 5-day reversal | 0.010 (2.0) | 0.014 (1.9) | 0.005 (0.7) | 0.005 (0.5) | 0.008 (0.8) |
| low volatility | 0.006 (0.9) | 0.000 (0.0) | -0.002 (-0.2) | -0.005 (-0.3) | -0.004 (-0.2) |

- Momentum is the only signal whose IC is positive in both 2020-22 and 2023-26 and survives sector neutralization.
- With 60 signal and horizon combinations tested (including sector-neutral versions), a couple of |t| > 2 are expected by chance; only momentum at H=1 clears a Bonferroni bar.
  Momentum gets the benefit of the doubt because it is a documented prior, not a discovery from this data.

**How the engine uses a signal.**
Grinold: α_i = IC × σ_{i,H} × z_i.
The IC is not a constant.
A decision at t uses the signal's own rank ICs whose windows had closed by t, shrunk by the evidence: mean × (1 - 1/t²), zero while t ≤ 1 or with under a year of IC history, and never flipped in sign (`signals.usable_ic`).
The provenance names the IC used, so a signal whose record fades switches itself off.

**Does it earn money net of costs?**
`core/engine/decisions.py` replays a policy every H sessions: decide on data through t, trade at the next close paying half-spreads and borrow, hold H sessions, let the book drift, repeat.
Universe: the 60 most liquid stocks with a year of history at each date; 2020-01 to 2026-09; γ = 5 unless noted; long-only books at most 10% per name; long/short books gross 150%, net 0-100%, at most 10% per name.
The weekly `decision-backtest` job keeps this current in MLflow.

At H = 5:

| Policy | Net return | Vol | Sharpe | Max drawdown | Turnover | Cost |
|---|---|---|---|---|---|---|
| equal weight | 25.0% | 26.7% | 0.82 | -43.5% | 3.2x | 0.1% |
| inverse vol | 22.1% | 22.2% | 0.83 | -36.1% | 6.5x | 0.1% |
| minimum variance | 12.9% | 15.3% | 0.61 | -24.4% | 9.9x | 0.1% |
| momentum, long-only | 28.3% | 23.5% | 1.01 | -27.7% | 11.2x | 0.2% |
| momentum, long/short | 16.9% | 21.9% | 0.64 | -22.2% | 18.2x | 1.1% |
| momentum, long/short, γ = 2 | 28.0% | 27.4% | 0.90 | -23.5% | 18.3x | 1.2% |
| reversal, long/short | -2.5% | 14.3% | -0.39 | -36.1% | 86x | 2.2% |

Differences in net return per year, paired by window (HAC t in brackets):

| Comparison | H | 2020-26 | 2020-22 | 2023-26 |
|---|---|---|---|---|
| momentum long-only vs minimum variance | 5 | +14.5% (2.4) | +7.7% (0.9) | +20.0% (2.4) |
| momentum long-only vs minimum variance | 21 | +11.0% (2.4) | +8.9% (1.2) | +12.8% (2.2) |
| momentum long-only vs equal weight | 5 | +1.8% (0.3) | +9.4% (1.2) | -4.3% (-0.5) |
| momentum long/short (γ = 2) vs cash | 5 | +24.5% (2.2) | +5.5% (0.5) | +39.9% (2.3) |
| momentum long/short (γ = 2) vs cash | 21 | +20.5% (1.8) | -4.1% (-0.4) | +40.7% (2.7) |
| reversal long/short vs cash | 5 | -5.5% (-1.0) | -5.4% (-0.5) | -5.6% (-1.1) |
| minimum variance vs equal weight | 5 | -12.6% (-1.8) | +1.7% (0.2) | -24.3% (-2.5) |

**What we conclude.**
1. Momentum adds return to the same risk model and limits, but almost all of it came in 2023-26; in 2020-22 it was flat.
   It does not beat simply holding everything equally.
2. Two biases flatter these numbers.
   The universe is today's catalog, so its names are partly there because they rose, a tailwind for long momentum.
   Today's quoted spreads are applied to every year.
3. Reversal, low volatility and the 52-week high add nothing after costs; reversal trades about 86 times its capital a year.
4. Minimum variance did its job (vol 15% against 27%, max drawdown -24% against -44%) at a lower Sharpe in this universe, where risk paid in 2023-26.
5. Defaults stay as they are: `implied_book` (your own bets, risk-managed) at H = 3 with γ = 5.
   Momentum is available as a return model or as a Black-Litterman view, and its IC switches it off if the record fades.
   No return model is promoted automatically; the weekly job's `evidence` tag shows which comparisons currently hold at p < 0.05.
