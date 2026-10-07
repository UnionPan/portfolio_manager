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

**What we found** (2020-01 to 2026-09, as of 2026-10-07; rerun after the look-ahead fix in 52b59b2):

1. Diversified books are calibrated with every model (bias 0.8 to 1.2).
2. Optimized books are not: the model's own variance understates the realized variance of minimum-variance books by 1.4-1.8x long-only and 2.8-3.8x long/short.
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
| discretionary-style | 0.92 (0.82-1.01) | 0.92 (0.85-1.00) | 0.91 (0.84-1.00) | 1.02 (0.90-1.11) | 1.09 (0.94-1.22) |
| equal weight | 0.99 (0.81-1.17) | 0.94 (0.79-1.10) | 0.91 (0.77-1.08) | 1.07 (0.82-1.26) | 1.15 (0.84-1.35) |
| min variance, long-only | 0.96 (0.72-1.22) | 1.10 (0.85-1.39) | 1.02 (0.83-1.24) | 1.18 (0.83-1.36) | 1.08 (0.69-1.28) |
| min variance, long/short | 1.26 (0.94-1.62) | 1.55 (1.17-2.00) | 1.47 (1.15-1.82) | 1.79 (1.25-2.13) | 1.66 (0.84-2.10) |
| min variance, long/short, model alone | 2.77 | 3.36 | 3.17 | 3.84 | 3.53 |

Decision dates: about 340 for H ≤ 5, 170 for H = 10, 80 for H = 21, so long-horizon intervals are wide.

**Which risk model builds the lowest-risk books.**
HAR × QIS builds lower-risk minimum-variance long-only books than today's method, trailing Ledoit-Wolf, at every horizon from 3 sessions on: 14.9% vs 15.5% at H = 5, 16.1% vs 17.0% at H = 10, 15.7% vs 16.9% at H = 21.
The edge over trailing Ledoit-Wolf is not significant at 5% (p = 0.06 to 0.25).
Against EWMA × QIS it is: p = 0.003 at H = 5 and 0.005 at H = 10.
HAR × Ledoit-Wolf and HAR × sector factors are not significantly different, and no candidate beats the default at p < 0.05 at any horizon.
The default stays HAR × QIS: the lowest or nearly lowest realized risk everywhere, and no evidence against it.

**Known limits.**
- Heavily hedged long/short books are still understated by 1.3-1.8x in variance (12-35% in vol): read their reported vol as a floor.
- At H ≤ 5 diversified books are overstated by about 8% in variance (about 4% in vol), because the HAR vols forecast a range-based variance proxy that runs above close-to-close return variance.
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
| equal weight | 26.0% | 26.7% | 0.85 | -42.5% | 3.2x | 0.1% |
| inverse vol | 23.5% | 22.3% | 0.88 | -35.5% | 6.5x | 0.1% |
| minimum variance | 15.1% | 15.3% | 0.74 | -23.4% | 10.2x | 0.1% |
| momentum, long-only | 27.8% | 22.6% | 1.03 | -27.1% | 11.2x | 0.2% |
| momentum, long/short | 14.5% | 21.1% | 0.56 | -28.2% | 17.8x | 1.1% |
| momentum, long/short, γ = 2 | 20.5% | 26.4% | 0.69 | -24.1% | 18.3x | 1.1% |
| reversal, long/short | -1.7% | 14.5% | -0.32 | -31.7% | 91x | 2.3% |

Differences in net return per year, paired by window (HAC t in brackets):

| Comparison | H | 2020-26 | 2020-22 | 2023-26 |
|---|---|---|---|---|
| momentum long-only vs minimum variance | 5 | +12.0% (2.1) | +4.8% (0.6) | +17.8% (2.2) |
| momentum long-only vs minimum variance | 21 | +9.5% (2.4) | +7.5% (1.2) | +11.1% (2.2) |
| momentum long-only vs equal weight | 5 | +0.4% (0.1) | +7.7% (0.9) | -5.5% (-0.6) |
| momentum long/short (γ = 2) vs cash | 5 | +18.1% (1.7) | +2.6% (0.2) | +30.8% (1.8) |
| momentum long/short (γ = 2) vs cash | 21 | +15.6% (1.5) | -6.8% (-0.8) | +33.9% (2.2) |
| reversal long/short vs cash | 5 | -4.6% (-0.8) | -4.9% (-0.5) | -4.4% (-0.7) |
| minimum variance vs equal weight | 5 | -11.5% (-1.7) | +2.9% (0.3) | -23.2% (-2.4) |

**What we conclude.**
1. Momentum adds return to the same risk model and limits, but almost all of it came in 2023-26; in 2020-22 it was flat.
   It does not beat simply holding everything equally, and the market-neutral momentum book's return over cash is significant at 5% (one-sided) only at H = 3, and for the γ = 2 book also at H = 5.
2. Two biases flatter these numbers.
   The universe is today's catalog, so its names are partly there because they rose, a tailwind for long momentum.
   Today's quoted spreads are applied to every year.
3. Reversal, low volatility and the 52-week high add nothing after costs; reversal trades about 90 times its capital a year.
4. Minimum variance did its job (vol 15% against 27%, max drawdown -23% against -43%) at a lower Sharpe in this universe, where risk paid in 2023-26.
5. Defaults stay as they are: `implied_book` (your own bets, risk-managed) at H = 3 with γ = 5.
   Momentum is available as a return model or as a Black-Litterman view, and its IC switches it off if the record fades.
   No return model is promoted automatically; the weekly job's `evidence` tag shows which comparisons currently hold at p < 0.05.
