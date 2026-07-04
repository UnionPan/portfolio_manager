# portfolio_manager

A personal, agentic portfolio dashboard. The trading happens manually in Robinhood;
this project does the analysis, the math, and the agent-driven research so the
rebalance decisions are well-informed.

**Docs:** [Architecture & diagram](docs/architecture.md) ·
[Online-learning vs Markowitz backtest](docs/backtest.md) ·
[Project write-up](docs/blog.md) — 218 tests, MIT-licensed.

## Goals

This project serves four overlapping learning goals:

1. **AI agent engineering** — tool-use loops, multi-agent orchestration, memory,
   evals. The portfolio domain is the substrate.
2. **Quant portfolio theory** — Markowitz, Black-Litterman, risk parity,
   factor models, online-learning portfolio selection, backtesting.
3. **Fundamentals & macro** — DCF, multiples, earnings, regime detection from
   SEC filings, FRED macro series, and news.
4. **Industry-prep signaling** — clean code, reproducible notebooks, a real
   GitHub artifact pointing recruiters at.

## Non-goals

- **Automated trading.** No order placement, ever. The agent writes
  *rebalance proposals* as markdown; the human executes them in Robinhood.
- **Real-time / HFT.** End-of-day to weekly cadence is enough.
- **Production multi-user infra.** One user (me), local-first.

## Architecture

```
portfolio_manager/
├── data/
│   ├── raw/         # raw API dumps (gitignored)
│   ├── cache/       # parquet cache of returns, fundamentals (gitignored)
│   └── positions/   # positions.csv — manually maintained from Robinhood export
├── core/            # pure-Python quant library (no agent code, no UI)
│   ├── data.py      # data layer: prices, fundamentals, macro, news
│   ├── portfolio.py # Portfolio + Position dataclasses
│   ├── risk.py      # vol, VaR, CVaR, drawdown, factor regression
│   ├── optimizer.py # Markowitz, Ledoit-Wolf, Black-Litterman, resampled EF
│   ├── online.py    # online-learning baselines (CRP, EG, Universal Portfolio)
│   └── backtest.py  # walk-forward harness with transaction costs
├── agents/
│   ├── tools/       # tool functions wrapping core/ (research + portfolio toolboxes)
│   ├── prompts/     # system prompts (research, portfolio)
│   ├── evals/       # eval set + grading harness
│   ├── loop.py      # shared provider-agnostic tool-use loop
│   ├── research.py  # research agent (fundamentals + news → memo)
│   └── portfolio.py # portfolio agent (proposes rebalances; never trades)
├── notebooks/       # research artifacts (Markowitz frontier, FF regressions, etc.)
├── app/             # dashboard: backend/ (FastAPI) + frontend/ (Vite+React+TS)
├── tests/           # pytest
├── memos/           # generated research memos (gitignored except templates)
├── proposals/       # generated rebalance proposals
├── configs/         # YAML configs: risk targets, constraints, universe
└── scripts/         # one-shot CLIs (fetch_data, run_backtest, ...)
```

## The 7-phase roadmap

### Phase 0 — Skeleton (1–2 days)
Repo layout, `pyproject.toml`, `.env.example`, README, positions.csv template,
git init. Nothing runs yet. *This is what's done so far.*

### Phase 1 — Data layer ✅
`core/data.py` wrappers around yfinance (prices, dividends), FRED (rates, CPI,
VIX), SEC EDGAR (filings metadata). Parquet caching via `core/cache.py`.
Output: `notebooks/01_data_smoketest.ipynb` loads your holdings, fetches 2y of
prices + benchmark, computes returns, plots normalized prices / rolling vol /
correlation heatmap, pulls VIX + yield curve from FRED, lists recent SEC
filings, and marks the portfolio to market.

Public API:

```python
from core.data import (
    get_prices,            # adj close prices, DataFrame indexed by date
    get_returns,           # arithmetic or log returns
    get_portfolio_returns, # convenience: portfolio + benchmark
    get_fred_series,       # one FRED series (alias-aware)
    get_fred_multi,        # multiple FRED series joined
    get_filings,           # recent SEC filings metadata
    get_filing_text,       # 10-K/10-Q/8-K plain-text excerpt (keyword-centered)
    get_company_metadata,  # SIC sector / is_financial / fiscal year-end
    get_news,              # Alpha Vantage headlines + per-ticker sentiment
    get_earnings_calendar, # past + upcoming earnings (EPS est/actual/surprise)
    next_earnings_date,    # next scheduled earnings date
    resample_returns,      # daily → weekly/monthly compounding
    MACRO_SERIES,          # alias dict: 'vix' → 'VIXCLS', etc.
    BENCHMARKS,            # SPY/QQQ/IWM/VTI/AGG/GLD with descriptions
)
```

All cached to `data/cache/<subdir>/` with TTLs: prices 1h, macro 6h, filings 1d.
Pass `force_refresh=True` to bypass.

### Phase 2 — Quant core (2 weeks)
**The meat for industry prep.**

- **Markowitz, done right.** Sample-mean Markowitz as baseline, then layer
  Ledoit-Wolf shrinkage on the covariance, James-Stein on the means,
  Black-Litterman to inject views, resampled efficient frontier (Michaud).
- **Online-learning baselines.** Constant-rebalanced portfolio, exponentiated
  gradient (Helmbold-Schapire-Singer-Warmuth), Cover's Universal Portfolio.
  Benchmark against classical Markowitz. *This is the differentiator* — most
  candidates haven't touched online portfolio selection.
- **Risk analytics.** Realized + downside vol, VaR (parametric / historical /
  Cornish-Fisher), CVaR, max drawdown, beta to SPY, FF-3 / FF-5 factor
  regression.
- **Backtest harness.** Walk-forward, no look-ahead, transaction costs.

Done so far (Phase 2.1):

```python
# core/risk.py
from core.risk import (
    annualized_return, annualized_volatility,
    sharpe_ratio, sortino_ratio, calmar_ratio,
    drawdown_series, max_drawdown, max_drawdown_duration,
    value_at_risk, conditional_value_at_risk,    # historical / parametric / Cornish-Fisher
    beta, downside_deviation,
    fama_french_regression,                       # FF-3 or FF-5 via Ken French data
    portfolio_return, portfolio_volatility, portfolio_sharpe,
    summary,                                       # one-stop DataFrame report
)

# core/optimizer.py
from core.optimizer import (
    PortfolioOptimizer,                            # main entry point
    Constraints,                                   # long_only, weight_bounds,
                                                   # max_gross_leverage,
                                                   # sum_to, previous_weights,
                                                   # turnover_penalty
    sample_mean, sample_covariance,
    ledoit_wolf_covariance,                        # returns (cov, δ)
    james_stein_mean,                              # Jorion Bayes-Stein shrinkage
    resampled_frontier,                            # Michaud resampled frontier
)
```

`PortfolioOptimizer` methods: `min_variance`, `max_sharpe(rf)`,
`target_return(r)`, `target_volatility(σ)`, `efficient_frontier(n_points)`.
All accept a `Constraints` object for long-only / shorts, weight bounds,
margin leverage limit, and turnover penalty against a previous portfolio.
`PortfolioOptimizer.from_moments(mu, cov)` optimizes on externally-supplied
moments (e.g. a Black-Litterman posterior). `mean_estimator="james_stein"`
switches on shrinkage of the noisy sample mean.

Done so far (Phase 2.2):

```python
# core/online.py — online portfolio selection (the bandits/online-learning view)
from core.online import (
    OnlineResult,          # weights DataFrame + wealth Series + log_growth_rate
    price_relatives,
    run_crp,               # constant rebalanced portfolio (fixed weights)
    run_uniform_crp,       # the 1/n benchmark
    best_crp_weights,      # BCRP — hindsight optimum (cvxpy), regret yardstick
    run_best_crp,
    run_eg,                # exponentiated gradient (HSSW 1998), regret O(√(T log n))
    run_universal,         # Cover's Universal Portfolio (Monte Carlo), regret O(log T)
)

# core/backtest.py — walk-forward + the shared cost/fill core
from core.backtest import (
    TransactionCostModel,        # commission + slippage bps + margin borrow
    evaluate_weight_schedule,    # THE DRY CORE: weights → net wealth (also the
                                 # future paper engine's heart)
    walk_forward,                # rolling-window backtest, drift-aware, no look-ahead
    uniform_strategy,            # strategy factories
    markowitz_strategy,
    BacktestResult,              # .summary() → risk metrics + turnover + cost
)
```

Both online runners and the backtester produce wealth via the same accounting:
a constant zero-cost weight schedule through `evaluate_weight_schedule`
reproduces `run_crp` wealth exactly (cross-module test pins this).

Comparison notebooks done: `03_efficient_frontier.ipynb` (frontier on your
holdings, sample vs Ledoit-Wolf, margin-aware, plus Black-Litterman tilts and a
resampled frontier) and `04_online_vs_markowitz.ipynb` (online learning vs
Markowitz, gross vs net of costs, regret vs BCRP — the interview artifact).

Done (Phase 2.3 — estimation-error remedies):

```python
from core.black_litterman import (
    View,                          # absolute or relative view, optional confidence
    black_litterman,               # equilibrium prior + views → posterior (μ, Σ)
    implied_equilibrium_returns,   # reverse optimization: Π = δ Σ w_mkt
    implied_risk_aversion,         # δ from market excess return / variance
    build_pq,                      # views → (P, Q) pick matrix
)
```

Black-Litterman is the bridge from the research/portfolio agent's qualitative
views to optimizer tilts: each `View` becomes a row of (P, Q), stated confidence
sets Ω, and the posterior feeds `PortfolioOptimizer.from_moments`. James-Stein
shrinks the sample mean toward the min-variance target; the resampled (Michaud)
frontier averages weights across Monte-Carlo resamples for stability. Together
they directly attack the "Markowitz over-bets on noise" failure mode.

### Phase 2.5 — Paper trading engine ✅ (`core/paper.py`)
A forward-running simulated account — the **safe sandbox where the portfolio
agent's proposals can be "executed"** against fake money, while every real order
still goes through your hands in Robinhood.

```python
from core.paper import PaperLedger, evaluate_ledger
from core.data import get_prices

led = PaperLedger(initial_capital=100_000, slippage_bps=5)
led.record("2026-01-02", {"AAPL": 0.5, "MSFT": 0.5})   # apply a rebalance
led.record("2026-02-03", {"AAPL": 0.34, "MSFT": 0.33, "NVDA": 0.33})
led.save("data/paper/ledger.json")

prices = get_prices(led.tickers, start="2026-01-01")
res = evaluate_ledger(led, prices)
print(res.current_value, res.summary())
```

A `PaperLedger` persists just the starting capital, the cost model, and the
chronological list of dated **target-weight rebalances** (JSON). Performance
isn't stored — it's *computed* by forward-filling those targets into a daily
schedule and replaying it through the project's single accounting core,
`core.backtest.evaluate_weight_schedule`. So paper P&L is consistent *by
construction* with the walk-forward backtests (same drift handling, same
`TransactionCostModel`), pinned by a test that the dollar equity curve equals
`initial_capital × evaluate_weight_schedule(...).wealth`. Pairs naturally with a
scheduled task (append the agent's latest proposal, re-evaluate at the close) to
build a real out-of-sample track record before trusting it with actual money.

### Phase 3 — Fundamentals layer ✅
SEC XBRL companyfacts → tidy income/balance/cashflow per holding, ratios, DCF.

```python
from core.fundamentals import (
    get_fundamentals,        # ticker → Fundamentals (XBRL companyfacts)
    fundamentals_from_facts, # pure assembly from a facts dict (testable)
    get_company_facts,       # raw XBRL JSON
    Fundamentals,            # .income_statement/.balance_sheet/.cash_flow,
                             # .free_cash_flow/.ebitda/.net_debt/.shares/.latest()/.filer_type
    detect_filer_type,       # 'general' vs 'financial' (bank/insurer) from XBRL tags
    financial_ratios,        # margins, ROE/ROA/ROIC, leverage, P/E, EV/EBITDA, FCF yield
                             # (+ efficiency ratio & NIM for financial filers)
    simple_dcf,              # two-stage DCF (WACC + Gordon terminal)
    dcf_sensitivity,         # WACC × terminal-growth fair-value grid
)
```

Handles tag drift (candidate-tag lists), duration vs instant concepts, and
amendment dedup (latest-filed wins). `notebooks/05_fundamentals.ipynb` pulls
statements per holding, builds a cross-portfolio ratio table, and runs a DCF
with sensitivity heatmap on the largest name.

**Financial filers (banks/insurers).** `detect_filer_type(facts)` classifies a
company from its XBRL tags; banks/insurers (interest/non-interest income,
premiums) use `FINANCIAL_INCOME_CONCEPTS` instead of the revenue/COGS template,
`Fundamentals.filer_type` records the choice, and `financial_ratios` adds the
metrics that actually describe a bank — efficiency ratio and net interest margin
— while the COGS-based margins (NaN for these filers) are dropped by callers.
SIC sector also comes from `core.data.get_company_metadata` (`is_financial`).

**Earnings calendar.** `core.data.get_earnings_calendar(ticker)` returns past +
upcoming earnings dates (EPS estimate / reported / surprise%); future rows have
NaN reported EPS. `next_earnings_date(ticker)` gives the next scheduled date —
the single most useful catalyst flag for a "what's going on this week" query.

ETFs remain out of scope for company fundamentals (no XBRL company facts); the
fundamentals tool reports this cleanly rather than fabricating statements.

### Phase 4 — Agent v1: research agent ✅
Provider-portable tool-use loop (LiteLLM): query in → markdown memo in `memos/`.

Layout:
- `agents/tools/base.py` — `Tool` (name + JSON-Schema + callable) and `Toolbox`
  (schema export in OpenAI/LiteLLM `tools=[...]` shape, call routing, call log).
  Tools always return a string; a tool that raises is caught and returned to the
  model as an error payload instead of crashing the loop.
- `agents/tools/research_tools.py` — five read-only tools wrapping `core`:
  `get_prices` (window return/vol/range), `get_fundamentals` (latest XBRL
  financials + ratios), `get_news` (Alpha Vantage headlines + per-ticker
  sentiment), `read_filing` (10-K/10-Q/8-K text excerpt, optional keyword), and
  `write_memo_to_file` (slugified `.md` into `memos/`). Each returns a compact
  dict of *citeable* numbers, not raw frames.
- `agents/prompts/research_system.md` — the contract: read-only, **never invent
  numbers** (every figure traces to a tool call), distinguish fact from
  inference, finish by writing one memo.
- `agents/research.py` — `ResearchAgent` with an **injectable `completion_fn`**
  (default lazily imports litellm), so the whole loop is unit-testable offline
  with a scripted fake. Threads tool calls/results, detects the written memo (or
  autosaves the final answer), returns a `ResearchResult` with the full tool
  trace. `research("what's up with NVDA?")` for one-shot use.
- `agents/evals/` — 20-query set (`queries.py`) with per-query rubrics + expected
  tools + tickers; a two-layer grader (`grade.py`): **deterministic guards**
  (tool coverage, tool-success rate, memo written, memo has numbers, and an
  anti-hallucination check that every ticker-like token in the memo was actually
  fetched) plus an **LLM-as-judge** (1-5, given the real tool log to verify
  grounding). `python -m agents.evals.run_evals` runs the set and writes a
  scorecard to `agents/evals/results/`.

New data-layer support: `core.data.get_news` (Alpha Vantage NEWS_SENTIMENT,
1h cache) and `core.data.get_filing_text` (EDGAR primary-doc fetch + dependency-
free HTML→text, keyword-centered excerpt).

Run the agent (needs a model API key in `.env`, `DEFAULT_RESEARCH_MODEL`):

```python
from agents.research import research
res = research("What's going on with NVDA this week?")
print(res.answer, res.memo_path, res.tools_used)
```

### Phase 5 — Agent v2: portfolio agent ✅
Reads the real `positions.csv` + a stated objective and emits a rebalance
*proposal* as a markdown table. **Analysis only — never places orders or moves
money** (enforced by the prompt and a test asserting the toolbox exposes no
order/execution/transfer tool).

- `agents/loop.py` — the provider-agnostic tool-use loop, extracted so the
  research and portfolio agents share one tested implementation
  (`run_tool_loop`, `extract_message`, `parse_args`, injectable `completion_fn`).
- `agents/tools/portfolio_tools.py` — nine tools over the Phase 2 core, bound to
  a positions file via `build_portfolio_toolbox(positions_path, proposal_dir)`:
  `load_portfolio`, `risk_summary`, `compute_efficient_frontier`,
  `optimize_portfolio` (max_sharpe / min_variance / target_vol / target_return),
  `propose_rebalance` (weight + dollar trade deltas, never an order),
  `stress_test` (beta-to-SPY shock), `factor_decomposition` (Fama-French),
  `apply_views` (**Black-Litterman** — turns the user's directional views into
  optimizer tilts), and `write_proposal_to_file`.
- `agents/prompts/portfolio_system.md` — the contract: never trade, never invent
  numbers, respect constraints, route views through Black-Litterman, output a
  trade table the user executes manually.
- `agents/portfolio.py` — `PortfolioAgent` (and `propose(...)` one-shot) writing
  proposals to `proposals/`.

```python
from agents.portfolio import propose
res = propose("Rebalance me to max Sharpe, long-only, cap any name at 25%.")
print(res.answer, res.proposal_path, res.tools_used)
```

Future extension: split into research subagent + optimization subagent +
planner — where multi-agent patterns earn their keep.

### Phase 6 — Dashboard (FastAPI + React/TypeScript) ✅
A FastAPI backend over the existing core/agents, and a Vite + React + TypeScript
single-page app. Chosen over Streamlit for the realistic client/server split
(the agents run server-side behind a JSON API) — a better industry-signaling
artifact, and the endpoints stay serializable so a static-export demo is a small
follow-on.

- `app/backend/` — `create_app(...)` factory. Data endpoints reuse the portfolio
  tools (`/api/holdings`, `/api/risk`, `/api/frontier`); `/api/memos` and
  `/api/proposals` serve the generated markdown (path-traversal guarded);
  `/api/research` and `/api/rebalance` drive the agents with an injectable
  `completion_fn` (testable offline, graceful 503 when no key/litellm). There is
  **no** order / money-movement route — asserted by a test.
- `app/frontend/` — tabs for Holdings, Risk, Frontier (Recharts scatter with
  max-Sharpe / min-var / current markers), Research / Rebalance (run the agent,
  browse and render the saved memos/proposals with GFM tables), and **Notebook**
  — an embedded `@datalayer/jupyter-react` notebook whose cells run in the
  project venv, so `import core` works. The dashboard intentionally does not
  expose a full JupyterLab file browser/editor.
- `scripts/run_api.py` (uvicorn), `scripts/run_jupyter_server.py` (the headless
  kernel backend the Notebook tab attaches to — CORS + token for the Vite
  origin), and `scripts/run_lab.py` (optional developer-only full JupyterLab in
  the same venv).

Run it — one command (recommended). After a one-time `npm install` in
`app/frontend`, `honcho` runs all three servers from a single terminal with
combined logs; Ctrl-C stops everything:

```bash
cd app/frontend && npm install && cd ../..   # one time
honcho start                                  # api + jupyter + web together
# → API http://127.0.0.1:8000 · kernel :8888 · UI http://localhost:5173
```

Or run them in separate terminals if you prefer to see each on its own:

```bash
python scripts/run_api.py                        # API → http://127.0.0.1:8000  (/docs)
python scripts/run_jupyter_server.py             # kernel → http://127.0.0.1:8888
cd app/frontend && npm run dev:force              # UI  → http://localhost:5173
```

The Vite dev server proxies `/api` to the backend, so it's one origin in the
browser — no CORS fiddling. The agent tabs need a model API key in `.env`; the
Notebook tab needs `scripts/run_jupyter_server.py` running first. The embedded
notebook uses the real `@datalayer/jupyter-react` v2 API (`useJupyter` +
`Notebook`) and the Vite config includes a small compatibility shim for the
package's `service-worker?text` import. The dev frontend command forces Vite to
refresh its optimized dependency cache so those notebook shims are applied after
package changes. The Jupyter server helper allows both
`http://localhost:5173` and `http://127.0.0.1:5173` as dev origins, and fails
fast if port 8888 is occupied instead of silently moving to another port.

### Phase 7 — Polish ✅
MIT `LICENSE`; a Mermaid [architecture diagram](docs/architecture.md); the
[online-learning vs Markowitz backtest write-up](docs/backtest.md) (methodology
fixed, figures reproduced from notebook 04); a short [project write-up](docs/blog.md);
hardened `.gitignore` (no `.env`, positions, caches, `node_modules`, or generated
memos/proposals). Ready to push to a public GitHub (see "Publishing" below).

## Design principles

- **Quant core first, agents second.** If the agent calls `compute_var()`,
  `compute_var()` had better be unit-tested. Agents amplify whatever's under
  them — including bugs.
- **The agent never invents numbers.** Every numeric claim in a memo cites
  a tool call. This is a hard contract enforced in prompts and checked in
  evals.
- **No automated trading. No order placement. No money movement.**

## Setup

```bash
cd portfolio_manager
uv sync --extra dev              # or: pip install -e ".[dev]"
cp .env.example .env             # fill in API keys
# edit data/positions/positions.csv with your current holdings
#   (or skip — refresh from Robinhood instead; see below)
```

## Connecting to Robinhood (optional)

Robinhood has no first-party retail API. We use the unofficial
`robin_stocks` library, wrapped in `core/broker.py` with a **read-only
contract**: the wrapper exposes only account-state and market-data getters;
the order-placing and money-movement functions in `robin_stocks` are never
imported into the wrapper's public surface. A unit test enforces this — if a
method starting with `order_`, `place_`, `deposit_`, `withdraw_`, or `cancel_`
ever shows up on `RobinhoodClient`, `test_no_order_or_money_methods_exposed`
fails. The point is to make automated trading require a deliberate,
documented decision — not an accident.

To pull your real positions:

```bash
# .env needs RH_USERNAME + RH_PASSWORD
python scripts/refresh_positions.py            # interactive MFA prompt
python scripts/refresh_positions.py --dry-run  # print holdings, don't write
python scripts/refresh_positions.py --backup   # save old csv to .bak first
```

First run prompts for the 6-digit MFA code, then caches the auth token to
`~/.tokens/robinhood.pickle` for ~24h. Subsequent runs are silent until the
token expires. If you want zero-prompt refreshes (e.g. scheduled), set
`RH_MFA_TOTP_SEED` in `.env` — the wrapper will generate codes via `pyotp`.

The CSV remains the source of truth for the rest of the pipeline.
Refreshing it from Robinhood is just one way to populate it; you can also
edit it by hand or import from a Robinhood account statement export.

## Status

- Phase 0 (skeleton) ✅
- Phase 1 (data layer) ✅
- Phase 1.5 (Robinhood read-only broker) ✅
- Phase 2.1 (risk + Markowitz optimizer) ✅
- Phase 2.2 (online learning + backtest harness) ✅
- Phase 2.x comparison notebooks (03_efficient_frontier, 04_online_vs_markowitz) ✅
- Phase 3 (fundamentals: XBRL statements, ratios, DCF, bank/insurer handling, earnings calendar) ✅
- Phase 4 (research agent: tools, LiteLLM loop, prompt, 20-query evals) ✅
- Phase 2.3 (Black-Litterman / James-Stein / resampled EF) ✅
- Phase 2.5 (paper trading engine: ledger + replay through the backtest core) ✅
- Phase 5 (portfolio agent: optimizer/risk/BL tools, rebalance proposals) ✅
- Phase 6 (dashboard: FastAPI backend + React/TS frontend, Jupyter link) ✅
- Phase 7 (polish: LICENSE, architecture diagram, write-ups, gitignore audit) ✅

All 7 roadmap phases complete. 218 tests passing.

## Publishing

The repo is clean for public release: `.env`, `data/positions/positions.csv`,
caches, `node_modules`, and generated memos/proposals are all gitignored, and no
secret is tracked. To put it on your own GitHub:

```bash
git add -A && git commit -m "Agentic portfolio manager: core, agents, dashboard"

# Option A — GitHub CLI (creates the repo and pushes):
gh repo create portfolio_manager --public --source=. --remote=origin --push

# Option B — manual: create an empty repo on github.com, then:
git remote add origin git@github.com:<you>/portfolio_manager.git
git push -u origin main
```

I don't handle your GitHub credentials — you run the push under your own auth
(`gh auth login`, an SSH key, or a personal access token).
