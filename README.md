# portfolio_manager

A personal, agentic portfolio dashboard. The trading happens manually in Robinhood;
this project does the analysis, the math, and the agent-driven research so the
rebalance decisions are well-informed.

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
│   ├── tools/       # tool functions wrapping core/ for LLM use
│   ├── prompts/     # system prompts, rubrics
│   ├── evals/       # eval set + grading harness
│   ├── research.py  # research agent (fundamentals + news → memo)
│   └── manager.py   # portfolio agent (proposes rebalances)
├── notebooks/       # research artifacts (Markowitz frontier, FF regressions, etc.)
├── app/             # Streamlit dashboard
├── tests/           # pytest
├── memos/           # generated research memos (gitignored except templates)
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

### Phase 3 — Fundamentals layer (1–2 weeks)
EDGAR parsing for 10-K/10-Q per holding → tidy income/balance/cashflow.
Ratios (P/E, EV/EBITDA, ROIC, FCF yield, net debt/EBITDA). Toy DCF with
WACC + terminal-growth sensitivity. Earnings calendar.

### Phase 4 — Agent v1: research agent (1–2 weeks)
~150-line tool-use loop (LiteLLM for provider portability).
Tools: `get_prices`, `get_fundamentals`, `get_news`, `read_filing`,
`write_memo_to_file`. Query: "what's going on with NVDA this week" →
markdown memo in `memos/`. **Build a 20-query eval set with rubric grading
before tuning prompts** — most agent projects rot without evals.

### Phase 5 — Agent v2: portfolio agent (1–2 weeks)
Tools wrap the Phase 2 core: `compute_efficient_frontier`,
`propose_rebalance(target_vol, constraints)`, `stress_test(scenario)`,
`factor_decomposition`. Reads `positions.csv` + a stated objective, outputs
a rebalance proposal as a markdown table. **Never places orders.**

Split into research subagent + optimization subagent + planner — this is
where multi-agent patterns earn their keep.

### Phase 6 — Streamlit dashboard (3–5 days)
Four tabs: Holdings, Risk, Research (chat + memo viewer), Rebalance (chat +
proposal viewer with diff against current).

### Phase 7 — Polish (1 week)
Public GitHub, architecture diagram, backtest write-up with the
online-learning benchmark, one short blog post. The interviewer artifact.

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
uv sync                          # install deps
cp .env.example .env             # fill in API keys
# edit data/positions/positions.csv with your current holdings
```

## Status

- Phase 0 (skeleton) ✅
- Phase 1 (data layer) ✅ — 21 tests passing
- Phase 2 (quant core) — next
