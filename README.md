# portfolio_manager

**A local, agentic portfolio dashboard.** It does the analysis, the math, and the
LLM-driven research so *you* make well-informed rebalance decisions — then execute
them yourself. It never places an order.

`v0.1.0` · Python 3.11+ · 273 tests · MIT-licensed

> **Safety first:** No automated trading, order placement, or money movement —
> anywhere. The agents write *rebalance proposals*; you execute trades in your own
> brokerage. The optional Robinhood integration is **read-only by contract**
> (enforced by a test).

## Live demo

A static snapshot of the dashboard is deployed to GitHub Pages:
**https://yunianpan.com/portfolio_manager/**

It's the real frontend built with `VITE_DEMO=1` — every number is a bundled
synthetic fixture, not a live portfolio. The agents and the embedded JupyterLab
only run locally, so in the demo the *Run agent* buttons are disabled (sample
memo and proposal included) and the console shows a placeholder. Deploys happen
automatically via [`.github/workflows/pages.yml`](.github/workflows/pages.yml)
on pushes to `master` that touch `app/frontend/`.

## What it is

A single-user tool you install and run on your own machine. You bring your own
API keys and holdings; it gives you:

- A **quant core** — risk analytics, a Markowitz optimizer (with Ledoit-Wolf,
  James-Stein, Black-Litterman, resampled frontier), online portfolio-selection
  algorithms, a walk-forward backtester, a paper-trading ledger, and market
  signals.
- Two **LLM agents** — a *research* agent (fundamentals, news, filings, signals,
  macro → a cited memo) and a *rebalance* agent (your holdings + an objective → a
  proposal table you execute manually).
- A **dashboard** — FastAPI backend + React/TypeScript frontend with holdings,
  risk, the efficient frontier, the agents, and an embedded JupyterLab workspace.

## What it isn't

This is deliberately geek software — a power tool for people comfortable with a
terminal, not a consumer app. By design:

- **No hosted service, no accounts, no cloud.** Everything runs on your machine;
  your keys and holdings never leave it. The browser at `localhost` *is* the UI —
  there's no packaged desktop app and none is planned.
- **No "log in with your broker" button.** Broker OAuth via aggregators
  (Plaid/SnapTrade-style) requires a hosted backend and a business relationship;
  that's a different product. Here you bring holdings via CSV or the optional
  read-only Robinhood pull.
- **Configuration is files.** `.env` for keys, `positions.csv` for holdings,
  markdown for agent output. If you'd rather edit a file than click a settings
  wizard, you're the intended user.

## Quickstart

```bash
git clone <your-fork-url> portfolio_manager
cd portfolio_manager
./setup.sh                       # env + deps + .env + data dirs + frontend

# add at least one model key to .env (ANTHROPIC / OPENAI / GEMINI), then:
portfolio-manager doctor         # confirm what your keys unlock
portfolio-manager start          # launch API + Jupyter + Lab + web
```

Open **http://localhost:5173**. Full walkthrough in
[docs/getting-started.md](docs/getting-started.md).

## The `portfolio-manager` command

```bash
portfolio-manager setup          # one-time: .env, data dirs, frontend deps
portfolio-manager doctor         # which keys unlock which features + env checks
portfolio-manager start          # launch the whole dashboard (Ctrl-C stops all)
portfolio-manager start --only api,web
portfolio-manager --version
```

`doctor` reports the *presence* of each key (never its value) and what feature it
enables — so a partial setup is obvious at a glance:

```
Capabilities (which keys unlock which features):
  [x] Price & returns data (yfinance) - no key required
  [x] Research & rebalance agents - anthropic
  [x] Macro data (FRED) - key set
  [ ] News & sentiment (Alpha Vantage) - set ALPHA_VANTAGE_API_KEY
```

## Documentation

| Guide | For |
|-------|-----|
| [Getting Started](docs/getting-started.md) | install → configure → run, and troubleshooting |
| [Configuration](docs/configuration.md) | every `.env` variable and what it unlocks |
| [Usage](docs/usage.md) | the dashboard tabs, the agents, the notebook workspace |
| [Architecture](docs/architecture.md) | how the pieces fit (with a diagram) |
| [Agents](docs/agents.md) | agent design + the roadmap for improving them |
| [Roadmap & build log](docs/roadmap.md) | how it was built, and what's next |
| [Backtest write-up](docs/backtest.md) | online-learning vs Markowitz methodology |
| [CHANGELOG](CHANGELOG.md) | released changes (SemVer) |
| [Contributing](CONTRIBUTING.md) | conventions, gates, and the hard contract |

## Design principles

- **Quant core first, agents second.** If an agent calls `compute_var()`,
  `compute_var()` is unit-tested. Agents amplify whatever's under them.
- **The agent never invents numbers.** Every numeric claim cites a tool call —
  a hard contract enforced in prompts and checked in evals.
- **No automated trading. No order placement. No money movement.**

## Repository layout

```
core/      pure-Python quant library (data, risk, optimizer, online, backtest, ...)
agents/    LLM tool-use agents (research, portfolio) + tools + evals
app/       dashboard: backend/ (FastAPI) + frontend/ (Vite + React + TS)
pm/        installable-app layer: config + the portfolio-manager CLI
scripts/   process launchers + one-shot CLIs (e.g. refresh_positions)
docs/      guides, roadmap, architecture, write-ups
tests/     pytest (273 tests)
```

## Robinhood (optional, read-only)

Robinhood has no first-party retail API, so the app uses the unofficial
`robin_stocks` library wrapped read-only in `core/broker.py` — order and
money-movement functions are never exposed, and a test enforces it. Use it only
to populate `data/positions/positions.csv`; you can equally edit that file by
hand. See [docs/configuration.md](docs/configuration.md#connecting-to-robinhood-optional).

## Development

```bash
pytest -q            # full suite
ruff check .         # lint (notebooks excluded by design)
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Publishing

The repo is clean for public release: `.env`, `data/positions/positions.csv`,
caches, `node_modules`, and generated memos/proposals are all gitignored, and no
secret is tracked.

```bash
# GitHub CLI (creates the repo and pushes):
gh repo create portfolio_manager --public --source=. --remote=origin --push
```

You run the push under your own auth — this project never handles your
credentials.

## License

[MIT](LICENSE).
