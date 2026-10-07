# Roadmap & Build Log

This is the phase-by-phase history of how the project was built, followed by
what's planned next. The user-facing overview lives in the
[README](../README.md); deep dives are in
[architecture.md](architecture.md) and [backtest.md](backtest.md).

## Build log (shipped in 0.1.0)

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 0 | Skeleton — repo layout, `pyproject.toml`, `.env.example`, positions template | ✅ |
| 1 | Data layer — yfinance, FRED, SEC EDGAR wrappers; parquet cache | ✅ |
| 1.5 | Robinhood read-only broker wrapper (`core/broker.py`) | ✅ |
| 2.1 | Risk analytics + Markowitz optimizer (Ledoit-Wolf, James-Stein) | ✅ |
| 2.2 | Online-learning selection (CRP, EG, Universal) + walk-forward backtest | ✅ |
| 2.3 | Black-Litterman, James-Stein means, resampled (Michaud) frontier | ✅ |
| 2.4 | More online algorithms — ONS, PAMR, OLMAR, Anticor + strategy registry | ✅ |
| 2.5 | Paper-trading ledger (`core/paper.py`) replayed through the backtest core | ✅ |
| 2.6 | Market-signal technical indicators (`core/signals.py`) | ✅ |
| 3 | Fundamentals — SEC XBRL statements, ratios, DCF, bank/insurer handling | ✅ |
| 4 | Research agent — tools, LiteLLM loop, prompt, 20-query evals | ✅ |
| 5 | Portfolio agent — optimizer/risk/BL tools, rebalance proposals | ✅ |
| 6 | Dashboard — FastAPI backend + React/TS frontend + embedded Jupyter | ✅ |
| 7 | Polish — LICENSE, architecture diagram, write-ups, gitignore audit | ✅ |
| 8 | **Productization** — `portfolio-manager` CLI, config, docs, versioning | ✅ |

### Notable module APIs

- `core.data` — prices, returns, FRED macro, SEC filings, news, earnings calendar.
- `core.risk` — vol, Sharpe/Sortino/Calmar, VaR/CVaR, drawdown, beta, FF-3/FF-5.
- `core.optimizer` — `PortfolioOptimizer` (min-variance, max-Sharpe, targets,
  frontier), Ledoit-Wolf, James-Stein, resampled frontier; `Constraints`.
- `core.online` — CRP, EG, Universal, ONS, PAMR, OLMAR, Anticor; `ONLINE_STRATEGIES`
  registry, `run_all`, `summarize_strategies`.
- `core.backtest` — `TransactionCostModel`, `evaluate_weight_schedule` (the shared
  accounting core), `walk_forward`, `BacktestResult`.
- `core.black_litterman` — `View`, `black_litterman`, implied equilibrium returns.
- `core.paper` — `PaperLedger`, `evaluate_ledger`.
- `core.signals` — SMA, RSI, MACD, Bollinger %B, realized vol, momentum,
  distance-from-high, beta; `MarketSignals` snapshot.
- `core.fundamentals` — `get_fundamentals`, `financial_ratios`, `simple_dcf`,
  `dcf_sensitivity`, filer-type detection.
- `agents.research` / `agents.portfolio` — `research(...)` and `propose(...)`.

## What's next

Versioned, milestone-oriented — see [CHANGELOG.md](../CHANGELOG.md) for released
changes. The near-term focus is deepening the two agents; details and design in
[agents.md](agents.md).

### 0.2.x — Agent depth
- Split the research agent into research + optimization + planner subagents where
  the multi-agent pattern earns its keep.
- Higher-quality rebalance proposals: explicit constraint negotiation, turnover
  and tax awareness, and a proposal that cites the paper-ledger track record.
- Expand and harden the eval set; add rebalance-agent evals (not just research).

### 0.3.x — Track record & scheduling
- Scheduled task: append the agent's latest proposal to the paper ledger and
  re-evaluate at the close, building a real out-of-sample record.
- Surface the paper track record in the dashboard.

### ML platform: forecasts in the dashboard

The data platform (AWS collectors, GCP mirror) and the vol pipeline (MLflow, Cloud Run jobs) are described in [data-pipeline.md](data-pipeline.md) and [ml-pipeline.md](ml-pipeline.md).
The plan for putting their outputs to work, in order:

| Phase | What it adds | Status |
|-------|--------------|--------|
| 1 | **Volatility tab:** the trading universe with your positions, published forecasts vs realized vol per ticker, the backtest of every model, and a model picker | ✅ |
| 2 | **Evaluation:** a daily job grades each published forecast once its 3 sessions are over (champion vs EWMA), with charts and an email when the champion falls behind; training reports significance, calibration, sizing usefulness and failure slices; a stricter promotion gate (Diebold-Mariano test, sanity checks) | ✅ |
| 3 | **Intraday:** realized vol so far today vs the forecast, from the 5-minute quotes the AWS collectors already store | planned |
| 4 | **Portfolio engine:** forecast vols × shrunk correlations as the optimizer's risk model, at any holding horizon, with costs and limits; risk accuracy measured and live-scored ([portfolio-engine.md](portfolio-engine.md), section 9); the Optimizer tab and an agent tool with a reason for every trade (display only) | ✅ |
| 5 | **Returns:** Black-Litterman views on top of your book; a signal library whose ICs are measured point-in-time and switch a signal off when its record fades; weekly cost-aware decision backtests in MLflow ([portfolio-engine.md](portfolio-engine.md), section 10) | ✅ |
| 6 | **Universe editing:** add tickers from the dashboard; collectors read the list from S3 and backfill new names | planned |

### Later / exploratory
- Optional live-brokerage execution behind an explicit, documented opt-in and a
  broker with a real API (e.g. Alpaca / IBKR / Tradier) — never Robinhood, which
  has no official retail API. Still gated by the no-accidental-trading contract.
- Packaging for distribution (PyPI wheel, versioned releases, tagged builds).

### Non-goals

- A packaged desktop app (Electron/Tauri bundle, .dmg/.exe). The browser at
  `localhost` is the UI; `portfolio-manager start` is the launcher.
- A hosted service or any cloud component — no accounts, no telemetry, no
  server of ours holding anyone's keys or positions.
- Broker OAuth / "connect your brokerage" flows via aggregators (Plaid,
  SnapTrade, …). Those need a hosted token service and a vendor relationship —
  a different product with different security obligations. Holdings arrive by
  CSV or the read-only Robinhood pull.

Nothing here changes the core contract: **no automated trading, no order
placement, no money movement** without a deliberate, documented decision.
