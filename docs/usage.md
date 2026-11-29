# Using the App

Once `portfolio-manager start` is running, open **http://localhost:5173**. This
guide tours the dashboard, the two agents, and the notebook workspace, then shows
the equivalent programmatic entry points.

## The dashboard

| Tab | What it shows |
|-----|---------------|
| **Tape** (top line) | the account right now: value, today's move, unrealized P&L, leverage, margin or cash, and when it was synced |
| **Overview** | the account (with a *Refresh* button that pulls positions from Robinhood); the efficient frontier of your names from the engine's forecasts, with your account at its real leverage and the capital market line; the next sessions' risk (typical and bad-case moves, market exposure, the names and sectors driving it, earnings in the window); and a sector pie to click through, over the positions table |
| **Volatility** | each horizon's served champion forecast against realized volatility, per ticker, with its training backtest |
| **Options** | any trading-universe ticker at any listed expiry: the move options price, the vol regime, ten stylized strategies filtered by your view (range, big move, up, down) with where each profits, its chance of profit and worst-5% loss under the vol forecast, the shock gate that pauses premium selling, the account's open options, and the research behind it ([docs/options.md](options.md)) |
| **Optimizer** | the portfolio engine's proposal for a spec, explained name by name |
| **Research** | run the research agent on a question; browse and render saved memos |
| **Rebalance** | run the portfolio agent for a proposal; browse and render saved proposals |
| **Notebook / Console** | an embedded JupyterLab workspace scoped to `data/` and `notebooks/`, running in the project venv so `import core` works |

The frontend proxies `/api` to the FastAPI backend, so it is a single origin in
the browser — no CORS setup. The OpenAPI explorer is at
http://127.0.0.1:8000/docs.

## The research agent

Ask a question about a holding or the market; the agent uses read-only tools
(prices, fundamentals, news, filings, market signals, macro) and writes a
markdown memo to `memos/`.

From the **Research** tab, type a question and run it. Programmatically:

```python
from agents.research import research

res = research("What's going on with NVDA this week?")
print(res.answer)        # the memo text
print(res.memo_path)     # memos/<slug>.md
print(res.tools_used)    # full tool-call trace
```

**Contract:** the agent never invents numbers — every figure traces to a tool
call, and this is checked by the eval set (`python -m agents.evals.run_evals`).

## The rebalance agent

Reads your `positions.csv` plus a stated objective and emits a **rebalance
proposal** — a markdown table of weight and dollar deltas for you to execute.

From the **Rebalance** tab, state your objective and run it. Programmatically:

```python
from agents.portfolio import propose

res = propose("Rebalance me to max Sharpe, long-only, cap any name at 25%.")
print(res.answer)          # the proposal
print(res.proposal_path)   # proposals/<slug>.md
```

Its tools cover the quant core: `risk_summary`, `compute_efficient_frontier`,
`optimize_portfolio` (max_sharpe / min_variance / target_vol / target_return),
`propose_rebalance`, `stress_test`, `factor_decomposition`, and `apply_views`
(Black-Litterman — turns your directional views into optimizer tilts).

## The notebook workspace

The **Notebook / Console** tab embeds JupyterLab, scoped to `data/` and
`notebooks/`, running in the project venv. Use it to explore your own data, write
throwaway analysis, or drive the library directly:

```python
from core.data import get_prices
from core.optimizer import PortfolioOptimizer, Constraints
prices = get_prices(["AAPL", "MSFT", "NVDA"], start="2024-01-01")
# ... optimize, backtest, plot ...
```

You can also open the full Lab in its own tab from the dashboard, or run
`portfolio-manager start --only lab`.

## CLI reference

```bash
portfolio-manager setup          # one-time: .env, data dirs, frontend deps
portfolio-manager doctor         # what's configured and what it unlocks
portfolio-manager start          # launch API + Jupyter + Lab + web
portfolio-manager start --only api,web
portfolio-manager --version
```

## Paper trading

Before trusting a strategy with real money, replay proposals against a simulated
account. Paper P&L is computed through the same backtest accounting core, so it is
consistent by construction with the walk-forward backtests:

```python
from core.paper import PaperLedger, evaluate_ledger
from core.data import get_prices

led = PaperLedger(initial_capital=100_000, slippage_bps=5)
led.record("2026-01-02", {"AAPL": 0.5, "MSFT": 0.5})
led.save("data/paper/ledger.json")

prices = get_prices(led.tickers, start="2026-01-01")
print(evaluate_ledger(led, prices).summary())
```

## Safety

This tool is deliberately **analysis-only**:

- **No automated trading, order placement, or money movement** — anywhere.
- The agents produce *proposals*; you execute trades yourself in your brokerage.
- The Robinhood integration is read-only by contract (enforced by a test).

See [configuration.md](configuration.md#security-notes) for the local-execution
security notes on the Jupyter/Lab surfaces.
