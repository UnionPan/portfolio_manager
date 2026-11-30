# Configuration

All configuration lives in a single `.env` file at the project root (created by
`portfolio-manager setup` from `.env.example`). Nothing is committed — `.env` is
gitignored. Run `portfolio-manager doctor` any time to see what your current
configuration unlocks.

## How config is read

- `pm/config.py` is the single description of the environment. `Settings.from_env()`
  snapshots the variables below; `capabilities()` and `environment_checks()` power
  the `doctor` command.
- The library modules (`core/`, `agents/`) read the same variables directly via
  `os.getenv`, so a value in `.env` is visible everywhere after `load_dotenv`.
- `doctor` reports only **presence** of a key, never its value.

## Variables

### Model providers — needed for the agents

At least one is required to run the research or rebalance agents.

| Variable | Unlocks | Where to get it |
|----------|---------|-----------------|
| `ANTHROPIC_API_KEY` | agents via Anthropic models | https://console.anthropic.com |
| `OPENAI_API_KEY` | agents via OpenAI models | https://platform.openai.com |
| `GEMINI_API_KEY` | agents via Gemini models | https://aistudio.google.com |
| `DEFAULT_RESEARCH_MODEL` | model the research agent uses | LiteLLM name, e.g. `anthropic/claude-sonnet-4-6` |
| `DEFAULT_OPTIMIZER_MODEL` | model the rebalance agent uses | LiteLLM name |

Models are addressed through [LiteLLM](https://docs.litellm.ai/) names
(`provider/model`), so you can point at whichever provider you have a key for.

### Data sources — all optional, all free tiers

| Variable | Unlocks | Notes |
|----------|---------|-------|
| `FRED_API_KEY` | macro data (rates, CPI, VIX) | https://fred.stlouisfed.org/docs/api/api_key.html |
| `ALPHA_VANTAGE_API_KEY` | news headlines + per-ticker sentiment | free tier: 25 calls/day |
| `NEWSAPI_KEY` | alternate news source | https://newsapi.org |
| `SEC_EDGAR_USER_AGENT` | SEC filings (10-K/10-Q/8-K) | EDGAR requires a `name (email)` UA string |

Price and returns data (yfinance) needs **no key** and is always available.

### Robinhood — optional, read-only

Used only to populate `data/positions/positions.csv`. See below.

| Variable | Purpose |
|----------|---------|
| `RH_USERNAME`, `RH_PASSWORD` | account login for read-only holdings sync |
| `RH_MFA_TOTP_SEED` | optional base32 TOTP seed for zero-prompt refreshes |
| `RH_PICKLE_LABEL` | optional label to keep separate cached sessions |
| `PM_POSITIONS_AUTO_SYNC` | `1` = the dashboard re-pulls positions from Robinhood when they are older than `PM_POSITIONS_SYNC_HOURS` (default 5) |

### Cloud data lake — optional

Only needed if you deploy the market-data pipeline ([data-pipeline.md](data-pipeline.md)).
`core.store` normally reads these from the deployed stack's outputs, so all of them are optional.

| Variable | Default | Purpose |
|----------|---------|---------|
| `AWS_PROFILE` | your default profile | which AWS credentials `core.store` uses |
| `PM_LAKE_BUCKET` | stack output | S3 bucket of the lake |
| `PM_LAKE_DATABASE` | `pm_lake` | Glue database Athena queries |
| `PM_LAKE_WORKGROUP` | `pm` | Athena workgroup (1 GB scan cap) |
| `PM_LAKE_DIR` | `data/lake` | local Parquet mirror for DuckDB |

The pipeline's own secrets (the Robinhood session and the FRED key) live in SSM Parameter Store, not in `.env`: see `scripts/pipeline_setup.py`.

### Runtime ports — optional

| Variable | Default | Process |
|----------|---------|---------|
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI backend |
| `JUPYTER_PORT` | `8888` | embedded notebook kernel |
| `LAB_PORT` | `8889` | JupyterLab workspace |

## Connecting to Robinhood (optional)

Robinhood has no first-party retail API. The app uses the unofficial
`robin_stocks` library, wrapped in `core/broker.py` with a **read-only
contract**: only account-state and market-data getters are exposed; order and
money-movement functions are never imported into the wrapper's public surface — a
unit test fails if a method named like `order_*`, `place_*`, `deposit_*`,
`withdraw_*`, or `cancel_*` ever appears on the client.

To pull your real positions into `data/positions/positions.csv`:

```bash
# .env needs RH_USERNAME + RH_PASSWORD
python scripts/refresh_positions.py            # interactive MFA prompt
python scripts/refresh_positions.py --dry-run  # print holdings, don't write
python scripts/refresh_positions.py --backup   # save the old csv to .bak first
```

The first run prompts for the 6-digit MFA code, then caches the token to
`~/.tokens/robinhood.pickle` (it has lasted about a week). Set `RH_MFA_TOTP_SEED` for zero-prompt
(scheduled) refreshes via `pyotp`. The CSV remains the source of truth — you can
equally edit it by hand or import a Robinhood account-statement export.

Short positions: Robinhood reports no average price for a short, so the export rebuilds it from the
filled-order history, matching covers to the oldest lots first as Robinhood does. If the orders don't
account for every share (a transfer, a split), the cost basis stays blank and the P&L shows as -.

Open options go to `options.csv` next to `positions.csv`, one row per contract, with Robinhood's mark and delta and the stock's price at that moment.
Between refreshes a contract is priced through its delta, so its value follows the stock; time decay and the change in delta wait for the next refresh.
Wherever the dashboard uses weights (Long and Short, the risk, the frontier, the Optimizer), an option counts as the stock it moves like, delta × shares × price, and the rest of its value stays with the cash.

**From the dashboard.** Once that token exists, the Overview's *Refresh* button pulls the account
into `positions.csv` (the previous file is kept as `positions.csv.bak`), and every tab reloads.
With `PM_POSITIONS_AUTO_SYNC=1` the backend also does it on its own when the last sync is older than
`PM_POSITIONS_SYNC_HOURS` (default 5). The backend only reuses the saved token and never waits on an
MFA prompt: when the token expires, the Account card says so, and one terminal run of
`refresh_positions.py` renews it.

## Security notes

- `.env`, `data/positions/positions.csv` and `options.csv`, caches, and generated memos/proposals
  are all gitignored. No secret is tracked.
- The Jupyter kernel and Lab are local code-execution surfaces bound to
  `127.0.0.1`. Never bind them to a public interface. See `scripts/run_lab.py`
  for the (localhost-only) auth trade-offs the embedded console makes.
- The app never places orders or moves money. See [usage.md](usage.md#safety).
