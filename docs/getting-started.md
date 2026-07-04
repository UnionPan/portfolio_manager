# Getting Started

This guide takes you from a fresh clone to a running dashboard in a few minutes.
It is a **local, single-user** app: everything runs on your machine, and you
bring your own API keys and holdings.

## 1. Prerequisites

| Requirement | Why | Notes |
|-------------|-----|-------|
| **Python 3.11+** | the library, agents, and API | 3.11, 3.12, or 3.13 |
| **[uv](https://docs.astral.sh/uv/)** (recommended) | fast, reproducible installs | falls back to `python -m venv` + `pip` |
| **Node.js 18+ / npm** | the React dashboard UI | only needed for the web UI |
| At least one **model API key** | the research & rebalance agents | Anthropic, OpenAI, or Gemini |

Everything except a model key is optional — the app degrades gracefully and
`portfolio-manager doctor` tells you exactly what each missing key costs you.

## 2. Install

One command does the whole thing (Python env, package + CLI, `.env`, data
directories, and frontend dependencies):

```bash
git clone <your-fork-url> portfolio_manager
cd portfolio_manager
./setup.sh
```

Prefer to do it by hand? That's equivalent to:

```bash
uv sync --extra dev          # or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
portfolio-manager setup      # creates .env, data dirs, and runs npm install
```

`setup.sh` is idempotent — safe to re-run any time.

## 3. Configure

`setup` created a `.env` from `.env.example`. Open it and add your keys — at
minimum one model provider:

```bash
ANTHROPIC_API_KEY=sk-ant-...     # or OPENAI_API_KEY / GEMINI_API_KEY
FRED_API_KEY=...                 # optional: macro data
ALPHA_VANTAGE_API_KEY=...        # optional: news & sentiment
```

See [configuration.md](configuration.md) for every variable and the feature it
unlocks.

Then confirm your setup:

```bash
portfolio-manager doctor
```

```
Capabilities (which keys unlock which features):
  [x] Price & returns data (yfinance) - no key required
  [x] Research & rebalance agents - anthropic
  [x] Macro data (FRED) - key set
  ...
Environment:
  [x] .env file present - found
  [x] Node.js available - .../node
  [x] Frontend deps installed - app/frontend/node_modules present
```

## 4. Add your holdings

The pipeline reads `data/positions/positions.csv`. Either edit it by hand, or —
if you use Robinhood — sync it read-only (see
[Connecting to Robinhood](configuration.md#connecting-to-robinhood-optional)).
You can also start with the sample tickers and swap in your own later.

## 5. Launch

```bash
portfolio-manager start
```

This runs everything from one terminal (Ctrl-C stops all of it):

- **API** → http://127.0.0.1:8000 (`/docs` for the OpenAPI explorer)
- **Web dashboard** → http://localhost:5173
- **Jupyter kernel** (embedded notebook) → :8888
- **JupyterLab workspace** → :8889

Launch a subset with `portfolio-manager start --only api,web`.

Open the dashboard at **http://localhost:5173** and head to
[usage.md](usage.md) for a tour of the tabs and agents.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `portfolio-manager: command not found` | activate the venv (`source .venv/bin/activate`) or call `.venv/bin/portfolio-manager` |
| Agent tabs return **503** | no model API key set — add one to `.env`, then `doctor` to confirm |
| Web UI can't reach the API | make sure `start` is running; the Vite dev server proxies `/api` to :8000 |
| Notebook/console won't load | the Jupyter processes need to be up — use `start` (not `--only api,web`) |
| `npm` errors during setup | install Node.js 18+, then re-run `portfolio-manager setup` |

More detail lives in [configuration.md](configuration.md) and [usage.md](usage.md).
