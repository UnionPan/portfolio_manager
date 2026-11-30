# Contributing

This is a personal, local-first project, but it's built to be worked on cleanly.
If you're extending it (or reading it as a portfolio piece), here's how it fits
together and how to keep the bar high.

## Setup

```bash
./setup.sh            # env + deps + .env + data dirs + frontend
portfolio-manager doctor
```

Activate the venv (`source .venv/bin/activate`) so `portfolio-manager`, `pytest`,
and `ruff` are on your PATH.

## Project layout

```
core/      pure-Python quant library — no agent code, no UI, fully unit-tested
agents/    LLM tool-use agents (research, portfolio) + tools + evals
app/       dashboard: backend/ (FastAPI) + frontend/ (Vite + React + TS)
pm/        the installable-app layer: config + CLI (portfolio-manager)
scripts/   process launchers + one-shot CLIs
docs/      guides (getting-started, configuration, usage), roadmap, agents
tests/     pytest
```

Design order matters: **quant core first, agents second.** If an agent calls a
`core` function, that function must be unit-tested — agents amplify whatever is
under them, bugs included.

## Development workflow

1. **Tests first (TDD).** Write a failing test, make it pass, refactor.
2. Keep the change focused. Prefer small, cohesive modules (<800 lines).
3. Run the gates locally before committing:

```bash
just check                   # ruff, pytest and the frontend type check, in one go
pytest -q                    # full suite (should stay green)
ruff check .                 # lint (notebooks are excluded by design)
ruff format .                # formatting
mypy core agents pm          # types (optional but encouraged)
```

## Conventions

- **Python:** PEP 8, type annotations on signatures, prefer immutable data
  (frozen dataclasses). Math modules may use conventional uppercase matrix names
  and math unicode — those are covered by targeted `ruff` per-file ignores.
- **Commits:** conventional-commit style — `type: description`
  (`feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`). Keep messages
  plain; do not add AI/tool attribution trailers.
- **Notebooks** are research artifacts, excluded from the lint gate. Keep runnable
  narrative there, not production logic.
- **Dashboard words:** a card shows its numbers and at most one short line. Any longer
  explanation (how to read a chart, how a number was made, its caveats) goes behind a
  "?" mark: `Explained`, or `HelpMark` and `HelpText`, in
  `app/frontend/src/components/Help.tsx`. Short definitions of a column or a figure
  can be a hover `title` instead.

## The hard contract

Non-negotiable, enforced by tests:

- **No automated trading, order placement, or money movement.** The agents emit
  *proposals*; the Robinhood wrapper is read-only (a test fails if an
  order/deposit/withdraw/cancel method appears on the client).
- **Agents never invent numbers.** Every figure in a memo or proposal traces to a
  tool call; the eval set checks this.

## Versioning

Semantic Versioning. The version is single-sourced from `pm/__init__.py`
(`__version__`); the build backend and `portfolio-manager --version` read it.
Record user-visible changes in [CHANGELOG.md](CHANGELOG.md) under `[Unreleased]`,
then move them under a new version heading when you tag a release.

## Adding a capability

- **New data source or metric** → add to `core/`, unit-test it, then expose it as
  a tool in `agents/tools/` if an agent should use it.
- **New config/key** → add it to `.env.example` and to `pm/config.py`
  (`Settings` + `capabilities`) so `doctor` reports it.
- **New agent tool** → register it in the relevant toolbox and describe it in the
  agent's system prompt; add an eval case.
