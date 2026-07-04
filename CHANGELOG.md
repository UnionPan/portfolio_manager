# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version is single-sourced from `pm/__init__.py` (`__version__`) and read by the
build backend and the `portfolio-manager --version` command.

## [Unreleased]

_Nothing yet._

## [0.1.0] - 2026-07-04

First productized release: the quant library, agents, and dashboard are now an
installable local app with a single command-line entry point.

### Added

- **Installable local app.** `pm/` package with a `portfolio-manager` (alias
  `pm`) CLI: `setup` (create `.env`, data dirs, frontend deps), `doctor` (report
  which API keys unlock which features + environment prerequisites), and `start`
  (launch API + Jupyter + Lab + web via the Procfile). One-command `setup.sh`.
- **Central configuration** (`pm/config.py`): a single `Settings` snapshot of the
  environment plus capability/environment detection, surfacing key *presence*
  without ever printing secret values.
- **Quant core.** Risk analytics; Markowitz optimizer with Ledoit-Wolf, James-
  Stein, and resampled (Michaud) frontier; Black-Litterman; online portfolio
  selection (CRP, EG, Universal Portfolio, ONS, PAMR, OLMAR, Anticor) with a
  strategy registry; walk-forward backtester; paper-trading ledger; market-signal
  technical indicators.
- **Agents.** Provider-portable tool-use loop; research agent (fundamentals,
  news, filings, market signals, macro → memo) with a 20-query eval set;
  portfolio agent that emits rebalance *proposals* (never orders).
- **Dashboard.** FastAPI backend + React/TypeScript frontend (holdings, risk,
  frontier, research/rebalance, embedded JupyterLab workspace).
- **Docs.** Getting-started, configuration, and usage guides; agent architecture
  and forward roadmap; onboarding-oriented README.

### Changed

- Version bumped `0.0.1` → `0.1.0`; project version is now dynamic (hatch reads
  `pm/__init__.py`).
- `honcho` promoted from a dev dependency to a runtime dependency (the launcher).
- README rewritten as a product document; the phase-by-phase build log moved to
  `docs/roadmap.md`.

### Fixed

- `ruff check .` now excludes research notebooks/checkpoints, so linting gates the
  shipped code rather than exploratory artifacts.
- Stopped tracking `app/frontend/tsconfig.tsbuildinfo` (build cache).

### Security

- No automated trading, order placement, or money movement anywhere in the app.
  The Robinhood wrapper is read-only by contract (enforced by a test); the agents
  emit proposals a human executes manually.

[Unreleased]: https://github.com/union/portfolio_manager/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/union/portfolio_manager/releases/tag/v0.1.0
