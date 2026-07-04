"""portfolio_manager — the installable local-app layer.

`core/` and `agents/` are the library; this package is the product glue that
turns them into a thing you install and run: centralized configuration
(`pm.config`) and the `portfolio-manager` command-line entry point (`pm.cli`)
that sets up, diagnoses, and launches the local dashboard.

`__version__` is the single source of truth for the project version — the build
backend reads it (see `[tool.hatch.version]` in pyproject.toml) and the CLI
reports it via `portfolio-manager --version`.
"""

from __future__ import annotations

__version__ = "0.1.0"
