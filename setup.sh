#!/usr/bin/env bash
# One-command setup for the local portfolio-manager app.
#
#   ./setup.sh
#
# Creates the Python environment, installs the package (with the CLI), then runs
# `portfolio-manager setup` to create .env, data directories, and frontend deps.
# Idempotent — safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Installing Python environment and dependencies"
if command -v uv >/dev/null 2>&1; then
  uv sync --extra dev --extra pipeline --extra ml
  PM=".venv/bin/portfolio-manager"
else
  echo "    uv not found; falling back to python venv + pip"
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[dev,pipeline,ml]"
  PM=".venv/bin/portfolio-manager"
fi

echo "==> Running app setup (.env, data dirs, frontend deps)"
"$PM" setup

echo
echo "==> Setup complete. Next steps:"
echo "    1. Edit .env and add at least one model API key (ANTHROPIC/OPENAI/GEMINI)."
echo "    2. Check configuration:  $PM doctor"
echo "    3. Launch the dashboard: $PM start"
