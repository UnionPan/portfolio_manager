"""``portfolio-manager`` — the command-line entry point for the local app.

    portfolio-manager setup     # one-time: create .env, data dirs, frontend deps
    portfolio-manager doctor    # what's configured and which features it unlocks
    portfolio-manager start     # launch API + Jupyter + Lab + web dashboard
    portfolio-manager --version

`start` runs the Procfile through honcho; `--only api,web` launches a subset.
The command functions take injectable `runner`/`out`/`project_root` so they are
unit-tested offline without launching servers or touching the real tree.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pm import __version__
from pm.config import (
    PROJECT_ROOT,
    Settings,
    capabilities,
    environment_checks,
    load_env,
)

Runner = Callable[[list[str]], int]
Printer = Callable[[str], None]

# Data directories the app expects to exist (created idempotently by `setup`).
_DATA_DIRS = (
    "data/raw",
    "data/cache",
    "data/positions",
    "data/paper",
    "memos",
    "proposals",
)
# Process names in the Procfile, for `start --only`.
_PROCESSES = ("api", "jupyter", "lab", "web")


def _default_runner(cmd: list[str]) -> int:
    """Run a subprocess from the project root, returning its exit code."""
    return subprocess.run(cmd, cwd=PROJECT_ROOT).returncode


def _tick(ok: bool) -> str:
    return "[x]" if ok else "[ ]"


def cmd_doctor(project_root: Path = PROJECT_ROOT, out: Printer = print) -> int:
    """Print configured capabilities and environment checks."""
    load_env(project_root)
    settings = Settings.from_env()
    out(f"portfolio-manager {__version__}\n")
    out("Capabilities (which keys unlock which features):")
    for c in capabilities(settings):
        out(f"  {_tick(c.available)} {c.name} - {c.detail}")
    out("\nEnvironment:")
    for e in environment_checks(project_root):
        out(f"  {_tick(e.ok)} {e.name} - {e.detail}")
    if not settings.has_model_provider:
        out("\nNote: the research and rebalance agents need a model API key to run.")
    return 0


def cmd_setup(
    project_root: Path = PROJECT_ROOT,
    *,
    frontend: bool = True,
    runner: Runner = _default_runner,
    out: Printer = print,
) -> int:
    """Idempotent first-run setup: .env, data directories, frontend deps."""
    # 1. .env from the template (never clobber an existing one)
    env_path = project_root / ".env"
    example = project_root / ".env.example"
    if env_path.exists():
        out(f"[x] .env already exists ({env_path})")
    elif example.exists():
        env_path.write_text(example.read_text())
        out("[x] created .env from .env.example - edit it to add your API keys")
    else:
        out("[ ] .env.example not found; cannot create .env")

    # 2. data directories
    for rel in _DATA_DIRS:
        (project_root / rel).mkdir(parents=True, exist_ok=True)
    out(f"[x] ensured data directories: {', '.join(_DATA_DIRS)}")

    # 3. frontend dependencies
    if frontend:
        if shutil.which("npm"):
            out("Installing frontend dependencies (npm install)...")
            code = runner(["npm", "--prefix", "app/frontend", "install"])
            out("[x] frontend deps installed" if code == 0 else f"[ ] npm install failed (exit {code})")
        else:
            out("-  npm not found; skipping frontend deps (install Node.js, then re-run setup)")

    out("\nNext: edit .env with your keys, then run `portfolio-manager start`.")
    return 0


def _build_start_command(only: Sequence[str] | None) -> list[str]:
    """Argv that launches the Procfile through honcho (optionally a subset)."""
    cmd = [sys.executable, "-m", "honcho", "-f", "Procfile", "start"]
    if only:
        cmd.extend(only)
    return cmd


def cmd_start(
    project_root: Path = PROJECT_ROOT,
    *,
    only: Sequence[str] | None = None,
    runner: Runner = _default_runner,
    out: Printer = print,
) -> int:
    """Launch the dashboard processes (blocks until Ctrl-C)."""
    load_env(project_root)
    settings = Settings.from_env()
    if not settings.has_model_provider:
        out(
            "Warning: no model API key set - agent tabs will return 503. "
            "Run `portfolio-manager doctor` for details.\n"
        )
    return runner(_build_start_command(only))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="portfolio-manager",
        description="Local agentic portfolio dashboard - setup, doctor, and launch.",
    )
    p.add_argument(
        "--version", action="version", version=f"portfolio-manager {__version__}"
    )
    sub = p.add_subparsers(dest="command")
    sub.add_parser("doctor", help="show configured capabilities and environment checks")
    sp = sub.add_parser("setup", help="one-time: create .env, data dirs, install frontend deps")
    sp.add_argument("--no-frontend", action="store_true", help="skip npm install")
    ss = sub.add_parser("start", help="launch the dashboard (API + Jupyter + Lab + web)")
    ss.add_argument("--only", help="comma-separated subset of: " + ", ".join(_PROCESSES))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor()
    if args.command == "setup":
        return cmd_setup(frontend=not args.no_frontend)
    if args.command == "start":
        only = tuple(x.strip() for x in args.only.split(",")) if args.only else None
        return cmd_start(only=only)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
