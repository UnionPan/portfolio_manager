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
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pm import __version__, procs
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
WEB_PORT = 5173  # app/frontend/vite.config.ts
# What our servers' command lines contain (the Procfile's commands and what they launch).
_OUR_SERVERS = ("scripts/run_api.py", "scripts/run_jupyter_server.py", "scripts/run_lab.py", "app/frontend")
PortCheck = Callable[[dict[str, int], Path, Printer], bool]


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


def _put_own_python_first() -> None:
    """The Procfile's commands say `python`: make that this interpreter, so the servers run in the
    launcher's environment (the venv) whether or not the shell has it activated. Without it they
    got the first `python` on PATH (miniconda's, which has no fastapi)."""
    bin_dir = str(Path(sys.executable).parent)      # not resolved: a venv's bin, not its base Python's
    path = os.environ.get("PATH", "")
    if path.split(os.pathsep)[0] != bin_dir:
        os.environ["PATH"] = os.pathsep.join([bin_dir, path]) if path else bin_dir


def _build_start_command(only: Sequence[str] | None) -> list[str]:
    """Argv that launches the Procfile through honcho (optionally a subset)."""
    cmd = [sys.executable, "-m", "honcho", "-f", "Procfile", "start"]
    if only:
        cmd.extend(only)
    return cmd


def _is_ours(p: procs.Process, project_root: Path) -> bool:
    return str(project_root) in p.command or any(s in p.command for s in _OUR_SERVERS)


def clear_ports(
    ports: dict[str, int],
    project_root: Path,
    out: Printer,
    *,
    holder_of: Callable[[int], procs.Process | None] = procs.port_holder,
    lineage_of: Callable[[int], list[procs.Process]] = procs.lineage,
    stop: Callable[[list[int]], bool] = procs.stop,
) -> bool:
    """Make sure each server's port is free. A server an earlier session left behind (it and
    every parent up to launchd are ours, with no honcho among them) is stopped; a port held by
    a running `start` or by another program is reported instead. True when all are free."""
    for name, port in ports.items():
        holder = holder_of(port)
        if holder is None:
            continue
        chain = lineage_of(holder.pid)
        if any("honcho" in p.command for p in chain):
            out(f"The {name} port {port} belongs to a `portfolio-manager start` that is still running "
                f"(pid {chain[-1].pid}). Stop it first (Ctrl-C in its terminal).\n")
            return False
        if chain and all(_is_ours(p, project_root) for p in chain):
            if not stop([p.pid for p in chain]):
                out(f"Could not stop the leftover {name} server (pid {holder.pid}); stop it by hand.\n")
                return False
            out(f"Stopped a leftover {name} server from an earlier session (pid {holder.pid}).\n")
            continue
        hint = f" or set {name.upper()}_PORT in .env" if name != "web" else ""
        out(f"The {name} port {port} is in use by pid {holder.pid} ({holder.command[:100]}). "
            f"Stop that program{hint}.\n")
        return False
    return True


def cmd_start(
    project_root: Path = PROJECT_ROOT,
    *,
    only: Sequence[str] | None = None,
    runner: Runner = _default_runner,
    out: Printer = print,
    check_ports: PortCheck = clear_ports,
) -> int:
    """Launch the dashboard processes (blocks until Ctrl-C)."""
    load_env(project_root)
    settings = Settings.from_env()
    if not settings.has_model_provider:
        out(
            "Warning: no model API key set - agent tabs will return 503. "
            "Run `portfolio-manager doctor` for details.\n"
        )
    ports = {"api": settings.api_port, "jupyter": settings.jupyter_port, "lab": settings.lab_port, "web": WEB_PORT}
    if not check_ports({k: v for k, v in ports.items() if not only or k in only}, project_root, out):
        return 1
    _put_own_python_first()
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
