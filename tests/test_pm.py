"""Tests for the pm/ productization layer: configuration snapshot, capability
detection, environment checks, and the CLI commands (setup / doctor / start).

The CLI command functions take injectable ``runner`` / ``out`` / ``project_root``
so they run fully offline — no servers launched, no real project files touched.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from pm import __version__, cli, config, procs

_MODEL_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")


def _clear_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in _MODEL_KEYS:
        monkeypatch.delenv(k, raising=False)


# ---- Settings / capabilities ---------------------------------------- #


def test_settings_from_env_strips_and_detects_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", "  abc  ")  # surrounding whitespace stripped
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s = config.Settings.from_env()
    assert s.fred_api_key == "abc"
    assert s.has_model_provider is True
    assert s.model_providers == ("anthropic",)


def test_settings_no_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    s = config.Settings.from_env()
    assert s.has_model_provider is False
    assert s.model_providers == ()


def test_settings_default_model_and_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEFAULT_RESEARCH_MODEL", raising=False)
    monkeypatch.delenv("API_PORT", raising=False)
    monkeypatch.setenv("JUPYTER_PORT", "not-an-int")  # bad value falls back
    s = config.Settings.from_env()
    assert s.default_research_model.startswith("anthropic/")
    assert s.api_port == 8000
    assert s.jupyter_port == 8888


def test_capabilities_reflect_present_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    for k in ("FRED_API_KEY", "ALPHA_VANTAGE_API_KEY", "RH_USERNAME", "RH_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    caps = {c.name: c for c in config.capabilities(config.Settings.from_env())}
    assert caps["Price & returns data (yfinance)"].available is True
    assert caps["Research & rebalance agents"].available is False
    assert caps["Macro data (FRED)"].available is False

    monkeypatch.setenv("FRED_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "y")
    caps2 = {c.name: c for c in config.capabilities(config.Settings.from_env())}
    assert caps2["Macro data (FRED)"].available is True
    assert caps2["Research & rebalance agents"].available is True


# ---- environment checks --------------------------------------------- #


def test_environment_checks_detect_env_and_frontend(tmp_path: Path) -> None:
    before = {c.name: c for c in config.environment_checks(tmp_path)}
    assert before[".env file present"].ok is False
    assert before["Frontend deps installed"].ok is False

    (tmp_path / ".env").write_text("X=1\n")
    (tmp_path / "app" / "frontend" / "node_modules").mkdir(parents=True)
    after = {c.name: c for c in config.environment_checks(tmp_path)}
    assert after[".env file present"].ok is True
    assert after["Frontend deps installed"].ok is True


# ---- setup ---------------------------------------------------------- #


def test_cmd_setup_creates_env_and_dirs(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("FRED_API_KEY=\n")
    lines: list[str] = []
    code = cli.cmd_setup(tmp_path, frontend=False, out=lines.append)
    assert code == 0
    assert (tmp_path / ".env").read_text() == "FRED_API_KEY=\n"
    for rel in cli._DATA_DIRS:
        assert (tmp_path / rel).is_dir()
    assert any(".env" in ln for ln in lines)


def test_cmd_setup_does_not_clobber_existing_env(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("A=\n")
    (tmp_path / ".env").write_text("A=secret\n")
    cli.cmd_setup(tmp_path, frontend=False, out=lambda *_: None)
    assert (tmp_path / ".env").read_text() == "A=secret\n"


def test_cmd_setup_frontend_invokes_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env.example").write_text("A=\n")
    monkeypatch.setattr(cli.shutil, "which", lambda _name: "/usr/bin/npm")
    calls: list[list[str]] = []
    cli.cmd_setup(
        tmp_path,
        frontend=True,
        runner=lambda cmd: calls.append(cmd) or 0,
        out=lambda *_: None,
    )
    assert calls and calls[0][:2] == ["npm", "--prefix"]


# ---- start ---------------------------------------------------------- #


def test_build_start_command_all() -> None:
    cmd = cli._build_start_command(None)
    assert cmd[1:4] == ["-m", "honcho", "-f"]
    assert cmd[-1] == "start"


def test_build_start_command_subset() -> None:
    cmd = cli._build_start_command(["api", "web"])
    assert cmd[-3:] == ["start", "api", "web"]


def test_cmd_start_invokes_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    seen: dict[str, list[str]] = {}

    def fake_runner(cmd: list[str]) -> int:
        seen["cmd"] = cmd
        return 0

    code = cli.cmd_start(tmp_path, runner=fake_runner, out=lambda *_: None, check_ports=lambda *a: True)
    assert code == 0
    assert "honcho" in seen["cmd"]


def test_cmd_start_runs_the_servers_with_its_own_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Procfile says `python`; without an activated venv that was miniconda's. The launcher
    puts its own interpreter's folder first on PATH for the servers."""
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("PATH", "/opt/homebrew/Caskroom/miniconda/base/bin:/usr/bin:/bin")
    seen: dict[str, str] = {}

    def fake_runner(cmd: list[str]) -> int:
        seen["path"] = os.environ["PATH"]
        return 0

    cli.cmd_start(tmp_path, runner=fake_runner, out=lambda *_: None, check_ports=lambda *a: True)
    first, *rest = seen["path"].split(os.pathsep)
    assert first == str(Path(sys.executable).parent)
    assert rest == ["/opt/homebrew/Caskroom/miniconda/base/bin", "/usr/bin", "/bin"]
    cli.cmd_start(tmp_path, runner=fake_runner, out=lambda *_: None, check_ports=lambda *a: True)
    assert seen["path"].split(os.pathsep).count(first) == 1                 # not added twice


def test_cmd_start_checks_only_the_selected_servers_ports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("API_PORT", "9000")
    checked: list[dict[str, int]] = []

    def busy(ports: dict[str, int], root: Path, out) -> bool:
        checked.append(ports)
        return False

    ran: list[list[str]] = []
    code = cli.cmd_start(tmp_path, only=("api", "web"), runner=ran.append, out=lambda *_: None, check_ports=busy)
    assert code == 1 and not ran                       # a busy port: nothing is launched
    assert checked == [{"api": 9000, "web": 5173}]


ROOT = Path("/work/portfolio_manager")


def _ports_world(*chain: procs.Process):
    """Fakes for clear_ports: `chain` holds the api port (holder first, then its parents)."""
    stopped: list[list[int]] = []
    return dict(holder_of=lambda port: chain[0] if port == 8000 and chain else None,
                lineage_of=lambda pid: list(chain),
                stop=lambda pids: stopped.append(pids) or True), stopped


def test_clear_ports_stops_what_an_earlier_session_left_behind() -> None:
    fakes, stopped = _ports_world(procs.Process(10, 9, f"{ROOT}/.venv/bin/python -m uvicorn"),
                                  procs.Process(9, 1, "python scripts/run_api.py"))
    lines: list[str] = []
    assert cli.clear_ports({"api": 8000, "web": 5173}, ROOT, lines.append, **fakes)
    assert stopped == [[10, 9]] and "leftover api server" in lines[0]


def test_clear_ports_leaves_a_running_session_alone() -> None:
    fakes, stopped = _ports_world(procs.Process(10, 8, "python scripts/run_api.py"),
                                  procs.Process(8, 7, f"{ROOT}/.venv/bin/python -m honcho -f Procfile start"),
                                  procs.Process(7, 1, "-zsh"))
    lines: list[str] = []
    assert not cli.clear_ports({"api": 8000}, ROOT, lines.append, **fakes)
    assert not stopped and "still running (pid 7)" in lines[0]


def test_clear_ports_never_stops_another_program() -> None:
    fakes, stopped = _ports_world(procs.Process(10, 1, "/usr/bin/python3 -m http.server 8000"))
    lines: list[str] = []
    assert not cli.clear_ports({"api": 8000}, ROOT, lines.append, **fakes)
    assert not stopped and "set API_PORT in .env" in lines[0]


def test_port_holder_and_lineage_read_this_machine() -> None:
    import socket

    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        holder = procs.port_holder(srv.getsockname()[1])
    assert holder is not None and holder.pid == os.getpid()
    assert procs.lineage(os.getpid())[0].pid == os.getpid()


# ---- cli wiring ----------------------------------------------------- #


def test_main_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_main_doctor_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["doctor"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Capabilities" in out
    assert "Environment" in out
