"""Tests for the scoped Jupyter workspace root (scripts.workspace).

The embedded notebook + Open Lab serve their file browser from a `workspace/`
dir that symlinks only `data/` and `notebooks/`, so secrets and source stay
hidden. These tests assert the symlink wiring and that Jupyter's contents
manager sees exactly those two folders through the links.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "workspace", Path(__file__).parent.parent / "scripts" / "workspace.py"
)
workspace = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(workspace)


def _fake_project(root: Path) -> Path:
    (root / "data" / "positions").mkdir(parents=True)
    (root / "data" / "positions" / "positions.csv.example").write_text("ticker,shares\n")
    (root / "notebooks").mkdir()
    (root / "notebooks" / "scratch.ipynb").write_text("{}")
    (root / "core").mkdir()  # must NOT be exposed
    (root / ".env").write_text("SECRET=x")  # must NOT be exposed
    return root


def test_creates_symlinks(tmp_path: Path) -> None:
    proj = _fake_project(tmp_path)
    ws = workspace.ensure_workspace(proj)
    assert ws == proj / "workspace"
    assert (ws / "data").is_symlink()
    assert (ws / "notebooks").is_symlink()
    assert (ws / "data").resolve() == (proj / "data").resolve()


def test_idempotent(tmp_path: Path) -> None:
    proj = _fake_project(tmp_path)
    workspace.ensure_workspace(proj)
    ws = workspace.ensure_workspace(proj)  # second call must not raise
    assert (ws / "notebooks").resolve() == (proj / "notebooks").resolve()


def test_recreates_broken_symlink(tmp_path: Path) -> None:
    proj = _fake_project(tmp_path)
    ws = workspace.ensure_workspace(proj)
    (ws / "data").unlink()
    (ws / "data").symlink_to(proj / "core")  # wrong target
    workspace.ensure_workspace(proj)  # should fix it
    assert (ws / "data").resolve() == (proj / "data").resolve()


def test_contents_manager_sees_only_data_and_notebooks(tmp_path: Path) -> None:
    proj = _fake_project(tmp_path)
    ws = workspace.ensure_workspace(proj)
    from jupyter_server.services.contents.filemanager import FileContentsManager

    cm = FileContentsManager(root_dir=str(ws))
    names = {c["name"] for c in cm.get("", content=True)["content"]}
    assert names == {"data", "notebooks"}
    # readable through the symlink
    listing = cm.get("data/positions", content=True)
    assert "positions.csv.example" in {c["name"] for c in listing["content"]}


def test_jupyter_server_command_uses_workspace_root(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_jupyter_server", Path(__file__).parent.parent / "scripts" / "run_jupyter_server.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.build_command(tmp_path / "workspace")
    joined = " ".join(cmd)
    assert f"--ServerApp.root_dir={tmp_path / 'workspace'}" in joined
    assert "server" in cmd  # still launches `jupyter server`


def test_lab_command_uses_workspace_and_disables_auth(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_lab", Path(__file__).parent.parent / "scripts" / "run_lab.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.build_command(tmp_path / "workspace")
    assert str(tmp_path / "workspace") in " ".join(cmd)
    # Auth is disabled by default (empty token) so the cross-origin iframe works.
    assert "--IdentityProvider.token=" in cmd


def test_refuses_to_clobber_real_dir(tmp_path: Path) -> None:
    proj = _fake_project(tmp_path)
    ws = proj / "workspace"
    ws.mkdir()
    (ws / "data").mkdir()  # a real dir where a symlink should go
    with pytest.raises(RuntimeError, match="refusing to clobber"):
        workspace.ensure_workspace(proj)


def test_lab_command_allows_dashboard_to_iframe(tmp_path: Path) -> None:
    # The console embeds Lab in an iframe, so Lab must permit framing from the
    # dashboard origin (CSP frame-ancestors) and relax XSRF for the frame.
    spec = importlib.util.spec_from_file_location(
        "run_lab", Path(__file__).parent.parent / "scripts" / "run_lab.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    joined = " ".join(mod.build_command(tmp_path / "workspace"))
    assert "frame-ancestors" in joined
    assert "http://localhost:5173" in joined
    assert "--ServerApp.disable_check_xsrf=True" in joined
