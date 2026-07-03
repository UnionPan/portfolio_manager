# Scratchpad Data Panel + Seamless Open Lab — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a read-only file/folder panel (scoped to `data/` + `notebooks/`) to the dashboard's embedded scratchpad, and make the header's Open Lab button open a working, correctly-scoped JupyterLab.

**Architecture:** A gitignored `workspace/` directory holds symlinks to `data/` and `notebooks/` and becomes the content root for both Jupyter servers (the embedded kernel server on :8888 and full Lab on :8889). Kernels still import the project via its editable install. The React scratchpad renders datalayer's display-only `FileBrowser` beside the existing `Notebook`; all file management happens in Open Lab.

**Tech Stack:** Python (jupyter_server, ipykernel), React + Vite + TypeScript, `@datalayer/jupyter-react`.

## Global Constraints

- Python 3.11; type annotations on all new function signatures (`ruff` select `E,F,I,N,W,UP,B,SIM,RUF`, line-length 100, ignore E501).
- Servers bind `127.0.0.1` only; dev tokens only; never expose publicly (keep existing security docstrings).
- The embedded panel is **read-only** — no open-into-notebook wiring, no management UI.
- File browsers must expose **only** `data/` and `notebooks/` — never `.env`, `core/`, `agents/`, `.git`.
- Lab dev token value: `portfolio-dev-token` (overridable via `LAB_TOKEN` env var).
- Tests: pytest for backend; `npm run typecheck` must pass for frontend changes.

---

### Task 1: `ensure_workspace` helper + workspace scoping tests

**Files:**
- Create: `scripts/workspace.py`
- Create: `tests/test_workspace.py`
- Modify: `.gitignore` (add `workspace/`)

**Interfaces:**
- Produces: `ensure_workspace(project_root: pathlib.Path) -> pathlib.Path` — creates `<project_root>/workspace/` containing symlinks `data -> <project_root>/data` and `notebooks -> <project_root>/notebooks`, recreating stale/broken links; returns the workspace `Path`. Idempotent.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_workspace.py`:

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_workspace.py -q`
Expected: FAIL/ERROR — `scripts/workspace.py` does not exist yet (module load error).

- [ ] **Step 3: Implement `scripts/workspace.py`**

```python
"""Scoped Jupyter content root for the dashboard's file browsers.

The embedded notebook server (:8888) and full Lab (:8889) both serve their file
browser from a gitignored `workspace/` directory that contains only symlinks to
`data/` and `notebooks/`. That keeps `.env`, `core/`, `agents/`, and `.git` out
of the browsers while kernels still import the project via its editable install.
"""

from __future__ import annotations

from pathlib import Path

# The only two project folders exposed to the file browsers.
_EXPOSED = ("data", "notebooks")


def ensure_workspace(project_root: Path) -> Path:
    """Create <project_root>/workspace with symlinks to data/ and notebooks/.

    Idempotent: existing correct symlinks are left alone; stale or broken ones
    are recreated. Returns the workspace path. Refuses to clobber a real (non
    symlink) file/dir sitting where a link should go.
    """
    project_root = Path(project_root)
    workspace = project_root / "workspace"
    workspace.mkdir(exist_ok=True)
    for name in _EXPOSED:
        link = workspace / name
        target = (project_root / name).resolve()
        if link.is_symlink():
            if link.resolve() == target:
                continue
            link.unlink()
        elif link.exists():
            raise RuntimeError(f"{link} exists and is not a symlink; refusing to clobber")
        link.symlink_to(target, target_is_directory=True)
    return workspace
```

- [ ] **Step 4: Add `workspace/` to `.gitignore`**

Append this line to `.gitignore`:

```
workspace/
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `python -m pytest tests/test_workspace.py -q`
Expected: PASS (4 tests).

- [ ] **Step 6: Lint**

Run: `ruff check scripts/workspace.py tests/test_workspace.py`
Expected: `All checks passed!`

- [ ] **Step 7: Commit**

```bash
git add scripts/workspace.py tests/test_workspace.py .gitignore
git commit -m "feat: scoped Jupyter workspace root (data + notebooks only)"
```

---

### Task 2: Point the embedded Jupyter server at the workspace root

**Files:**
- Modify: `scripts/run_jupyter_server.py`
- Modify: `tests/test_workspace.py` (add command-building test)

**Interfaces:**
- Consumes: `ensure_workspace` (Task 1).
- Produces: `build_command(workspace: pathlib.Path) -> list[str]` in `run_jupyter_server.py` — the argv for `jupyter server`, including `--ServerApp.root_dir=<workspace>`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_workspace.py`:

```python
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
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_workspace.py::test_jupyter_server_command_uses_workspace_root -v`
Expected: FAIL — `build_command` does not exist.

- [ ] **Step 3: Refactor `run_jupyter_server.py`**

Replace the body of `main()` and extract `build_command`. The full new file:

```python
"""Headless Jupyter Server for the dashboard's embedded notebook tab.

    python scripts/run_jupyter_server.py        # serves the kernel API on :8888

This is the kernel backend the React `@datalayer/jupyter-react` Notebook tab
connects to. It serves its file browser from a scoped `workspace/` root (only
`data/` and `notebooks/`); cells still `import core` via the editable install.
It enables CORS for the Vite dev origin and uses a fixed dev token.

Security: this exposes arbitrary code execution in your venv over HTTP. The CORS
origin and disabled XSRF check are scoped to localhost development only — never
run this bound to a public interface. Change the token for anything beyond your
own machine.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from workspace import ensure_workspace  # sibling module in scripts/

_PROJECT_ROOT = Path(__file__).parent.parent

PORT = os.getenv("JUPYTER_PORT", "8888")
TOKEN = os.getenv("VITE_JUPYTER_TOKEN", "portfolio-dev-token")
ORIGIN = os.getenv("JUPYTER_ALLOW_ORIGIN")
ORIGIN_PAT = os.getenv("JUPYTER_ALLOW_ORIGIN_PAT", r"http://(localhost|127\.0\.0\.1):5173")


def build_command(workspace: Path) -> list[str]:
    cors_arg = (
        f"--ServerApp.allow_origin={ORIGIN}"
        if ORIGIN
        else f"--ServerApp.allow_origin_pat={ORIGIN_PAT}"
    )
    return [
        sys.executable, "-m", "jupyter", "server",
        f"--ServerApp.port={PORT}",
        "--ServerApp.port_retries=0",
        f"--IdentityProvider.token={TOKEN}",
        cors_arg,
        "--ServerApp.allow_credentials=True",
        "--ServerApp.disable_check_xsrf=True",
        f"--ServerApp.root_dir={workspace}",
        "--ServerApp.ip=127.0.0.1",
        "--no-browser",
    ]


def main() -> None:
    workspace = ensure_workspace(_PROJECT_ROOT)
    origin_label = ORIGIN if ORIGIN else ORIGIN_PAT
    print(f"Jupyter Server on http://127.0.0.1:{PORT} (token: {TOKEN}, origin: {origin_label})")
    print(f"File browser scoped to workspace: {workspace} (data/, notebooks/)")
    subprocess.run(build_command(workspace), check=True, cwd=_PROJECT_ROOT)


if __name__ == "__main__":
    main()
```

Note: `from workspace import ensure_workspace` works because Python adds the
script's own directory (`scripts/`) to `sys.path[0]` when running
`python scripts/run_jupyter_server.py`. The test loads the module by file path;
if the sibling import fails under the test's loader, add
`sys.path.insert(0, str(Path(__file__).parent))` immediately above the import.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_workspace.py -q`
Expected: PASS (all workspace tests).

- [ ] **Step 5: Lint**

Run: `ruff check scripts/run_jupyter_server.py`
Expected: `All checks passed!`

- [ ] **Step 6: Commit**

```bash
git add scripts/run_jupyter_server.py tests/test_workspace.py
git commit -m "feat: serve embedded Jupyter file browser from scoped workspace root"
```

---

### Task 3: Point Open Lab at the workspace root with a fixed dev token

**Files:**
- Modify: `scripts/run_lab.py`
- Modify: `tests/test_workspace.py` (add lab command test)

**Interfaces:**
- Consumes: `ensure_workspace` (Task 1).
- Produces: `build_command(workspace: pathlib.Path) -> list[str]` in `run_lab.py` — argv for `jupyterlab`, including `--notebook-dir <workspace>` and `--IdentityProvider.token=<token>`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_workspace.py`:

```python
def test_lab_command_uses_workspace_and_token(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_lab", Path(__file__).parent.parent / "scripts" / "run_lab.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.build_command(tmp_path / "workspace")
    joined = " ".join(cmd)
    assert str(tmp_path / "workspace") in joined
    assert "--IdentityProvider.token=portfolio-dev-token" in joined
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_workspace.py::test_lab_command_uses_workspace_and_token -v`
Expected: FAIL — `build_command` does not exist in `run_lab.py`.

- [ ] **Step 3: Refactor `run_lab.py`**

Full new file:

```python
"""Launch full JupyterLab in the project venv for local development.

    python scripts/run_lab.py            # serves on http://127.0.0.1:8889

Runs in the project venv so notebooks can `import core`,
`from agents.portfolio import propose`, hit cached data, etc. Its file browser is
scoped to the `workspace/` root (data/, notebooks/). The dashboard's "Open Lab"
button links here with a fixed localhost dev token so it opens without a prompt.

Security: this is a local code-execution surface. Never bind it to 0.0.0.0 or
expose it publicly without authentication.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from workspace import ensure_workspace  # sibling module in scripts/

_PROJECT_ROOT = Path(__file__).parent.parent

PORT = os.getenv("LAB_PORT", "8889")
TOKEN = os.getenv("LAB_TOKEN", "portfolio-dev-token")


def build_command(workspace: Path) -> list[str]:
    return [
        sys.executable, "-m", "jupyterlab",
        "--notebook-dir", str(workspace),
        "--port", PORT,
        "--ip", "127.0.0.1",
        f"--IdentityProvider.token={TOKEN}",
        "--no-browser",
    ]


def main() -> None:
    workspace = ensure_workspace(_PROJECT_ROOT)
    print(f"Launching JupyterLab on http://127.0.0.1:{PORT}/lab?token={TOKEN} (root: {workspace})")
    subprocess.run(build_command(workspace), check=True, cwd=_PROJECT_ROOT)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_workspace.py -q`
Expected: PASS (all workspace tests).

- [ ] **Step 5: Lint**

Run: `ruff check scripts/run_lab.py`
Expected: `All checks passed!`

- [ ] **Step 6: Commit**

```bash
git add scripts/run_lab.py tests/test_workspace.py
git commit -m "feat: scope Open Lab to workspace root with fixed dev token"
```

---

### Task 4: Point the Open Lab button at the tokened Lab URL

**Files:**
- Modify: `app/frontend/src/App.tsx` (the `LAB_URL` default, ~line 17)

**Interfaces:**
- Consumes: the fixed Lab token from Task 3 (`portfolio-dev-token`).

- [ ] **Step 1: Read the current default**

Run: `grep -n "LAB_URL" app/frontend/src/App.tsx`
Expected: `const LAB_URL = import.meta.env.VITE_LAB_URL ?? "http://127.0.0.1:8889";`

- [ ] **Step 2: Update the default to include /lab and the token**

Change that line to:

```tsx
const LAB_URL =
  import.meta.env.VITE_LAB_URL ?? "http://127.0.0.1:8889/lab?token=portfolio-dev-token";
```

- [ ] **Step 3: Typecheck**

Run: `npm --prefix app/frontend run typecheck`
Expected: no errors.

- [ ] **Step 4: Commit**

```bash
git add app/frontend/src/App.tsx
git commit -m "feat: Open Lab button opens Lab directly via fixed dev token"
```

---

### Task 5: Add the read-only FileBrowser panel to the scratchpad

**Files:**
- Modify: `app/frontend/src/components/NotebookTab.tsx`
- Modify: `app/frontend/vite.config.ts` (add `@datalayer/jupyter-react` to `optimizeDeps.include`)
- Modify: `app/frontend/src/styles.css` (two-pane layout)

**Interfaces:**
- Consumes: `serviceManager` from `useJupyter()` (already present in `NotebookTab`).

- [ ] **Step 1: Pre-bundle the barrel entry in Vite**

In `app/frontend/vite.config.ts`, find `optimizeDeps.include` (currently lists `@datalayer/jupyter-react/core` and `@datalayer/jupyter-react/notebook`) and add the main entry so the `FileBrowser` barrel import is pre-bundled:

```ts
    include: [
      "@datalayer/jupyter-react",
      "@datalayer/jupyter-react/core",
      "@datalayer/jupyter-react/notebook",
```

(keep the remaining existing entries unchanged)

- [ ] **Step 2: Render the FileBrowser beside the Notebook**

In `app/frontend/src/components/NotebookTab.tsx`, add the import and wrap the returned `Notebook` in a two-pane row. Update the top imports:

```tsx
import { JupyterReactTheme, useJupyter } from "@datalayer/jupyter-react/core";
import { Notebook } from "@datalayer/jupyter-react/notebook";
import { FileBrowser } from "@datalayer/jupyter-react";
```

Replace the successful-return block of `EmbeddedNotebook` (the `return (<Notebook ... />)`) with:

```tsx
  return (
    <div className="scratchpad">
      <aside className="scratchpad-files" aria-label="Local data and notebooks">
        <FileBrowser serviceManager={serviceManager} />
      </aside>
      <div className="scratchpad-notebook">
        <Notebook
          id="portfolio-manager-notebook"
          path="notebooks/scratch.ipynb"
          serviceManager={serviceManager}
          kernel={defaultKernel}
          height="680px"
        />
      </div>
    </div>
  );
```

(Keep the existing `kernelIsLoading` spinner branch above it unchanged.)

- [ ] **Step 3: Add the two-pane layout CSS**

Append to `app/frontend/src/styles.css`:

```css
.scratchpad { display: flex; gap: 12px; align-items: stretch; }
.scratchpad-files {
  flex: 0 0 240px;
  max-height: 680px;
  overflow: auto;
  border-right: 1px solid var(--border, #2a2a2a);
  padding-right: 8px;
}
.scratchpad-notebook { flex: 1 1 auto; min-width: 0; }
```

- [ ] **Step 4: Typecheck**

Run: `npm --prefix app/frontend run typecheck`
Expected: no errors. (If the `FileBrowser` type import is not found, confirm the export with `grep -R "FileBrowser" app/frontend/node_modules/@datalayer/jupyter-react/lib/index.d.ts` — main re-exports `./components` → `./filebrowser`.)

- [ ] **Step 5: Manual visual verification**

With the stack running (`honcho start`), open the dashboard, open the Console/scratchpad tab, and confirm: a file tree on the left showing exactly `data/` and `notebooks/` (expandable), the notebook on the right, and no `.env`/`core/` in the tree. Capture a Playwright screenshot at 1024 and 1440 widths.

- [ ] **Step 6: Commit**

```bash
git add app/frontend/src/components/NotebookTab.tsx app/frontend/vite.config.ts app/frontend/src/styles.css
git commit -m "feat: read-only data/notebooks file panel in the scratchpad"
```

---

## Self-Review

**Spec coverage:**
- Goal 1 (read-only panel to see data) → Task 5. ✅
- Goal 2 (management in Open Lab) → Tasks 3–4 (Lab scoped + reachable); panel intentionally has none (Task 5). ✅
- Goal 3 (scope to data + notebooks) → Task 1 (workspace), enforced for embedded (Task 2) and Lab (Task 3); verified by `test_contents_manager_sees_only_data_and_notebooks`. ✅
- Goal 4 (Open Lab opens straight in) → Task 3 (token) + Task 4 (URL). ✅

**Placeholder scan:** No TBD/TODO; every code step shows full code; commands have expected output.

**Type consistency:** `ensure_workspace(project_root: Path) -> Path` defined in Task 1, consumed identically in Tasks 2–3. `build_command(workspace: Path) -> list[str]` defined per-script (Tasks 2, 3); each script's test matches its own signature. `FileBrowser` prop `serviceManager` matches the object from `useJupyter()`.

**Frontend testing note:** the repo has no frontend unit-test harness; per web testing rules, verification is `typecheck` + a manual Playwright screenshot (Task 5, Step 5). The security-critical scoping logic is fully covered by pytest (Task 1).
