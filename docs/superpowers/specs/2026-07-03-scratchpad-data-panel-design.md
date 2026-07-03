# Scratchpad data panel + seamless Open Lab — design

**Date:** 2026-07-03
**Status:** approved (design)

## Problem

The dashboard's embedded scratchpad (`app/frontend/src/components/NotebookTab.tsx`)
mounts a single fixed notebook (`path="notebooks/scratch.ipynb"`) with **no file
or folder browser**. Users cannot see or open the data they have locally
(`data/cache/*`, `data/positions/*`, other notebooks) from inside the dashboard.
Separately, the header's **Open Lab** link points at JupyterLab on `:8889`, which
was not being launched and, once launched, lands on a token login page.

## Goals

1. Give users a **file/folder panel** in the scratchpad to browse and use local data.
2. Support **full file management** (new / rename / delete / upload / download).
3. Scope both browsers to **`data/` + `notebooks/` only** — never expose `.env`,
   `core/`, `agents/`, `.git`, etc.
4. Make **Open Lab** open straight into a working Lab (no login page).

## Non-goals

- No remote/multi-user access. Everything is localhost-only dev tooling.
- No change to how kernels or the API work beyond the content root.
- No new auth model — reuse the existing fixed localhost dev token pattern.

## Key facts that make this feasible (verified)

- The project is installed **editable** (`_editable_impl_portfolio_manager.pth`),
  so `import core` / `import agents` work **regardless of the Jupyter content
  root / cwd**. Scoping the file root does not break kernels.
- Jupyter's `FileContentsManager` **serves a symlinked workspace root**: a root
  dir containing `data -> ../data` and `notebooks -> ../notebooks` lists exactly
  `{data, notebooks}` and reads/writes through the symlinks (verified against
  `jupyter_server` 2.18.2). This gives scope + full CRUD with real files.
- `@datalayer/jupyter-react` exports a `FileBrowser` component whose only prop is
  `serviceManager: ServiceManager.IManager` — the same object `NotebookTab`
  already obtains from `useJupyter()`. The browser widget natively provides the
  full-management context menu.

## Architecture

Three independent pieces, each testable on its own.

### 1. Scoped workspace root (backend)

New module **`scripts/workspace.py`**:
- `ensure_workspace(project_root: Path) -> Path` — creates `<root>/workspace/`
  (if missing) and ensures the two symlinks `workspace/data -> ../data` and
  `workspace/notebooks -> ../notebooks` exist and point at the right targets
  (recreate if broken/stale). Returns the workspace path. Idempotent. Pure
  filesystem, no Jupyter import — trivially unit-testable.

Wire it into the two launchers:
- `scripts/run_jupyter_server.py` — call `ensure_workspace(...)`, set
  `--ServerApp.root_dir=<workspace>` (was project root). Kernel cwd becomes the
  workspace, so a cell doing `pd.read_parquet("data/cache/prices/...")` resolves
  through the symlink; `import core` still works (editable install).
- `scripts/run_lab.py` — call `ensure_workspace(...)`, set
  `--notebook-dir <workspace>` (was project root).

`.gitignore` — add `workspace/`.

Interface: `ensure_workspace(project_root)` → `Path`. Depends only on `pathlib`/`os`.

### 2. Embedded file panel (frontend) — approach A1

In **`NotebookTab.tsx`**:
- Import `FileBrowser` from `@datalayer/jupyter-react` (subpath TBD-at-impl:
  confirm whether it re-exports from `./core` or main; the component itself lives
  at `lib/components/filebrowser`).
- Render a two-pane layout inside `EmbeddedNotebook`: a narrow **left panel**
  with `<FileBrowser serviceManager={serviceManager} />`, and the existing
  `<Notebook>` on the **right**.
- **Open-into-scratchpad:** when a notebook is activated in the browser, open it
  in the embedded `Notebook` by driving its `path`. The selected path is held in
  React state (`openPath`, default `notebooks/scratch.ipynb`) and passed to
  `<Notebook path={openPath} ...>`. Wiring the browser's open/selection signal to
  `setOpenPath` is the integration point (mechanism finalized at implementation:
  either the FileBrowser's `defaultRenderer`/open signal or the underlying
  `filebrowser` widget's `model.pathChanged` / double-click command).
- Full management (new / rename / delete / upload / download) comes from the
  FileBrowser widget's own context menu — no extra work.

Layout: flex row; browser ~240px, notebook fills the rest; existing spinner state
("Connecting to Jupyter kernel…") unchanged. Minimal CSS in `app/frontend/src/styles.css`.

Interface: `NotebookTab` remains a default-exported, prop-less component; the file
panel is internal. Depends on `useJupyter` (serviceManager) — no new deps.

### 3. Seamless Open Lab

- `scripts/run_lab.py` — add a fixed localhost dev token
  `--IdentityProvider.token=portfolio-dev-token` (overridable via
  `VITE_JUPYTER_TOKEN` / a `LAB_TOKEN` env var), root at the workspace.
- Frontend — set `VITE_LAB_URL` default to
  `http://127.0.0.1:8889/lab?token=portfolio-dev-token` (App.tsx already reads
  `VITE_LAB_URL`). The **Open Lab** anchor then opens straight into Lab.

## Data flow

```
run_jupyter_server / run_lab
   └─ ensure_workspace() → workspace/{data→,notebooks→}   (content root)
         │
   Jupyter Server (:8888 embedded, :8889 lab)  ── serviceManager ──▶ FileBrowser (A1 panel)
         │                                                              │ open notebook
         └─ kernel (cwd=workspace, editable install) ◀── Notebook(path) ┘
```

## Security

- Localhost bind only (`127.0.0.1`), unchanged.
- Dev tokens only; `run_lab.py` token is localhost-scoped and overridable via env.
- Workspace scoping is **strictly safer than today**: `.env`, `.git`, `.venv`,
  `core/`, `agents/`, `app/` are no longer reachable from either file browser.
- Existing "local code-execution surface — never expose publicly" warnings in the
  launcher docstrings remain accurate and are retained.

## Testing

- **Backend (`tests/test_workspace.py`, new):** `ensure_workspace` creates the two
  symlinks; is idempotent; recreates a broken symlink. Then, via
  `FileContentsManager(root_dir=workspace)`: root lists exactly `{data,
  notebooks}`, a file under `data/positions` is readable through the symlink, and
  `import core` succeeds with cwd set to the workspace. (Logic already prototyped
  and passing manually.)
- **Frontend:** `npm run typecheck` must pass; a Playwright screenshot of the
  scratchpad tab at 1024/1440 to confirm the two-pane layout renders (per web
  testing rules). No brittle DOM assertions; the notebook/kernel path needs a
  live server so heavy E2E is out of scope.

## Files touched

- `scripts/workspace.py` — **new** (`ensure_workspace`)
- `scripts/run_jupyter_server.py` — root_dir → workspace
- `scripts/run_lab.py` — notebook-dir → workspace, fixed dev token
- `app/frontend/src/components/NotebookTab.tsx` — FileBrowser panel + open wiring
- `app/frontend/src/styles.css` — two-pane layout
- frontend env / `vite.config` — `VITE_LAB_URL` default with token
- `.gitignore` — `workspace/`
- `tests/test_workspace.py` — **new**

## Open implementation details (resolved during planning, not blocking design)

- Exact import subpath for `FileBrowser` and the precise open-signal wiring
  (FileBrowser open event vs underlying widget `pathChanged`).
- Whether to persist the last-opened path across tab toggles (nice-to-have).
