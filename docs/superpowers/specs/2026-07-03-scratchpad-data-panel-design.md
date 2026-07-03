# Scratchpad data panel + seamless Open Lab — design

**Date:** 2026-07-03
**Status:** approved (design, revised)

## Problem

The dashboard's embedded scratchpad (`app/frontend/src/components/NotebookTab.tsx`)
mounts a single fixed notebook (`path="notebooks/scratch.ipynb"`) with **no file
or folder browser**. Users cannot see the data they have locally
(`data/cache/*`, `data/positions/*`, other notebooks) from inside the dashboard,
so they can't tell what paths to load in a cell. Separately, the header's
**Open Lab** link points at JupyterLab on `:8889`, which was not being launched
and, once launched, lands on a token login page.

## Goals

1. Give users a **read-only file/folder panel** in the scratchpad to *see* what
   local data and notebooks exist and copy a path to use in a cell.
2. Do all **file management** (new / rename / delete / upload / download) in
   **Open Lab**, which has the real JupyterLab browser — not in the embedded panel.
3. Scope both surfaces to **`data/` + `notebooks/` only** — never expose `.env`,
   `core/`, `agents/`, `.git`, etc.
4. Make **Open Lab** open straight into a working Lab (no login page).

## Non-goals

- No file management inside the embedded panel (deliberately deferred to Lab).
- No "open file into the embedded `<Notebook>`" wiring — datalayer's `FileBrowser`
  exposes no open/selection signal, and this was dropped by decision.
- No remote/multi-user access; everything is localhost-only dev tooling.
- No new auth model — reuse the existing fixed localhost dev token pattern.

## Key facts (verified)

- The project is installed **editable** (`_editable_impl_portfolio_manager.pth`),
  so `import core` / `import agents` work **regardless of the Jupyter content
  root / cwd**. Scoping the file root does not break kernels.
- Jupyter's `FileContentsManager` **serves a symlinked workspace root**: a root
  containing `data -> ../data` and `notebooks -> ../notebooks` lists exactly
  `{data, notebooks}` and reads/writes through the symlinks (verified against
  `jupyter_server` 2.18.2).
- `@datalayer/jupyter-react`'s **`FileBrowser`** (importable from the package
  main entry: `import { FileBrowser } from "@datalayer/jupyter-react"`) is a
  **display-only** `@primer/react` TreeView. Its only prop is
  `serviceManager: ServiceManager.IManager` — the same object `NotebookTab`
  already gets from `useJupyter()`. It eagerly loads the full tree on mount and
  emits **no** open/selection/management events. This is exactly the read-only
  browse surface we want; management lives in Lab.

## Architecture

Three independent pieces, each testable on its own.

### 1. Scoped workspace root (backend)

New module **`scripts/workspace.py`**:
- `ensure_workspace(project_root: Path) -> Path` — creates `<root>/workspace/`
  (if missing) and ensures `workspace/data -> ../data` and
  `workspace/notebooks -> ../notebooks` exist and point at the right targets
  (recreate if broken/stale). Returns the workspace path. Idempotent. Pure
  filesystem, no Jupyter import — trivially unit-testable.

Wire it into the two launchers:
- `scripts/run_jupyter_server.py` — call `ensure_workspace(...)`, set
  `--ServerApp.root_dir=<workspace>` (was project root). Kernel cwd becomes the
  workspace, so `pd.read_parquet("data/cache/prices/...")` resolves through the
  symlink; `import core` still works (editable install).
- `scripts/run_lab.py` — call `ensure_workspace(...)`, set
  `--notebook-dir <workspace>` (was project root).

`.gitignore` — add `workspace/`.

Interface: `ensure_workspace(project_root)` → `Path`. Depends only on `pathlib`/`os`.

### 2. Embedded read-only file panel (frontend)

In **`NotebookTab.tsx`**:
- `import { FileBrowser } from "@datalayer/jupyter-react"`.
- Render a two-pane layout inside `EmbeddedNotebook`: a narrow **left panel**
  with `<FileBrowser serviceManager={serviceManager} />` (scoped to
  `data/` + `notebooks/` by the workspace root), and the existing `<Notebook>` on
  the **right**. The `<Notebook>` continues to open the fixed
  `notebooks/scratch.ipynb`.
- No open/selection wiring and no management UI (the component supports neither).
  Users read the tree to see what exists and type the path into a cell; heavy
  file work happens via **Open Lab**.
- Because `FileBrowser` is a barrel import from the package main entry, add
  `"@datalayer/jupyter-react"` to `optimizeDeps.include` in `vite.config` so it is
  pre-bundled (avoids the late-discovery re-optimize that breaks the dynamic
  import on first open).

Layout: flex row; browser ~240px, notebook fills the rest; existing spinner state
("Connecting to Jupyter kernel…") unchanged. Minimal CSS in
`app/frontend/src/styles.css`.

Interface: `NotebookTab` remains a default-exported, prop-less component; the file
panel is internal. Depends on `useJupyter` (serviceManager) — no new deps.

### 3. Seamless Open Lab

- `scripts/run_lab.py` — add a fixed localhost dev token
  `--IdentityProvider.token=portfolio-dev-token` (overridable via a `LAB_TOKEN`
  env var), root at the workspace.
- Frontend — set `VITE_LAB_URL` default to
  `http://127.0.0.1:8889/lab?token=portfolio-dev-token` (App.tsx already reads
  `VITE_LAB_URL`). The **Open Lab** anchor then opens straight into Lab.

## Data flow

```
run_jupyter_server / run_lab
   └─ ensure_workspace() → workspace/{data→,notebooks→}   (content root)
         │
   Jupyter Server (:8888 embedded, :8889 lab)
         │
         ├─ serviceManager ──▶ FileBrowser (read-only tree of data/ + notebooks/)
         └─ kernel (cwd=workspace, editable install) ◀── Notebook(scratch.ipynb)

   Open Lab button ──▶ http://127.0.0.1:8889/lab?token=…  (full management)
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
  scratchpad tab at 1024/1440 to confirm the two-pane layout (tree left, notebook
  right) renders. No brittle DOM assertions; the notebook/kernel path needs a live
  server so heavy E2E is out of scope.

## Files touched

- `scripts/workspace.py` — **new** (`ensure_workspace`)
- `scripts/run_jupyter_server.py` — root_dir → workspace
- `scripts/run_lab.py` — notebook-dir → workspace, fixed dev token
- `app/frontend/src/components/NotebookTab.tsx` — read-only FileBrowser panel
- `app/frontend/vite.config.ts` — add `@datalayer/jupyter-react` to optimizeDeps.include
- `app/frontend/src/styles.css` — two-pane layout
- frontend env / `vite.config` — `VITE_LAB_URL` default with token
- `.gitignore` — `workspace/`
- `tests/test_workspace.py` — **new**
