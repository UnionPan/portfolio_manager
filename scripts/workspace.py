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
        try:
            link.symlink_to(target, target_is_directory=True)
        except FileExistsError:
            # Lost a concurrent create race (honcho starts both servers at once).
            # Fine as long as the winner pointed at the same target.
            if link.resolve() != target:
                raise
    return workspace
