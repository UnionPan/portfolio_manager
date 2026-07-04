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

sys.path.insert(0, str(Path(__file__).parent))
from workspace import ensure_workspace  # sibling module in scripts/

_PROJECT_ROOT = Path(__file__).parent.parent

PORT = os.getenv("JUPYTER_PORT", "8888")
TOKEN = os.getenv("VITE_JUPYTER_TOKEN", "portfolio-dev-token")
ORIGIN = os.getenv("JUPYTER_ALLOW_ORIGIN")
ORIGIN_PAT = os.getenv("JUPYTER_ALLOW_ORIGIN_PAT", r"http://(localhost|127\.0\.0\.1):5173")


def build_command(workspace: Path) -> list[str]:
    """Build the argv for the embedded Jupyter server, rooted at `workspace`."""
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
