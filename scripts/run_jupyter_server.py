"""Headless Jupyter Server for the dashboard's embedded notebook tab.

    python scripts/run_jupyter_server.py        # serves the kernel API on :8888

This is the kernel backend the React `@datalayer/jupyter-react` Notebook tab
connects to. It runs from the project root in the same venv, so cells can
`import core`, `from agents.portfolio import propose`, etc. It enables CORS for
the Vite dev origin and uses a fixed dev token so the browser can attach.

Security: this exposes arbitrary code execution in your venv over HTTP. The
CORS origin and disabled XSRF check are scoped to localhost development only —
never run this bound to a public interface. Change the token for anything
beyond your own machine.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent

PORT = os.getenv("JUPYTER_PORT", "8888")
TOKEN = os.getenv("VITE_JUPYTER_TOKEN", "portfolio-dev-token")
ORIGIN = os.getenv("JUPYTER_ALLOW_ORIGIN")
ORIGIN_PAT = os.getenv("JUPYTER_ALLOW_ORIGIN_PAT", r"http://(localhost|127\.0\.0\.1):5173")


def main() -> None:
    cors_arg = (
        f"--ServerApp.allow_origin={ORIGIN}"
        if ORIGIN
        else f"--ServerApp.allow_origin_pat={ORIGIN_PAT}"
    )
    cmd = [
        sys.executable, "-m", "jupyter", "server",
        f"--ServerApp.port={PORT}",
        "--ServerApp.port_retries=0",
        f"--IdentityProvider.token={TOKEN}",
        cors_arg,
        "--ServerApp.allow_credentials=True",
        # Cross-origin kernel POSTs from the SPA need XSRF relaxed. Localhost dev only.
        "--ServerApp.disable_check_xsrf=True",
        f"--ServerApp.root_dir={_PROJECT_ROOT}",
        "--ServerApp.ip=127.0.0.1",
        "--no-browser",
    ]
    origin_label = ORIGIN if ORIGIN else ORIGIN_PAT
    print(f"Jupyter Server on http://127.0.0.1:{PORT} (token: {TOKEN}, origin: {origin_label})")
    print("Cells run in the project venv — `import core` works.")
    subprocess.run(cmd, check=True, cwd=_PROJECT_ROOT)


if __name__ == "__main__":
    main()
