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

sys.path.insert(0, str(Path(__file__).parent))
from workspace import ensure_workspace  # sibling module in scripts/

_PROJECT_ROOT = Path(__file__).parent.parent

PORT = os.getenv("LAB_PORT", "8889")
# Auth is DISABLED by default (empty token). The dashboard embeds Lab in a
# cross-origin iframe, and browsers block the third-party auth cookie Lab would
# set from a `?token=` login — so a token just yields a login prompt inside the
# frame. Lab is bound to 127.0.0.1 (local only), so this matches the prior
# hardcoded-token's real security (none). Set LAB_TOKEN to re-enable auth; then
# also set VITE_LAB_URL so the console/Open-Lab URLs carry the matching token.
TOKEN = os.getenv("LAB_TOKEN", "")
# Origins allowed to embed Lab in an <iframe> (the Vite dev dashboard). The
# dashboard's console tab frames Lab, so its origin must be a CSP frame-ancestor.
FRAME_ANCESTORS = os.getenv(
    "LAB_FRAME_ANCESTORS", "http://localhost:5173 http://127.0.0.1:5173"
)


def build_command(workspace: Path) -> list[str]:
    """Build the argv for JupyterLab, rooted at `workspace`.

    Sets a `frame-ancestors` CSP so the dashboard can embed Lab in an iframe,
    relaxes XSRF, and (by default) disables token auth — all because a
    cross-origin iframe cannot carry Lab's auth/XSRF cookies over http.
    Localhost dev only.
    """
    csp = f"frame-ancestors 'self' {FRAME_ANCESTORS}"
    tornado_settings = '{"headers": {"Content-Security-Policy": "' + csp + '"}}'
    return [
        sys.executable, "-m", "jupyterlab",
        "--notebook-dir", str(workspace),
        "--port", PORT,
        "--ip", "127.0.0.1",
        f"--IdentityProvider.token={TOKEN}",
        f"--ServerApp.tornado_settings={tornado_settings}",
        "--ServerApp.disable_check_xsrf=True",
        "--no-browser",
    ]


def main() -> None:
    workspace = ensure_workspace(_PROJECT_ROOT)
    url = f"http://127.0.0.1:{PORT}/lab" + (f"?token={TOKEN}" if TOKEN else "")
    auth = "token auth ON" if TOKEN else "auth DISABLED (localhost only)"
    print(f"Launching JupyterLab on {url} ({auth}, root: {workspace})")
    subprocess.run(build_command(workspace), check=True, cwd=_PROJECT_ROOT)


if __name__ == "__main__":
    main()
