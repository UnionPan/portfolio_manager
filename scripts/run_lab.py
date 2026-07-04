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
# Overriding LAB_TOKEN also requires setting VITE_LAB_URL so the dashboard's
# "Open Lab" button carries the matching token.
TOKEN = os.getenv("LAB_TOKEN", "portfolio-dev-token")


def build_command(workspace: Path) -> list[str]:
    """Build the argv for JupyterLab, rooted at `workspace` with a dev token."""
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
