"""Launch full JupyterLab in the project venv for local development.

    python scripts/run_lab.py            # serves on http://127.0.0.1:8889

Because it runs in the same environment, notebooks can `import core`,
`from agents.portfolio import propose`, hit the cached data, etc. This is a
developer utility; the dashboard uses `scripts/run_jupyter_server.py` for its
embedded notebook and intentionally does not expose a full Lab file browser.

Security: this is a local code-execution surface. Never bind it to 0.0.0.0 or
expose it publicly without authentication.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent


def main() -> None:
    port = os.getenv("LAB_PORT", "8889")
    cmd = [
        sys.executable, "-m", "jupyterlab",
        "--notebook-dir", str(_PROJECT_ROOT),
        "--port", port,
        "--ip", "127.0.0.1",
    ]
    print(f"Launching JupyterLab on http://127.0.0.1:{port} (root: {_PROJECT_ROOT})")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
