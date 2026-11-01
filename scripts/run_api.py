"""Run the dashboard API server.

    python scripts/run_api.py            # serves on http://127.0.0.1:8000
    API_PORT=9000 python scripts/run_api.py

The React frontend (app/frontend) talks to this. Docs at /docs.
"""

from __future__ import annotations

import os

import uvicorn

from agents import tracing
from app.backend.main import create_app


def main() -> None:
    tracing.setup()
    app = create_app()
    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=int(os.getenv("API_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
