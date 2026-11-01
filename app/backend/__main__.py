"""Run the dashboard API: `python -m app.backend` (defaults to :8000)."""

from __future__ import annotations

import os

import uvicorn

from agents import tracing
from app.backend.main import create_app

tracing.setup()
app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=int(os.getenv("API_PORT", "8000")),
    )
