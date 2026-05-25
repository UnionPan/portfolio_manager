"""FastAPI backend for the portfolio dashboard.

Thin JSON API over the existing `core` + `agents` layers: data endpoints reuse
the portfolio toolbox functions (which already return clean dicts), and the
agent endpoints drive the research / portfolio agents. Every response is a plain
JSON DTO, so a static-export script for a server-less demo is a trivial add-on.
"""

from app.backend.main import create_app

__all__ = ["create_app"]
