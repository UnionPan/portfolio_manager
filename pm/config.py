"""Central configuration and capability detection for the local app.

One place that describes the environment the dashboard and agents read from.
`Settings.from_env()` snapshots the relevant variables; `capabilities()` and
`environment_checks()` turn that snapshot into the human-readable status that
`portfolio-manager doctor` prints, so a new user sees at a glance which features
their keys unlock and which setup step is still missing.

This layer is additive. The existing modules still read `os.environ` directly
(and stay independently tested); nothing here changes their behavior. It only
gives the app a single vocabulary for *describing and validating* configuration.
No secret values are ever returned in the human-readable status — only whether a
key is present.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Repo root = parent of the pm/ package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Fallback model when DEFAULT_*_MODEL is unset (matches agents/research.py).
_MODEL_DEFAULT = "anthropic/claude-sonnet-4-6"


def load_env(project_root: Path | None = None) -> bool:
    """Load ``<project_root>/.env`` into ``os.environ`` (idempotent).

    Does not override variables already present in the environment. Returns True
    if the ``.env`` file exists.
    """
    root = project_root or PROJECT_ROOT
    env_path = root / ".env"
    load_dotenv(env_path)
    return env_path.is_file()


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _get(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the configuration relevant to the app."""

    # Data sources
    fred_api_key: str
    alpha_vantage_api_key: str
    newsapi_key: str
    sec_edgar_user_agent: str
    # Model providers
    anthropic_api_key: str
    openai_api_key: str
    gemini_api_key: str
    default_research_model: str
    default_optimizer_model: str
    # Robinhood (read-only sync)
    rh_username: str
    rh_password: str
    # Runtime ports
    api_host: str
    api_port: int
    jupyter_port: int
    lab_port: int

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            fred_api_key=_get("FRED_API_KEY"),
            alpha_vantage_api_key=_get("ALPHA_VANTAGE_API_KEY"),
            newsapi_key=_get("NEWSAPI_KEY"),
            sec_edgar_user_agent=_get("SEC_EDGAR_USER_AGENT"),
            anthropic_api_key=_get("ANTHROPIC_API_KEY"),
            openai_api_key=_get("OPENAI_API_KEY"),
            gemini_api_key=_get("GEMINI_API_KEY"),
            default_research_model=_get("DEFAULT_RESEARCH_MODEL", _MODEL_DEFAULT),
            default_optimizer_model=_get("DEFAULT_OPTIMIZER_MODEL", _MODEL_DEFAULT),
            rh_username=_get("RH_USERNAME"),
            rh_password=_get("RH_PASSWORD"),
            api_host=_get("API_HOST", "127.0.0.1"),
            api_port=_int("API_PORT", 8000),
            jupyter_port=_int("JUPYTER_PORT", 8888),
            lab_port=_int("LAB_PORT", 8889),
        )

    @property
    def model_providers(self) -> tuple[str, ...]:
        """Names of the model providers whose API key is present."""
        present: list[str] = []
        if self.anthropic_api_key:
            present.append("anthropic")
        if self.openai_api_key:
            present.append("openai")
        if self.gemini_api_key:
            present.append("gemini")
        return tuple(present)

    @property
    def has_model_provider(self) -> bool:
        return bool(self.model_providers)


@dataclass(frozen=True)
class Capability:
    """A product feature and whether the current config unlocks it."""

    name: str
    available: bool
    detail: str


def capabilities(settings: Settings) -> list[Capability]:
    """Which features the present keys unlock (no secret values included)."""
    s = settings
    has_rh = bool(s.rh_username and s.rh_password)
    return [
        Capability("Price & returns data (yfinance)", True, "no key required"),
        Capability(
            "Research & rebalance agents",
            s.has_model_provider,
            ", ".join(s.model_providers)
            if s.has_model_provider
            else "set ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY",
        ),
        Capability(
            "Macro data (FRED)",
            bool(s.fred_api_key),
            "key set" if s.fred_api_key else "set FRED_API_KEY",
        ),
        Capability(
            "News & sentiment (Alpha Vantage)",
            bool(s.alpha_vantage_api_key),
            "key set" if s.alpha_vantage_api_key else "set ALPHA_VANTAGE_API_KEY",
        ),
        Capability(
            "SEC filings",
            bool(s.sec_edgar_user_agent),
            "user-agent set" if s.sec_edgar_user_agent else "set SEC_EDGAR_USER_AGENT",
        ),
        Capability(
            "Robinhood position sync (optional)",
            has_rh,
            "credentials set" if has_rh else "set RH_USERNAME and RH_PASSWORD",
        ),
    ]


@dataclass(frozen=True)
class EnvCheck:
    """A prerequisite for running the app and whether it is satisfied."""

    name: str
    ok: bool
    detail: str


def environment_checks(project_root: Path | None = None) -> list[EnvCheck]:
    """Filesystem/toolchain prerequisites for running the dashboard."""
    root = project_root or PROJECT_ROOT
    node = shutil.which("node")
    npm = shutil.which("npm")
    frontend_deps = (root / "app" / "frontend" / "node_modules").is_dir()
    env_file = (root / ".env").is_file()
    positions = (root / "data" / "positions" / "positions.csv").is_file()
    return [
        EnvCheck(
            ".env file present",
            env_file,
            "found" if env_file else "run `portfolio-manager setup` (copies .env.example)",
        ),
        EnvCheck(
            "Node.js available",
            node is not None,
            node or "install Node.js 18+ for the dashboard UI",
        ),
        EnvCheck(
            "npm available",
            npm is not None,
            npm or "install npm (ships with Node.js)",
        ),
        EnvCheck(
            "Frontend deps installed",
            frontend_deps,
            "app/frontend/node_modules present"
            if frontend_deps
            else "run `portfolio-manager setup` (or npm install in app/frontend)",
        ),
        EnvCheck(
            "positions.csv present (optional)",
            positions,
            "found"
            if positions
            else "edit data/positions/positions.csv or sync from Robinhood",
        ),
    ]
