"""FastAPI app factory for the dashboard backend.

`create_app(...)` wires the data endpoints (holdings / risk) to the
portfolio toolbox functions, the Volatility tab to the vol pipeline's outputs
(app/backend/vol.py), the Options tab to today's chains and the options research
(app/backend/options.py), the Optimizer tab and the frontier to the portfolio engine
(app/backend/engine.py, frontier.py), keeps positions.csv synced from Robinhood
(app/backend/positions_sync.py), serves the generated memos and proposals as files,
and exposes the research / portfolio agents behind POST endpoints. The LLM call
is injected (`completion_fn`) so the agent endpoints are testable offline; if no
completion function is configured and litellm/keys are unavailable, those
endpoints fail gracefully with 503 rather than crashing.

Run it with `python -m app.backend` (see __main__.py) or uvicorn.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.tools.portfolio_tools import _make_tools
from app.backend import engine as engine_tab
from app.backend import options as options_tab
from app.backend import vol
from app.backend.positions_sync import PositionsSync
from app.backend.serving import ModelServer

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_DEFAULT_POSITIONS = _PROJECT_ROOT / "data" / "positions" / "positions.csv"
_DEFAULT_MEMO_DIR = _PROJECT_ROOT / "memos"
_DEFAULT_PROPOSAL_DIR = _PROJECT_ROOT / "proposals"
_MD_NAME = re.compile(r"^[A-Za-z0-9._-]+\.md$")

# Vite dev server + common local ports.
_DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173",
                    "http://localhost:3000", "http://127.0.0.1:3000"]


class AgentQuery(BaseModel):
    query: str


def _list_markdown(directory: Path) -> list[dict[str, Any]]:
    if not directory.exists():
        return []
    items = []
    for p in sorted(directory.glob("*.md"), key=lambda f: f.stat().st_mtime, reverse=True):
        st = p.stat()
        items.append({"name": p.name, "size": st.st_size, "modified": int(st.st_mtime)})
    return items


def _read_markdown(directory: Path, name: str) -> dict[str, Any]:
    if not _MD_NAME.match(name):
        raise HTTPException(status_code=400, detail="invalid file name")
    path = (directory / name).resolve()
    if directory.resolve() not in path.parents or not path.exists():
        raise HTTPException(status_code=404, detail="not found")
    return {"name": name, "content": path.read_text(encoding="utf-8")}


def create_app(
    positions_path: str | Path = _DEFAULT_POSITIONS,
    memo_dir: str | Path = _DEFAULT_MEMO_DIR,
    proposal_dir: str | Path = _DEFAULT_PROPOSAL_DIR,
    completion_fn: Callable[..., Any] | None = None,
    model: str | None = None,
    cors_origins: list[str] | None = None,
    vol_data: vol.VolData | None = None,
    engine_data: engine_tab.EngineData | None = None,
    positions_sync: PositionsSync | None = None,
    options_data: options_tab.OptionsData | None = None,
) -> FastAPI:
    positions_path = Path(positions_path)
    memo_dir = Path(memo_dir)
    proposal_dir = Path(proposal_dir)
    sync = positions_sync or PositionsSync(positions_path)
    tools = _make_tools(positions_path, proposal_dir, live_quotes=sync.live_quotes)

    app = FastAPI(title="Portfolio Manager API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or _DEFAULT_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- Positions: positions.csv, synced from Robinhood (positions_sync.py) -- #

    @app.middleware("http")
    async def fresh_positions(request: Request, call_next: Callable[..., Any]) -> Any:
        if request.url.path.startswith("/api/") and not request.url.path.startswith("/api/positions/"):
            await run_in_threadpool(sync.ensure_fresh)
        return await call_next(request)

    @app.get("/api/positions/sync")
    def positions_sync_status() -> dict[str, Any]:
        return sync.status()

    @app.post("/api/positions/sync")
    def positions_sync_now() -> dict[str, Any]:
        status = sync.sync()
        if status["error"]:
            raise HTTPException(status_code=503, detail=status["error"])
        return status

    # ---- Data endpoints (reuse the portfolio tools) ----------------- #

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "positions": str(positions_path)}

    @app.get("/api/holdings")
    def holdings() -> dict[str, Any]:
        return tools["load_portfolio"]()

    @app.get("/api/risk")
    def risk(lookback_days: int = 365) -> dict[str, Any]:
        return tools["risk_summary"](lookback_days=lookback_days)

    # ---- Volatility (forecast vs realized, from BigQuery) ----------- #

    # one model server for every tab: each @champion is loaded once (app/backend/serving.py)
    server = ModelServer() if vol_data is None or engine_data is None else None
    vol_data = vol_data or vol.VolData(vol.ServedSource(server))
    vol.register(app, vol_data, lambda: tools["load_portfolio"]()["weights"])

    # ---- Options (chains scored under the vol forecast, read-only) -- #

    options_tab.register(app, options_data or options_tab.OptionsData(champion=vol.champion_variance(vol_data)))

    # ---- Optimizer (the portfolio engine on the current book) ------- #

    champions = vol.ServedSource(server).forecasts if server is not None else None
    engine_tab.register(app, engine_data or engine_tab.EngineData(champions=lambda m: champions(m.bars)),
                        lambda: tools["load_portfolio"]()["weights"])

    # ---- Memos / proposals ------------------------------------------ #

    @app.get("/api/memos")
    def memos() -> list[dict[str, Any]]:
        return _list_markdown(memo_dir)

    @app.get("/api/memos/{name}")
    def memo(name: str) -> dict[str, Any]:
        return _read_markdown(memo_dir, name)

    @app.get("/api/proposals")
    def proposals() -> list[dict[str, Any]]:
        return _list_markdown(proposal_dir)

    @app.get("/api/proposals/{name}")
    def proposal(name: str) -> dict[str, Any]:
        return _read_markdown(proposal_dir, name)

    # ---- Agent endpoints (live; guarded) ---------------------------- #

    @app.post("/api/research")
    def research(body: AgentQuery) -> dict[str, Any]:
        from agents.research import ResearchAgent

        agent = ResearchAgent(
            model=model, memo_dir=memo_dir,
            **({"completion_fn": completion_fn} if completion_fn else {}),
        )
        return _run_agent(agent, body.query, "memo_path")

    @app.post("/api/rebalance")
    def rebalance(body: AgentQuery) -> dict[str, Any]:
        from agents.portfolio import PortfolioAgent

        agent = PortfolioAgent(
            model=model, positions_path=positions_path, proposal_dir=proposal_dir,
            **({"completion_fn": completion_fn} if completion_fn else {}),
        )
        return _run_agent(agent, body.query, "proposal_path")

    return app


def _run_agent(agent: Any, query: str, path_key: str) -> dict[str, Any]:
    try:
        res = agent.run(query)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"agent unavailable ({type(exc).__name__}): {exc}. "
                   "Check the model API key in .env and that litellm is installed.",
        ) from exc
    path = getattr(res, path_key, None)
    return {
        "answer": res.answer,
        "file": Path(path).name if path else None,
        "tools_used": res.tools_used,
        "steps": res.steps,
    }


__all__ = ["create_app"]
