"""Portfolio agent: reads your book, optimizes, and proposes a rebalance.

Same provider-agnostic tool-use loop as the research agent (`agents.loop`), but
wired to the portfolio toolbox (optimizer / risk / Black-Litterman over the real
`positions.csv`) and a prompt that enforces the read-only, never-trade contract.
The deliverable is a markdown rebalance *proposal* in `proposals/` — target
weights and a trade list the user executes manually.

Testability: the LLM call is injected as `completion_fn` (default lazily imports
LiteLLM), so the loop is unit-testable offline with a scripted fake.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agents import tracing
from agents.loop import default_completion, run_tool_loop
from agents.tools import Toolbox, ToolCallRecord
from agents.tools.portfolio_tools import build_portfolio_toolbox

load_dotenv()

_PROMPT_PATH = Path(__file__).parent / "prompts" / "portfolio_system.md"
_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_POSITIONS = _PROJECT_ROOT / "data" / "positions" / "positions.csv"
_DEFAULT_PROPOSAL_DIR = _PROJECT_ROOT / "proposals"
_DEFAULT_MODEL = os.getenv("DEFAULT_OPTIMIZER_MODEL", "anthropic/claude-sonnet-4-6")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class PortfolioResult:
    """The outcome of one `PortfolioAgent.run`."""

    query: str
    answer: str
    proposal_path: str | None
    tool_calls: list[ToolCallRecord]
    steps: int
    messages: list[dict[str, Any]] = field(repr=False, default_factory=list)

    @property
    def tools_used(self) -> list[str]:
        return [c.name for c in self.tool_calls]


class PortfolioAgent:
    """A read-only portfolio strategist that proposes (never executes) rebalances."""

    def __init__(
        self,
        model: str | None = None,
        positions_path: str | Path = _DEFAULT_POSITIONS,
        proposal_dir: str | Path = _DEFAULT_PROPOSAL_DIR,
        toolbox: Toolbox | None = None,
        system_prompt: str | None = None,
        completion_fn: Callable[..., Any] | None = None,
        max_steps: int = 16,
        temperature: float = 0.2,
        autosave: bool = True,
    ) -> None:
        self.model = model or _DEFAULT_MODEL
        self.positions_path = Path(positions_path)
        self.proposal_dir = Path(proposal_dir)
        self.toolbox = toolbox or build_portfolio_toolbox(self.positions_path, self.proposal_dir)
        self.system_prompt = system_prompt or self._load_prompt()
        self.completion_fn = completion_fn or default_completion
        self.max_steps = max_steps
        self.temperature = temperature
        self.autosave = autosave

    @staticmethod
    def _load_prompt() -> str:
        return _PROMPT_PATH.read_text(encoding="utf-8")

    def run(self, query: str) -> PortfolioResult:
        """Answer `query`, returning the proposal path and full tool trace."""
        with tracing.span("PortfolioAgent", "AGENT", {"query": query}) as span:
            span.set_attribute("model", self.model)
            outcome = run_tool_loop(
                completion_fn=self.completion_fn,
                model=self.model,
                system_prompt=self.system_prompt,
                query=query,
                toolbox=self.toolbox,
                max_steps=self.max_steps,
                temperature=self.temperature,
            )
            proposal_path = self._proposal_path_from_calls()
            if proposal_path is None and self.autosave and outcome.answer.strip():
                proposal_path = self._autosave(query, outcome.answer)

            span.set_outputs(
                {
                    "answer": outcome.answer,
                    "proposal_path": proposal_path,
                    "tools_used": [c.name for c in self.toolbox.calls],
                    "steps": outcome.steps,
                }
            )

        return PortfolioResult(
            query=query,
            answer=outcome.answer,
            proposal_path=proposal_path,
            tool_calls=list(self.toolbox.calls),
            steps=outcome.steps,
            messages=outcome.messages,
        )

    def _proposal_path_from_calls(self) -> str | None:
        for rec in reversed(self.toolbox.calls):
            if rec.name == "write_proposal_to_file" and rec.ok:
                try:
                    return json.loads(rec.result).get("path")
                except (json.JSONDecodeError, AttributeError):
                    return None
        return None

    def _autosave(self, query: str, answer: str) -> str:
        self.proposal_dir.mkdir(parents=True, exist_ok=True)
        slug = _SAFE_NAME.sub("-", query.lower())[:40].strip("-") or "proposal"
        path = self.proposal_dir / f"{date.today().isoformat()}-{slug}.md"
        path.write_text(answer, encoding="utf-8")
        return str(path)


def propose(query: str, **kwargs: Any) -> PortfolioResult:
    """One-shot convenience: `propose("rebalance me to max Sharpe, cap 25%")`."""
    return PortfolioAgent(**kwargs).run(query)
