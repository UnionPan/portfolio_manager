"""Research agent: gathers grounded figures and writes a markdown memo.

The agent takes a natural-language question ("what's going on with NVDA this
week?"), calls the read-only research tools, and writes a memo to `memos/`. The
provider-agnostic tool-use loop lives in `agents.loop`; this module wires the
research toolbox, prompt, and memo handling around it.

Testability: the LLM call is injected as `completion_fn` (default lazily imports
LiteLLM), so the loop runs against any provider and is unit-testable offline.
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

# Re-exported for backwards compatibility with existing imports/tests.
from agents.loop import extract_message as _extract  # noqa: F401
from agents.loop import parse_args as _parse_args  # noqa: F401
from agents.tools import ToolCallRecord, build_research_toolbox
from agents.tools.base import Toolbox

load_dotenv()

_PROMPT_PATH = Path(__file__).parent / "prompts" / "research_system.md"
_DEFAULT_MEMO_DIR = Path(__file__).parent.parent / "memos"
_DEFAULT_MODEL = os.getenv("DEFAULT_RESEARCH_MODEL", "anthropic/claude-sonnet-4-6")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")

# Kept importable for backwards compatibility.
_default_completion = default_completion


@dataclass
class ResearchResult:
    """The outcome of one `ResearchAgent.run`."""

    query: str
    answer: str
    memo_path: str | None
    tool_calls: list[ToolCallRecord]
    steps: int
    messages: list[dict[str, Any]] = field(repr=False, default_factory=list)

    @property
    def tools_used(self) -> list[str]:
        return [c.name for c in self.tool_calls]


class ResearchAgent:
    """A read-only equity-research agent driving a tool-use loop."""

    def __init__(
        self,
        model: str | None = None,
        memo_dir: str | Path = _DEFAULT_MEMO_DIR,
        toolbox: Toolbox | None = None,
        system_prompt: str | None = None,
        completion_fn: Callable[..., Any] | None = None,
        max_steps: int = 12,
        temperature: float = 0.2,
        autosave: bool = True,
    ) -> None:
        self.model = model or _DEFAULT_MODEL
        self.memo_dir = Path(memo_dir)
        self.toolbox = toolbox or build_research_toolbox(self.memo_dir)
        self.system_prompt = system_prompt or self._load_prompt()
        self.completion_fn = completion_fn or default_completion
        self.max_steps = max_steps
        self.temperature = temperature
        self.autosave = autosave

    @staticmethod
    def _load_prompt() -> str:
        return _PROMPT_PATH.read_text(encoding="utf-8")

    def run(self, query: str) -> ResearchResult:
        """Answer `query`, returning the memo path and full tool trace."""
        with tracing.span("ResearchAgent", "AGENT", {"query": query}) as span:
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
            memo_path = self._memo_path_from_calls()
            if memo_path is None and self.autosave and outcome.answer.strip():
                memo_path = self._autosave(query, outcome.answer)

            span.set_outputs(
                {
                    "answer": outcome.answer,
                    "memo_path": memo_path,
                    "tools_used": [c.name for c in self.toolbox.calls],
                    "steps": outcome.steps,
                }
            )

        return ResearchResult(
            query=query,
            answer=outcome.answer,
            memo_path=memo_path,
            tool_calls=list(self.toolbox.calls),
            steps=outcome.steps,
            messages=outcome.messages,
        )

    def _memo_path_from_calls(self) -> str | None:
        """The path written by the last successful write_memo_to_file call."""
        for rec in reversed(self.toolbox.calls):
            if rec.name == "write_memo_to_file" and rec.ok:
                try:
                    return json.loads(rec.result).get("path")
                except (json.JSONDecodeError, AttributeError):
                    return None
        return None

    def _autosave(self, query: str, answer: str) -> str:
        """Fallback: persist the final answer if the model forgot to."""
        self.memo_dir.mkdir(parents=True, exist_ok=True)
        slug = _SAFE_NAME.sub("-", query.lower())[:40].strip("-") or "memo"
        path = self.memo_dir / f"{date.today().isoformat()}-{slug}.md"
        path.write_text(answer, encoding="utf-8")
        return str(path)


def research(query: str, **kwargs: Any) -> ResearchResult:
    """One-shot convenience: `research("what's up with NVDA?")`."""
    return ResearchAgent(**kwargs).run(query)
