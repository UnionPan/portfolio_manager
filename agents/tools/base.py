"""Tool registry shared by the agents.

A `Tool` couples a JSON-Schema description (what the model sees) with a Python
callable (what actually runs). A `Toolbox` exposes the schemas in the
OpenAI/LiteLLM `tools=[...]` format and routes tool calls to the callables,
recording every call so the agent loop and the evals can inspect what happened.

Design rules:
  - Every tool returns a *string* to the model. Dicts are JSON-encoded here.
  - A tool that raises does NOT crash the loop: the exception is caught and
    returned to the model as an error payload, so it can recover or report.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agents import tracing


@dataclass(frozen=True)
class Tool:
    """A single callable tool exposed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the arguments object
    fn: Callable[..., Any]

    def to_schema(self) -> dict[str, Any]:
        """OpenAI/LiteLLM function-tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolCallRecord:
    """One executed tool call, kept for tracing and eval grading."""

    name: str
    arguments: dict[str, Any]
    result: str
    ok: bool


def _to_text(out: Any) -> str:
    """Coerce a tool's return value to a string for the model."""
    if isinstance(out, str):
        return out
    return json.dumps(out, default=str, ensure_ascii=False)


class Toolbox:
    """A named collection of tools with schema export and call routing."""

    def __init__(self, tools: list[Tool]) -> None:
        self._tools: dict[str, Tool] = {t.name: t for t in tools}
        self.calls: list[ToolCallRecord] = []

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any] | None) -> str:
        """Run a tool by name, returning a string result. Never raises."""
        arguments = arguments or {}
        with tracing.span(name, "TOOL", arguments) as span:
            tool = self._tools.get(name)
            if tool is None:
                result = _to_text({"error": f"unknown tool {name!r}; available: {self.names}"})
                ok = False
            else:
                try:
                    result = _to_text(tool.fn(**arguments))
                    ok = True
                except Exception as exc:
                    result = _to_text({"error": f"{type(exc).__name__}: {exc}"})
                    ok = False
            span.set_outputs(result)
            if not ok:
                span.set_status("ERROR")
        self.calls.append(ToolCallRecord(name, arguments, result, ok=ok))
        return result

    def reset(self) -> None:
        """Clear the recorded call log (between agent runs)."""
        self.calls = []
