"""Provider-agnostic tool-use loop shared by the agents.

Both the research agent and the portfolio agent drive the same loop: send the
conversation to a model, execute any tool calls it requests, thread the results
back, and repeat until the model stops calling tools (or `max_steps` is hit).
The model is reached through an injected `completion_fn` (default lazily imports
LiteLLM), so the loop runs against Anthropic / OpenAI / Gemini interchangeably
and is fully unit-testable offline with a scripted fake.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agents.tools.base import Toolbox


@dataclass(frozen=True)
class _Call:
    """A tool call requested by the model, normalized across providers."""

    id: str
    name: str
    arguments: str  # raw JSON string as returned by the model


@dataclass
class LoopOutcome:
    """Result of running the tool-use loop."""

    answer: str
    steps: int
    messages: list[dict[str, Any]] = field(repr=False, default_factory=list)


def _attr(obj: Any, key: str) -> Any:
    """Read `key` whether `obj` is a dict or an attribute-style object."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def extract_message(response: Any) -> tuple[str | None, list[_Call]]:
    """Pull (content, tool_calls) out of an OpenAI/LiteLLM-shaped response."""
    message = _attr(_attr(response, "choices")[0], "message")
    content = _attr(message, "content")
    raw_calls = _attr(message, "tool_calls") or []
    calls: list[_Call] = []
    for tc in raw_calls:
        fn = _attr(tc, "function")
        calls.append(
            _Call(
                id=_attr(tc, "id") or "",
                name=_attr(fn, "name") or "",
                arguments=_attr(fn, "arguments") or "{}",
            )
        )
    return content, calls


def parse_args(raw: str) -> dict[str, Any]:
    """Parse a tool-call argument JSON string, tolerating malformed output."""
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def default_completion(**kwargs: Any) -> Any:
    """Lazy litellm shim so importing the agents needs no litellm / network."""
    # litellm downloads its model price map from GitHub at import time; when that
    # request stalls, the first agent call hangs for minutes. Use the bundled copy.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    return litellm.completion(**kwargs)


def run_tool_loop(
    *,
    completion_fn: Callable[..., Any],
    model: str,
    system_prompt: str,
    query: str,
    toolbox: Toolbox,
    max_steps: int = 12,
    temperature: float = 0.2,
) -> LoopOutcome:
    """Run the tool-use loop to completion.

    Resets the toolbox's call log, then alternates model calls and tool
    execution until the model returns no tool calls or `max_steps` is reached.
    The executed tool calls are available afterwards on `toolbox.calls`.
    """
    toolbox.reset()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    content: str | None = ""
    steps = 0
    while steps < max_steps:
        steps += 1
        response = completion_fn(
            model=model,
            messages=messages,
            tools=toolbox.schemas(),
            tool_choice="auto",
            temperature=temperature,
        )
        content, calls = extract_message(response)

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in calls
            ]
        messages.append(assistant_msg)

        if not calls:
            break

        for c in calls:
            result = toolbox.call(c.name, parse_args(c.arguments))
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})

    return LoopOutcome(answer=content or "", steps=steps, messages=messages)
