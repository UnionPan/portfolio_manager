"""Tests for the optional agent tracing (agents.tracing).

Off by default, an agent run must not touch MLflow at all (an unconfigured
MLflow would write mlflow.db / mlruns into the working directory). Turned on, a
run is one trace: the AGENT span at the root with a TOOL span per tool call.
The tracking store is a throwaway sqlite file, so these run offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agents import tracing
from agents.research import ResearchAgent
from agents.tools.base import Tool, Toolbox

mlflow = pytest.importorskip("mlflow")


def _toolbox() -> Toolbox:
    def boom() -> None:
        raise RuntimeError("no data")

    return Toolbox(
        [
            Tool(
                "echo",
                "Echo text.",
                {"type": "object", "properties": {"text": {"type": "string"}}},
                lambda text: {"text": text},
            ),
            Tool("boom", "Always fails.", {"type": "object", "properties": {}}, boom),
        ]
    )


def _scripted_completion() -> Any:
    """First reply calls both tools, second reply answers."""
    replies = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "echo",
                                        "arguments": json.dumps({"text": "hi"}),
                                    },
                                },
                                {"id": "c2", "function": {"name": "boom", "arguments": "{}"}},
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done", "tool_calls": None}}]},
        ]
    )
    return lambda **_: next(replies)


def _agent(tmp_path: Path) -> ResearchAgent:
    return ResearchAgent(
        model="test/model",
        memo_dir=tmp_path / "memos",
        toolbox=_toolbox(),
        system_prompt="sys",
        completion_fn=_scripted_completion(),
    )


def test_off_by_default_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert not tracing._enabled

    assert _agent(tmp_path).run("q").answer == "done"
    assert not (tmp_path / "mlflow.db").exists()
    assert not (tmp_path / "mlruns").exists()


def test_run_is_one_trace_with_tool_spans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(tracing, "_enabled", True)
    try:
        _agent(tmp_path).run("research q")
        mlflow.flush_trace_async_logging()
        trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    finally:
        mlflow.set_tracking_uri(None)

    spans = {s.name: s for s in trace.data.spans}
    root = spans["ResearchAgent"]
    assert root.parent_id is None
    assert root.span_type == "AGENT"
    assert root.inputs == {"query": "research q"}
    assert root.outputs["answer"] == "done"
    assert root.outputs["tools_used"] == ["echo", "boom"]
    assert root.get_attribute("model") == "test/model"

    echo, boom = spans["echo"], spans["boom"]
    assert echo.parent_id == boom.parent_id == root.span_id
    assert echo.span_type == boom.span_type == "TOOL"
    assert echo.inputs == {"text": "hi"}
    assert echo.outputs == {"text": "hi"}  # the JSON string the model saw, parsed back by MLflow
    assert echo.status.status_code == "OK"
    assert boom.status.status_code == "ERROR"
    assert boom.outputs == {"error": "RuntimeError: no data"}
