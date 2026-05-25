"""Tests for the research agent loop (agents.research).

No litellm, no network: we inject a scripted `completion_fn` that returns
fake provider responses, and stub the underlying data tools. This exercises
message threading, tool execution, memo detection, the autosave fallback, and
max-step termination.
"""

from __future__ import annotations

import json
from pathlib import Path

from agents.research import ResearchAgent, _extract, _parse_args
from agents.tools.base import Tool, Toolbox


class _Obj(dict):
    """dict that also supports attribute access — mimics a litellm message."""

    __getattr__ = dict.get


def _resp(content=None, tool_calls=None) -> _Obj:
    return _Obj(choices=[_Obj(message=_Obj(content=content, tool_calls=tool_calls))])


def _tc(call_id: str, name: str, args: dict) -> _Obj:
    return _Obj(id=call_id, function=_Obj(name=name, arguments=json.dumps(args)))


def _scripted(responses):
    it = iter(responses)
    return lambda **_: next(it)


def _stub_toolbox(memo_dir: Path) -> Toolbox:
    """A toolbox whose data tools are deterministic stubs + a real memo writer."""
    from agents.tools.research_tools import _make_write_memo

    return Toolbox(
        [
            Tool("get_prices", "d", {"type": "object", "properties": {}},
                 lambda **k: {"ticker": k.get("ticker", "?"), "pct_change": 3.2}),
            Tool("write_memo_to_file", "d", {"type": "object", "properties": {}},
                 _make_write_memo(memo_dir)),
        ]
    )


# ---- extraction helpers --------------------------------------------- #


def test_extract_handles_object_and_dict() -> None:
    obj_resp = _resp(content="hi", tool_calls=[_tc("c1", "get_prices", {"ticker": "NVDA"})])
    content, calls = _extract(obj_resp)
    assert content == "hi"
    assert calls[0].name == "get_prices" and calls[0].id == "c1"

    dict_resp = {"choices": [{"message": {"content": "yo", "tool_calls": []}}]}
    content2, calls2 = _extract(dict_resp)
    assert content2 == "yo" and calls2 == []


def test_parse_args_bad_json() -> None:
    assert _parse_args("not json") == {}
    assert _parse_args('{"ticker": "NVDA"}') == {"ticker": "NVDA"}


# ---- the loop ------------------------------------------------------- #


def test_full_loop_threads_tools_and_writes_memo(tmp_path: Path) -> None:
    responses = [
        _resp(tool_calls=[_tc("c1", "get_prices", {"ticker": "NVDA"})]),
        _resp(tool_calls=[_tc("c2", "write_memo_to_file",
                              {"filename": "nvda", "content": "# NVDA\nUp 3.2% (get_prices)."})]),
        _resp(content="Done — memo saved."),
    ]
    agent = ResearchAgent(
        completion_fn=_scripted(responses),
        toolbox=_stub_toolbox(tmp_path),
        system_prompt="SYS",
        memo_dir=tmp_path,
    )
    res = agent.run("what's up with NVDA?")

    assert res.steps == 3
    assert res.answer == "Done — memo saved."
    assert res.tools_used == ["get_prices", "write_memo_to_file"]
    assert res.memo_path is not None and Path(res.memo_path).exists()
    assert Path(res.memo_path).read_text().startswith("# NVDA")

    # message threading: system, user, assistant(+toolcall), tool, assistant(+toolcall), tool, assistant
    roles = [m["role"] for m in res.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    tool_msgs = [m for m in res.messages if m["role"] == "tool"]
    assert all("tool_call_id" in m for m in tool_msgs)


def test_autosave_when_model_skips_memo(tmp_path: Path) -> None:
    responses = [_resp(content="Final answer with no memo tool call.")]
    agent = ResearchAgent(
        completion_fn=_scripted(responses),
        toolbox=_stub_toolbox(tmp_path),
        system_prompt="SYS",
        memo_dir=tmp_path,
        autosave=True,
    )
    res = agent.run("quick question")
    assert res.steps == 1
    assert res.memo_path is not None
    saved = Path(res.memo_path)
    assert saved.exists() and saved.read_text() == "Final answer with no memo tool call."


def test_no_autosave_leaves_memo_none(tmp_path: Path) -> None:
    agent = ResearchAgent(
        completion_fn=_scripted([_resp(content="answer")]),
        toolbox=_stub_toolbox(tmp_path),
        system_prompt="SYS",
        memo_dir=tmp_path,
        autosave=False,
    )
    res = agent.run("q")
    assert res.memo_path is None


def test_max_steps_terminates(tmp_path: Path) -> None:
    # Model always asks for another tool call; loop must stop at max_steps.
    agent = ResearchAgent(
        completion_fn=lambda **_: _resp(tool_calls=[_tc("c", "get_prices", {"ticker": "NVDA"})]),
        toolbox=_stub_toolbox(tmp_path),
        system_prompt="SYS",
        memo_dir=tmp_path,
        max_steps=4,
    )
    res = agent.run("loop forever")
    assert res.steps == 4
    assert len([c for c in res.tool_calls if c.name == "get_prices"]) == 4
