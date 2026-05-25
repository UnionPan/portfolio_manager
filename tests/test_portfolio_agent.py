"""Tests for the portfolio agent loop (agents.portfolio).

No litellm, no network: a scripted `completion_fn` returns fake provider
responses and the data tools are stubbed. Verifies the loop threads tool calls,
detects the written proposal, autosaves as a fallback, and — importantly — that
the toolbox exposes no order/execution tool.
"""

from __future__ import annotations

import json
from pathlib import Path

from agents.portfolio import PortfolioAgent
from agents.tools.base import Tool, Toolbox
from agents.tools.portfolio_tools import _make_tools


class _Obj(dict):
    __getattr__ = dict.get


def _resp(content=None, tool_calls=None) -> _Obj:
    return _Obj(choices=[_Obj(message=_Obj(content=content, tool_calls=tool_calls))])


def _tc(call_id: str, name: str, args: dict) -> _Obj:
    return _Obj(id=call_id, function=_Obj(name=name, arguments=json.dumps(args)))


def _scripted(responses):
    it = iter(responses)
    return lambda **_: next(it)


def _stub_toolbox(tmp_path: Path) -> Toolbox:
    """Real proposal writer + a deterministic optimize stub."""
    fns = _make_tools(tmp_path / "positions.csv", tmp_path)
    return Toolbox([
        Tool("optimize_portfolio", "d", {"type": "object", "properties": {}},
             lambda **k: {"objective": "max_sharpe", "weights": {"AAPL": 0.6, "MSFT": 0.4},
                          "sharpe": 1.3}),
        Tool("write_proposal_to_file", "d", {"type": "object", "properties": {}},
             fns["write_proposal_to_file"]),
    ])


def test_full_loop_writes_proposal(tmp_path: Path) -> None:
    responses = [
        _resp(tool_calls=[_tc("c1", "optimize_portfolio", {"objective": "max_sharpe"})]),
        _resp(tool_calls=[_tc("c2", "write_proposal_to_file",
                              {"filename": "rebalance", "content": "# Rebalance\nAAPL 60% (optimize_portfolio)."})]),
        _resp(content="Proposed: tilt to AAPL 60% / MSFT 40%. Saved."),
    ]
    agent = PortfolioAgent(
        completion_fn=_scripted(responses),
        toolbox=_stub_toolbox(tmp_path),
        system_prompt="SYS",
        proposal_dir=tmp_path,
    )
    res = agent.run("rebalance me to max sharpe")
    assert res.steps == 3
    assert res.tools_used == ["optimize_portfolio", "write_proposal_to_file"]
    assert res.proposal_path is not None and Path(res.proposal_path).exists()
    assert Path(res.proposal_path).read_text().startswith("# Rebalance")
    roles = [m["role"] for m in res.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]


def test_autosave_fallback(tmp_path: Path) -> None:
    agent = PortfolioAgent(
        completion_fn=_scripted([_resp(content="No tool proposal written.")]),
        toolbox=_stub_toolbox(tmp_path),
        system_prompt="SYS",
        proposal_dir=tmp_path,
        autosave=True,
    )
    res = agent.run("quick look")
    assert res.proposal_path is not None and Path(res.proposal_path).exists()


def test_toolbox_has_no_order_or_money_tools(tmp_path: Path) -> None:
    """The portfolio agent must never expose execution / money-movement tools."""
    from agents.tools.portfolio_tools import build_portfolio_toolbox

    tb = build_portfolio_toolbox(tmp_path / "positions.csv", tmp_path)
    banned = {"buy", "sell", "place_order", "submit_order", "transfer",
              "withdraw", "deposit", "execute", "trade"}
    for name in tb.names:
        lowered = name.lower()
        assert not any(b in lowered for b in banned), f"forbidden tool exposed: {name}"
