"""Tests for the eval set + grader (agents.evals).

Query-set integrity, the deterministic guards (including the anti-hallucination
ticker check), and the LLM-judge JSON parsing — all offline.
"""

from __future__ import annotations

import json

from agents.evals import EVAL_QUERIES, by_id, grade, grade_deterministic
from agents.evals.grade import _parse_judge_json
from agents.research import ResearchResult
from agents.tools.base import ToolCallRecord

_KNOWN_TOOLS = {"get_prices", "get_fundamentals", "get_news", "read_filing", "write_memo_to_file"}


# ---- query set integrity -------------------------------------------- #


def test_query_set_has_20_unique_ids() -> None:
    assert len(EVAL_QUERIES) == 20
    assert len(by_id()) == 20  # ids unique


def test_queries_well_formed() -> None:
    for q in EVAL_QUERIES:
        assert q.query and q.rubric and q.tickers, q.id
        assert q.expected_tools, q.id
        assert q.expected_tools <= _KNOWN_TOOLS, f"{q.id}: unknown tool in expected"


def test_robustness_cases_present() -> None:
    cats = {q.category for q in EVAL_QUERIES}
    assert "robustness-etf" in cats
    assert "robustness-unknown" in cats


# ---- deterministic grading ------------------------------------------ #


def _result(answer: str, tool_calls: list[ToolCallRecord], memo: str | None = "memos/x.md") -> ResearchResult:
    return ResearchResult(query="q", answer=answer, memo_path=memo, tool_calls=tool_calls, steps=2)


def test_deterministic_pass_clean_run() -> None:
    q = by_id()["fund_aapl"]
    calls = [ToolCallRecord("get_fundamentals", {"ticker": "AAPL"},
                            json.dumps({"ratios": {"pe": 30.0}}), True)]
    res = _result("AAPL trades at a P/E of 30.0 (get_fundamentals).", calls)
    g = grade_deterministic(q, res)
    assert g.passed
    assert g.expected_tool_coverage == 1.0
    assert g.memo_has_numbers
    assert g.no_hallucinated_tickers


def test_deterministic_flags_hallucinated_ticker() -> None:
    q = by_id()["fund_aapl"]
    calls = [ToolCallRecord("get_fundamentals", {"ticker": "AAPL"}, "{}", True)]
    res = _result("AAPL is cheaper than MSFT and GOOG.", calls)
    g = grade_deterministic(q, res)
    assert not g.passed
    assert set(g.unexpected_tickers) == {"MSFT", "GOOG"}


def test_deterministic_stopwords_not_flagged() -> None:
    q = by_id()["fund_aapl"]
    calls = [ToolCallRecord("get_fundamentals", {"ticker": "AAPL"}, "{}", True)]
    res = _result("AAPL's ROE and FCF are strong per US GAAP; EPS rose. (get_fundamentals)", calls)
    g = grade_deterministic(q, res)
    assert g.no_hallucinated_tickers, g.unexpected_tickers


def test_deterministic_fails_without_memo() -> None:
    q = by_id()["vol_tsla"]
    calls = [ToolCallRecord("get_prices", {"ticker": "TSLA"}, "{}", True)]
    res = _result("TSLA vol is 45%.", calls, memo=None)
    g = grade_deterministic(q, res)
    assert not g.passed and not g.wrote_memo


def test_deterministic_fails_on_tool_errors() -> None:
    q = by_id()["vol_tsla"]
    calls = [ToolCallRecord("get_prices", {"ticker": "TSLA"}, '{"error":"x"}', False)]
    res = _result("TSLA something.", calls)
    g = grade_deterministic(q, res)
    assert g.tool_success_rate == 0.0
    assert not g.passed


# ---- LLM-judge parsing ---------------------------------------------- #


def test_parse_judge_json_fenced() -> None:
    v = _parse_judge_json('```json\n{"score": 4, "grounded": true}\n```')
    assert v["score"] == 4 and v["grounded"] is True


def test_parse_judge_json_with_prose() -> None:
    v = _parse_judge_json('Here is my verdict: {"score": 5, "grounded": true} — done.')
    assert v["score"] == 5


def test_parse_judge_json_unparseable() -> None:
    v = _parse_judge_json("totally not json")
    assert v["score"] is None


def test_grade_integrates_judge() -> None:
    q = by_id()["fund_aapl"]
    calls = [ToolCallRecord("get_fundamentals", {"ticker": "AAPL"},
                            json.dumps({"ratios": {"pe": 30.0}}), True)]
    res = _result("AAPL P/E 30.0 (get_fundamentals).", calls)

    def fake_completion(**_):
        return {"choices": [{"message": {"content": '{"score": 4, "grounded": true, "criteria": {}, "reasoning": "ok"}'}}]}

    g = grade(q, res, completion_fn=fake_completion, judge_model="fake/model")
    assert g.judge["score"] == 4
    assert g.deterministic["passed"]
    assert g.query_id == "fund_aapl"
