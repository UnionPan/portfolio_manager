"""Grading for research-agent runs.

Two layers:

1. **Deterministic guards** (`grade_deterministic`) — cheap, offline, no model.
   They check the *process*: did the agent use the expected tools, did its tool
   calls succeed, did it write a non-empty memo, does the memo contain figures,
   and — the key anti-hallucination guard — does every ticker-like token in the
   memo correspond to a ticker the agent actually fetched?

2. **LLM-as-judge** (`grade_with_judge`) - scores the memo 1-5 against the
   query's rubric, given the *actual tool-call log* so it can verify that the
   numbers are grounded. The judge call is injected (`completion_fn`), so this
   is testable offline with a scripted fake.

`grade(...)` runs the deterministic layer always and the judge if a
`completion_fn` is supplied.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from agents.evals.queries import EvalQuery
from agents.research import ResearchResult

# Tokens that look like tickers but aren't — don't flag these as hallucinations.
_TICKER_STOPWORDS = frozenset(
    {
        "A", "I", "AI", "ML", "US", "USA", "USD", "EU", "UK", "CEO", "CFO", "CTO",
        "ETF", "ETFS", "SEC", "GAAP", "EPS", "PE", "PEG", "ROE", "ROA", "ROIC",
        "EV", "EBITDA", "FCF", "YOY", "QOQ", "FY", "TTM", "VAR", "CVAR", "GDP",
        "CPI", "FED", "IPO", "DCF", "WACC", "Q1", "Q2", "Q3", "Q4", "H1", "H2",
        "AM", "PM", "ET", "PT", "OK", "ID", "IT", "OR", "AND", "THE", "FOR",
        "API", "URL", "FAQ", "TODO", "NA", "N", "S", "P", "DPS", "BPS", "YTD",
    }
)
_TICKER_RE = re.compile(r"\b[A-Z]{1,5}\b")
_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*\.?\d*\s*%?")


@dataclass
class DeterministicGrade:
    expected_tool_coverage: float  # fraction of expected tools that were used
    tool_success_rate: float       # fraction of tool calls that returned ok
    wrote_memo: bool
    memo_has_numbers: bool
    no_hallucinated_tickers: bool
    unexpected_tickers: tuple[str, ...]
    passed: bool                   # all hard guards satisfied


@dataclass
class EvalGrade:
    query_id: str
    category: str
    tools_used: list[str]
    deterministic: dict[str, Any]
    judge: dict[str, Any] | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fetched_tickers(result: ResearchResult) -> set[str]:
    """Tickers the agent actually passed to a tool."""
    out: set[str] = set()
    for rec in result.tool_calls:
        t = rec.arguments.get("ticker")
        if isinstance(t, str) and t.strip():
            out.add(t.upper().strip())
    return out


def _memo_text(result: ResearchResult) -> str:
    return result.answer or ""


def grade_deterministic(query: EvalQuery, result: ResearchResult) -> DeterministicGrade:
    used = set(result.tools_used)
    expected = set(query.expected_tools)
    coverage = 1.0 if not expected else len(expected & used) / len(expected)

    n_calls = len(result.tool_calls)
    success = 1.0 if n_calls == 0 else sum(c.ok for c in result.tool_calls) / n_calls

    text = _memo_text(result)
    wrote_memo = result.memo_path is not None and bool(text.strip())
    has_numbers = bool(_NUMBER_RE.search(text))

    # Anti-hallucination: any ALL-CAPS ticker-like token in the memo should be
    # one the agent fetched (or the query's declared tickers, or a stopword).
    allowed = _fetched_tickers(result) | set(query.tickers) | _TICKER_STOPWORDS
    candidates = {tok for tok in _TICKER_RE.findall(text) if len(tok) >= 2}
    unexpected = tuple(sorted(c for c in candidates if c not in allowed))
    no_hallucinated = len(unexpected) == 0

    # Hard guards: must use >=1 expected tool, tools must mostly succeed,
    # must write a memo, and must not name unfetched tickers.
    passed = coverage > 0 and success >= 0.5 and wrote_memo and no_hallucinated
    return DeterministicGrade(
        expected_tool_coverage=round(coverage, 3),
        tool_success_rate=round(success, 3),
        wrote_memo=wrote_memo,
        memo_has_numbers=has_numbers,
        no_hallucinated_tickers=no_hallucinated,
        unexpected_tickers=unexpected,
        passed=passed,
    )


_JUDGE_SYSTEM = (
    "You are a strict grader for an equity-research assistant. You are given a "
    "user query, the assistant's memo, the rubric, and the FULL log of tool "
    "calls the assistant made (with results). Your most important job is to "
    "verify GROUNDING: every numeric claim in the memo must be supported by a "
    "tool result in the log. If the memo states figures not present in the "
    "tool log, that is fabrication and must be penalized heavily. "
    "Return ONLY a JSON object: "
    '{"score": <int 1-5>, "grounded": <bool>, '
    '"criteria": {"<criterion>": <bool>, ...}, "reasoning": "<2-3 sentences>"}.'
)


def _truncate(s: str, n: int = 1200) -> str:
    return s if len(s) <= n else s[:n] + "…[truncated]"


def _judge_prompt(query: EvalQuery, result: ResearchResult) -> str:
    log_lines = []
    for rec in result.tool_calls:
        log_lines.append(
            f"- {rec.name}({json.dumps(rec.arguments)}) -> {_truncate(rec.result)}"
        )
    tool_log = "\n".join(log_lines) if log_lines else "(no tool calls)"
    rubric = "\n".join(f"- {c}" for c in query.rubric)
    return (
        f"## User query\n{query.query}\n\n"
        f"## Rubric criteria\n{rubric}\n\n"
        f"## Tool-call log (ground truth)\n{tool_log}\n\n"
        f"## Assistant memo\n{_truncate(result.answer, 6000)}\n\n"
        "Grade now. Return ONLY the JSON object."
    )


def grade_with_judge(
    query: EvalQuery,
    result: ResearchResult,
    completion_fn: Callable[..., Any],
    model: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Score one run with an LLM judge. Returns the parsed JSON verdict."""
    response = completion_fn(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": _judge_prompt(query, result)},
        ],
        temperature=temperature,
    )
    # Navigate the OpenAI/LiteLLM response shape.
    choice = response["choices"][0] if isinstance(response, dict) else response.choices[0]
    message = choice["message"] if isinstance(choice, dict) else choice.message
    content = message["content"] if isinstance(message, dict) else message.content
    return _parse_judge_json(content or "")


def _parse_judge_json(content: str) -> dict[str, Any]:
    """Extract the JSON verdict, tolerating markdown fences / surrounding prose."""
    text = content.strip()
    if "```" in text:
        text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        verdict = json.loads(text)
    except json.JSONDecodeError:
        return {"score": None, "grounded": None, "criteria": {}, "reasoning": "unparseable judge output", "raw": content[:500]}
    if isinstance(verdict.get("score"), (int, float)):
        verdict["score"] = int(verdict["score"])
    return verdict


def grade(
    query: EvalQuery,
    result: ResearchResult,
    completion_fn: Callable[..., Any] | None = None,
    judge_model: str | None = None,
) -> EvalGrade:
    """Deterministic guards always; LLM judge when `completion_fn` is given."""
    det = grade_deterministic(query, result)
    judge = None
    if completion_fn is not None and judge_model is not None:
        judge = grade_with_judge(query, result, completion_fn, judge_model)
    return EvalGrade(
        query_id=query.id,
        category=query.category,
        tools_used=list(result.tools_used),
        deterministic=asdict(det),
        judge=judge,
    )
