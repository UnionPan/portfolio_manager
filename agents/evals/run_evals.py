"""Run the research-agent eval set and print a scorecard.

This is the only piece of Phase 4 that needs a live model + network: it runs
real agent queries, grades each with the deterministic guards, and (unless
--no-judge) scores them with an LLM judge. Results are written to
`agents/evals/results/<timestamp>.json`.

Usage (from the project root, with .env populated):

    python -m agents.evals.run_evals                 # full set, with judge
    python -m agents.evals.run_evals -n 5            # first 5 queries
    python -m agents.evals.run_evals --ids fund_aapl vol_tsla
    python -m agents.evals.run_evals --no-judge      # deterministic only
    python -m agents.evals.run_evals --model anthropic/claude-sonnet-4-6
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from agents.evals.grade import grade
from agents.evals.queries import EVAL_QUERIES, by_id
from agents.research import ResearchAgent, _default_completion

_RESULTS_DIR = Path(__file__).parent / "results"


def _select(args: argparse.Namespace):
    if args.ids:
        index = by_id()
        return [index[i] for i in args.ids if i in index]
    return EVAL_QUERIES[: args.n] if args.n else EVAL_QUERIES


def main() -> None:
    parser = argparse.ArgumentParser(description="Run research-agent evals.")
    parser.add_argument("-n", type=int, default=0, help="Run only the first N queries.")
    parser.add_argument("--ids", nargs="*", help="Run only these query ids.")
    parser.add_argument("--model", default=os.getenv("DEFAULT_RESEARCH_MODEL"),
                        help="Agent model (LiteLLM name).")
    parser.add_argument("--judge-model", default=None,
                        help="Judge model (defaults to --model).")
    parser.add_argument("--no-judge", action="store_true", help="Deterministic grading only.")
    parser.add_argument("--memo-dir", default=str(Path(__file__).parent.parent.parent / "memos"))
    args = parser.parse_args()

    queries = _select(args)
    agent = ResearchAgent(model=args.model, memo_dir=args.memo_dir)
    judge_model = None if args.no_judge else (args.judge_model or agent.model)
    completion_fn = None if args.no_judge else _default_completion

    rows = []
    print(f"Running {len(queries)} queries against {agent.model}\n")
    for q in queries:
        try:
            result = agent.run(q.query)
            g = grade(q, result, completion_fn=completion_fn, judge_model=judge_model)
        except Exception as exc:
            print(f"  ! {q.id}: ERROR {type(exc).__name__}: {exc}")
            rows.append({"query_id": q.id, "category": q.category, "error": str(exc)})
            continue

        det = g.deterministic
        score = g.judge.get("score") if g.judge else None
        flag = "PASS" if det["passed"] else "FAIL"
        score_s = f"judge={score}/5" if score is not None else "judge=--"
        print(
            f"  [{flag}] {q.id:<22} tools={','.join(g.tools_used) or '-':<32} "
            f"cov={det['expected_tool_coverage']:.2f} {score_s}"
        )
        if det["unexpected_tickers"]:
            print(f"         ! unfetched tickers in memo: {det['unexpected_tickers']}")
        rows.append(g.to_dict())

    # Scorecard summary
    graded = [r for r in rows if "error" not in r]
    n_pass = sum(r["deterministic"]["passed"] for r in graded)
    judged = [r["judge"]["score"] for r in graded if r.get("judge") and r["judge"].get("score") is not None]
    print("\n--- Scorecard ---")
    print(f"deterministic pass: {n_pass}/{len(graded)}")
    if judged:
        print(f"mean judge score:   {sum(judged) / len(judged):.2f}/5  (n={len(judged)})")

    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = _RESULTS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"model": agent.model, "results": rows}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
