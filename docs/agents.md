# Agents: Architecture & Roadmap

The two agents are the part of this project meant to grow next. This document is
their current design and a concrete plan for improving them — the starting point
for the `0.2.x` "agent depth" work in the [roadmap](roadmap.md).

## Current architecture

### The shared loop (`agents/loop.py`)

Both agents drive one provider-agnostic tool-use loop:

1. send the conversation to a model,
2. execute any tool calls it requests,
3. thread the results back,
4. repeat until the model stops calling tools or `max_steps` is reached.

The model is reached through an injected `completion_fn` (defaults to LiteLLM),
so the loop runs against Anthropic / OpenAI / Gemini interchangeably and is fully
unit-testable offline with a scripted fake. `run_tool_loop` returns a
`LoopOutcome(answer, steps, messages)`.

### Tools (`agents/tools/`)

`Tool` = name + JSON-Schema + callable; `Toolbox` exports schemas in the
OpenAI/LiteLLM `tools=[...]` shape, routes calls, and records a call log. A tool
always returns a string; a tool that raises is caught and returned to the model
as an error payload instead of crashing the loop. Tools return compact dicts of
*citeable numbers*, not raw frames.

- **Research toolbox** — `get_prices`, `get_fundamentals`, `get_news`,
  `read_filing`, `get_market_signals`, `get_macro`, `write_memo_to_file`.
- **Portfolio toolbox** — `load_portfolio`, `risk_summary`,
  `compute_efficient_frontier`, `optimize_portfolio`, `propose_rebalance`,
  `stress_test`, `factor_decomposition`, `apply_views` (Black-Litterman),
  `write_proposal_to_file`. **No** order/execution/transfer tool exists — a test
  asserts it.

### Research agent (`agents/research.py`)

`ResearchAgent` (default `max_steps=12`) → `ResearchResult(answer, memo_path,
tools_used)`. Detects the memo the model wrote (or autosaves the final answer) to
`memos/`. One-shot: `research("...")`.

### Portfolio / rebalance agent (`agents/portfolio.py`)

`PortfolioAgent` (default `max_steps=16`) reads `positions.csv` + an objective →
`PortfolioResult(answer, proposal_path, tools_used)`, writing a proposal table to
`proposals/`. One-shot: `propose("...")`.

### Contracts (enforced, not aspirational)

- **Never invent numbers.** Every figure traces to a tool call.
- **Never trade.** Proposals only; no order/money-movement surface anywhere.

### Evals (`agents/evals/`)

A 20-query set (`queries.py`) graded two ways (`grade.py`):

- **Deterministic guards** — tool coverage, tool-success rate, memo written, memo
  has numbers, and an anti-hallucination check that every ticker-like token in the
  memo was actually fetched.
- **LLM-as-judge** — 1–5, given the real tool log to verify grounding.

`python -m agents.evals.run_evals` writes a scorecard to
`agents/evals/results/`. **Today this covers the research agent only.**

## Roadmap for improving the agents

Ordered, each item independently shippable. This is the `0.2.x` plan.

### 1. Rebalance-agent evals (do this first)

There is no automated quality signal for the rebalance agent — add one before
changing its behavior, so improvements are measurable.

- Add a proposal eval set: objective + constraints per case (e.g. "max Sharpe,
  long-only, cap 25%").
- Deterministic guards: proposal written; weights sum to 1 (within tolerance);
  stated constraints respected (caps, long-only, turnover limit); every number
  traces to a tool call; no order/trade language.
- LLM-judge: is the proposal coherent with the objective and the risk summary?

### 2. Higher-quality proposals

- **Constraint negotiation.** When an objective is infeasible (e.g. cap 10% across
  8 names but concentrate in 3), the agent should say so and offer the closest
  feasible alternative rather than silently violating a constraint.
- **Turnover & tax awareness.** Use the existing `turnover_penalty` constraint and
  surface estimated turnover / realized-gain impact in the proposal.
- **Cite the track record.** Reference the paper-ledger performance (`core.paper`)
  so a proposal is grounded in an out-of-sample record, not just point estimates.

### 3. Research depth

- **Triangulation prompt.** Push the agent to reconcile signals + fundamentals +
  macro explicitly, and to flag disagreement between them.
- **Catalyst awareness.** Use `next_earnings_date` to weight "what's happening this
  week" questions.
- **Confidence & fact/inference split.** Require the memo to separate observed
  facts from inference, with a stated confidence.

### 4. Multi-agent split (only where it earns its keep)

Split into research → optimization → planner subagents once single-agent proposals
plateau. Keep the shared loop; add a thin planner that routes a request to the
research subagent, feeds its memo (as Black-Litterman views) to the optimization
subagent, and assembles the proposal. Gate this behind the eval set from step 1 so
the split is justified by measured quality, not architecture for its own sake.

### Guardrails for all of the above

- Every new tool: unit-tested `core` function underneath, then a thin tool wrapper,
  then an eval case.
- No change may weaken the two contracts (no invented numbers, no trading).
- Prefer prompt + tool improvements over more `max_steps`; watch loop length in the
  call log.
