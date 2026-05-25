# Building an agentic portfolio manager that never trades

_A short write-up of a personal project: an LLM-driven research and rebalancing
assistant over my own brokerage book, built so that the agent can reason but
never act._

## The premise

I wanted to manage my own equity book more deliberately — and, coming from a PhD
in online learning and game theory, I wanted to do it with the quant machinery I
actually trust rather than vibes. But I had one hard rule: **no automated
trading.** The agent should gather information, optimize, and *propose*; I place
every order myself. That constraint turned out to be the most clarifying design
decision in the whole project.

## The shape

Three layers, strictly ordered:

1. **A quant core with no LLM in it.** Prices, returns, macro, SEC fundamentals,
   risk metrics (VaR, drawdown, Fama-French), and a Markowitz optimizer with the
   estimation-error remedies that actually matter out of sample: Ledoit-Wolf
   shrinkage, James-Stein means, Black-Litterman, and a resampled frontier. Plus
   the part closest to my research — online portfolio selection (Exponentiated
   Gradient, Cover's Universal Portfolio) with regret bounds against the best
   constant-rebalanced portfolio in hindsight. Everything is a plain, unit-tested
   function.

2. **Thin agents over that core.** One provider-agnostic tool-use loop drives two
   agents: a research agent (price/fundamentals/news/filings → a cited memo) and
   a portfolio agent (optimizer/risk/Black-Litterman → a rebalance proposal). The
   contract is blunt: **the agent never invents a number.** Every figure in a
   memo has to trace back to a tool call, the prompts say so, and a rubric-graded
   eval set checks it — including a guard that flags any ticker the agent named
   but didn't actually fetch.

3. **A thin dashboard.** A FastAPI backend re-serves the tools' JSON; a React +
   TypeScript front-end shows holdings, risk, the efficient frontier, and the two
   agents' outputs. JupyterLab runs in the same venv for live exploration.

## What the "never trades" rule bought me

It made the system *auditable*. Because the agent's only outputs are a memo and a
proposal — both markdown I read before acting — I never have to trust it with
execution. The read-only constraint is enforced at three layers (the broker
wrapper has no order methods, the portfolio toolbox has no execution tool, the
API has no order route), each pinned by a test. That's a posture I'd want in any
real trading system, and building it into a toy made the discipline concrete.

## The lesson that generalizes

The interesting failure mode of "AI + finance" isn't the model hallucinating
prose — it's the optimizer (or the model) over-betting on noisy estimates and the
agent laundering a guess into an authoritative-looking number. Most of the
engineering here is plumbing against exactly that: shrinkage and Black-Litterman
on the quant side, hard citation rules and evals on the agent side. Agents
amplify whatever's underneath them, so I put the tested, conservative machinery
underneath.

Code, architecture diagram, and the backtest write-up are in the repo.
