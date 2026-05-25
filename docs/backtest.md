# Online learning vs. Markowitz — a walk-forward study

This is the project's headline empirical write-up: it sits at the intersection
of my research background (online / bandit learning, regret minimization) and
the classical mean-variance machinery, and it's deliberately honest about what
beats what, net of costs.

> **Reproduce it:** run `notebooks/04_online_vs_markowitz.ipynb` end-to-end on
> your machine (it needs live yfinance data). The figures below are marked
> `‹fill›` — paste your run's numbers in rather than trusting prose. Nothing here
> is fabricated; the framework is fixed, the numbers are yours.

## The question

Given a fixed universe and a walk-forward protocol with realistic transaction
costs, how does **classical Markowitz** (re-estimated each rebalance) compare to
**online portfolio selection** algorithms that carry regret guarantees — and how
does the comparison change once costs are charged?

## What's being compared

All strategies are evaluated through the **same** drift-aware, no-look-ahead
accounting core (`core.backtest.evaluate_weight_schedule`), so wealth
differences come from the weights, not from accounting quirks. A constant
zero-cost schedule reproduces `run_crp` wealth exactly — a cross-module test
pins this.

| Strategy | Source | Idea | Guarantee |
|----------|--------|------|-----------|
| 1/n (uniform CRP) | `run_uniform_crp` | Equal weight, rebalanced | DeMiguel–Garlappi–Uppal: hard to beat OOS |
| Markowitz (max-Sharpe) | `markowitz_strategy` | Re-estimate μ, Σ; optimize | None OOS — estimation error dominates |
| BCRP (hindsight) | `run_best_crp` | Best constant-rebalanced portfolio in hindsight | Upper bound / regret yardstick |
| EG | `run_eg` | Exponentiated gradient (HSSW 1998) | Regret O(√(T log n)) vs BCRP |
| Universal | `run_universal` | Cover's universal portfolio | Regret O(log T) vs BCRP |

## Protocol

- Universe: ‹fill — tickers used›
- Period: ‹fill — start→end›, ‹fill› trading days
- Rebalance cadence: ‹fill› (walk-forward, lookback ‹fill›)
- Covariance: Ledoit–Wolf shrinkage; means: sample (and James-Stein variant)
- Costs: `TransactionCostModel` — ‹fill› bps slippage, ‹fill› commission, margin
  borrow ‹fill›

## Results (paste from notebook 04)

**Gross of costs**

| Strategy | Terminal wealth | Ann. return | Ann. vol | Sharpe | Max DD |
|----------|-----------------|-------------|----------|--------|--------|
| 1/n      | ‹fill› | ‹fill› | ‹fill› | ‹fill› | ‹fill› |
| Markowitz| ‹fill› | ‹fill› | ‹fill› | ‹fill› | ‹fill› |
| EG       | ‹fill› | ‹fill› | ‹fill› | ‹fill› | ‹fill› |
| Universal| ‹fill› | ‹fill› | ‹fill› | ‹fill› | ‹fill› |
| BCRP*    | ‹fill› | ‹fill› | ‹fill› | ‹fill› | ‹fill› |

\* hindsight benchmark, not investable.

**Net of costs** (the row that matters): ‹fill — same columns›. Note especially
how Markowitz's edge changes once its higher turnover is charged.

**Realized regret vs BCRP:** ‹fill — terminal log-wealth gap for EG and
Universal, with the √(T log n) / log T reference curves from the notebook›.

## What to take away (interpretation, not data)

- **Estimation error is the real adversary.** Markowitz can look strong gross
  and in-sample, but its weights swing with noisy μ̂ and it pays for that in
  turnover. This is exactly what Phase 2.3 (Black-Litterman, James-Stein,
  resampled frontier) is built to dampen.
- **1/n is a stiff baseline.** If a sophisticated strategy can't beat equal
  weight *net of costs* out of sample, that's the honest headline — and a good
  thing to be able to say in an interview.
- **Regret is about robustness, not magic.** EG and Universal don't promise to
  beat the market; they promise bounded regret against the best constant
  rebalanced portfolio in hindsight. The value is *worst-case* discipline, which
  is the right lens coming from online learning.
- **Costs reorder the leaderboard.** The whole point of routing every strategy
  through one cost-aware engine is that the net-of-cost table — not the gross
  one — is the one you act on.

## Limitations

Single universe and sample period; Gaussian-ish assumptions in places; free data
(survivorship and corporate-action caveats); no slippage model beyond a flat bps
charge. Treat this as a *framework you can re-run*, not a backtest to trade off.
