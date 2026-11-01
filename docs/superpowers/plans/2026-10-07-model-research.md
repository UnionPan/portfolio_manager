# Forecasting research study

## Scope

Run an isolated, local study of volatility, covariance, and return forecasts.
Preserve production models and concurrent agents' changes.
Store frozen inputs, predictions, models, manifests, and a separate MLflow database under `data/cache/model_research/`.

## Contract

Use information through session t, execution at close t+1, and targets through t+1+H.
Fit only labels ending strictly before a test block begins.
Use the shared trading calendar, including missing symbol sessions.
Use available macro vintages and retain their observation age.
Daily OHLC variance is a proxy, and local equity returns are split-adjusted price returns because dividend files are absent.
Current universe and sector labels are a retrospective snapshot, so the study cannot establish survivorship-free investable performance.

## Models and evaluation

1. Compare EWMA and stock/sector/shrunk HAR with standardized Ridge and small Gamma-loss boosted trees at H=3 and H=21.
2. Ablate leverage, sector/market context, financial macro variables, and slower economic variables.
3. Compare zero and shrunk-history return forecasts with regularized linear and small tree forecasts.
4. Compare Ledoit-Wolf, sector-factor, macro-augmented factor, and forecast-volatility-scaled covariance matrices.
5. Score covariance on held simple price returns and independent fixed-weight/long-only minimum-variance risk probes.
6. Compare 1-, 5-, and 15-minute variance features against a common 5-minute realized-variance target.
7. Evaluate fresh, uncrossed best-price quotes using spread and midquote features.
8. Require actual book sizes for queue imbalance or order-flow imbalance; do not manufacture depth from prices.

Use 2020-2023 development, 2024 validation, and a fixed 2025-2026 retrospective evaluation suffix.
Quarterly refits and fixed small-model hyperparameters limit search flexibility.
Earlier project experiments may already have examined the suffix, so it is not a globally untouched holdout.
Intraday history has only 35 sessions and quotes have six sessions, so their outputs are feasibility pilots.
Compare models on common eligible rows and report date-level uncertainty with horizon-aware dependence.
Do not interpret a variance-proxy improvement as a trading edge or promote a model automatically.

## Verification

Write timing and scientific-contract tests before implementation.
Run focused tests, coverage, lint, the offline study, and artifact reload checks.
Publish a notebook and a concise report containing numerical results, data limitations, and recommended next experiments.

## Verified Scope Extension

The local lake lacks book sizes, so an open equity-book representation benchmark was sourced from the DeepLOB authors after confirming the underlying FI-2010 licence in official metadata.
The decimal-normalized subset supports a separate 10/50-step directional classification pilot with top/depth logistic regression and a shallow tree.
These labels cannot be converted into physical dollar returns, original event OFI, or cost-aware portfolio performance.
Keep those distinctions explicit in the notebook, model manifests and report.
