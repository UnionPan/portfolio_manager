# Covariance estimation: options for the optimizer

Markowitz needs expected returns and the full covariance matrix, both over the rebalancing horizon (3 sessions).
The vol pipeline forecasts the diagonal (each stock's variance); this note compares ways to get the whole matrix, tested on our universe.

## The test

Every 3 sessions from 2020-01-02 to 2026-10-05 (565 rebalances), each estimator saw only the trailing year (252 sessions) of daily returns for the ~140 stocks with complete data, and built the global minimum-variance (GMV) portfolio.
A better covariance gives a GMV portfolio with lower realized vol over the next 3 sessions (Engle & Colacito, 2006).
Also measured: gross leverage, turnover between rebalances, predicted vs realized GMV variance, and a long-only GMV every 6 sessions.
Differences are tested with the Diebold-Mariano test on per-rebalance realized variance.
The nonlinear-shrinkage implementation was first checked on simulated data with a known covariance: true GMV variance relative to the best possible was 2.35 for the sample covariance, 1.73 for Ledoit-Wolf and 1.30 for QIS.

## Results

| Estimator | GMV vol | Predicted / realized variance | Gross leverage | Turnover | Long-only GMV vol |
|---|---|---|---|---|---|
| Sample covariance | 18.9% | 0.18 | 4.9 | 0.88 | — |
| Ledoit-Wolf (linear shrinkage) | 16.0% | 0.38 | 3.2 | 0.38 | 15.4% |
| QIS (nonlinear shrinkage) | **15.7%** | **0.46** | 2.7 | 0.36 | 15.5% |
| EWMA weights + Ledoit-Wolf | **15.6%** | 0.38 | 2.9 | 0.42 | 15.4% |
| Statistical factors (5 PCs) | 16.0% | 0.18 | 2.0 | **0.13** | 15.4% |
| Market + sector factors | 16.1% | 0.24 | 2.3 | **0.11** | 15.5% |
| HAR vols × QIS correlations | 15.9% | 0.24 | 2.5 | 1.41 | **14.9%** |
| Equal weight (no covariance) | 30.5% | — | 1.0 | 0 | — |

- **Shrinkage is not optional.** The sample covariance is the worst estimator (3 points of extra vol, 5x leverage, 2x the turnover).
- **QIS and EWMA weighting each beat Ledoit-Wolf significantly** (DM p < 0.001 and p = 0.006).
- **Factor models match Ledoit-Wolf on risk with a third of the turnover**, and their risk splits into market, sector and specific parts that are easy to read.
- **Our HAR vols help when leverage is constrained:** long-only GMV vol 14.9% vs 15.5% with QIS's own vols (p = 0.03); unconstrained there is no gain (p = 0.71). Their turnover is high because daily vol forecasts move; smoothing them would cut it.
- **Every estimator underestimates the risk of its own optimized portfolio** (predicted/realized variance 0.2-0.5): the optimizer leans on directions whose variance is underestimated. Risk shown for an optimized book needs a correction, and the optimizer needs leverage and position limits.
- **A naive "EWMA + QIS" (nonlinear shrinkage on EWMA-weighted returns) was worse** (17.8%): weighting shrinks the effective sample, which breaks the shrinkage formula. Doing it properly is DCC-NL (below).

## Options

| Option | What it is | For | Against |
|---|---|---|---|
| A. Nonlinear shrinkage (QIS) | Shrink the eigenvalues of the trailing-year covariance (Ledoit & Wolf 2020, 2022) | Best calibrated here, no tuning, ~30 lines | Static: reacts to regime changes only as the window rolls |
| B. EWMA + linear shrinkage | Recent days weigh more, then Ledoit-Wolf | As good as QIS here, reacts faster, simple | One decay parameter to choose; correlations noisy in calm spells |
| C. Factor model (market + sectors, later style factors) | Covariance = exposures × factor covariance × exposures + specific variance | Lowest turnover, interpretable risk (how much of my risk is semis?), natural for attribution and agents | Misses risk outside the factors; needs factor definitions maintained |
| **D. HAR vols × shrunk correlations (D·R·D)** | Our forecast vols on the diagonal, correlations from A, B or C (Bollerslev, Patton & Quaedvlieg 2018) | Uses the vol model we already evaluate daily; best long-only result here; forecast-horizon consistent | Turnover unless vol forecasts are smoothed; correlations still backward-looking |
| E. DCC-NL | GARCH per stock, dynamic conditional correlations, nonlinear shrinkage of the correlation target (Engle 2002; Engle, Ledoit & Wolf 2019) | The literature's strongest daily-data method for large universes | A real project (146 GARCH fits plus DCC, numerical care), heavier to run and test |
| F. Intraday realized covariance | Covariances from 5-minute returns, forecast HAR-style | Far more information per day | Needs months of minute bars; we have about 6 weeks |
| G. Robust construction instead | Hierarchical risk parity (López de Prado 2016), risk parity, Michaud resampling (already in `core.optimizer`) | Less sensitive to covariance errors | Changes the optimizer, not the risk model; still needs a covariance for reporting |

## Recommendation

1. **Ship D now: HAR vols × QIS correlations, with smoothed vol forecasts and leverage/position limits.**
   It reuses the evaluated vol model, did best in the constrained test that resembles a real book, and QIS is parameter-free and validated.
2. **Add C alongside it for explanation:** a market + sector factor model gives the risk breakdown the dashboard and the agents can talk about ("62% of your risk is the semis factor"), and doubles as a low-turnover alternative.
3. **Evaluate it like the vol model:** publish the daily covariance, score it live with GMV and random-portfolio tests, and correct reported risk for the underestimation measured above.
4. **Later:** DCC-NL (E) if the daily-data ceiling matters, intraday covariance (F) once enough minute bars accumulate.

The numbers come from a throwaway research script (not in the repo); turning the winner into `core/` code with tests is the implementation step.

## References

- Bollerslev, Patton & Quaedvlieg (2018), Modeling and forecasting (un)reliable realized covariances for more reliable financial decisions, *Journal of Econometrics* 207(1).
- Bun, Bouchaud & Potters (2017), Cleaning large correlation matrices: tools from random matrix theory, *Physics Reports* 666.
- Engle (2002), Dynamic conditional correlation, *Journal of Business & Economic Statistics* 20(3).
- Engle & Colacito (2006), Testing and valuing dynamic correlations for asset allocation, *Journal of Business & Economic Statistics* 24(2).
- Engle, Ledoit & Wolf (2019), Large dynamic covariance matrices, *Journal of Business & Economic Statistics* 37(2).
- Fan, Liao & Mincheva (2013), Large covariance estimation by thresholding principal orthogonal complements (POET), *Journal of the Royal Statistical Society B* 75(4).
- Ledoit & Wolf (2004), A well-conditioned estimator for large-dimensional covariance matrices, *Journal of Multivariate Analysis* 88(2).
- Ledoit & Wolf (2004), Honey, I shrunk the sample covariance matrix, *Journal of Portfolio Management* 30(4).
- Ledoit & Wolf (2020), Analytical nonlinear shrinkage of large-dimensional covariance matrices, *Annals of Statistics* 48(5).
- Ledoit & Wolf (2022), Quadratic shrinkage for large covariance matrices, *Bernoulli* 28(3).
- López de Prado (2016), Building diversified portfolios that outperform out of sample, *Journal of Portfolio Management* 42(4).
