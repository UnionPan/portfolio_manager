# Forecasting experiments, 2026-10-07

## Outputs

The verified study is `data/cache/model_research/study_20261007_final/`.
The notebook is [vol_model_research.ipynb](../notebooks/vol_model_research.ipynb).
The isolated implementation is `core/model_research/`; no production model, broker order, cloud resource, or registry alias was changed.
Twenty-six daily fitted model artifacts and eight public-book classifier artifacts are saved, with comparisons and pilots tracked in separate local MLflow databases.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m core.model_research.runner
uv run python -m core.model_research.analysis data/cache/model_research/YOUR_RUN
uv run mlflow ui --backend-store-uri sqlite:///ABSOLUTE_RUN_DIRECTORY/mlflow.db --port 5001
```

Every run freezes its input files and source helpers, records checksums, package versions and the Git commit, and refuses to overwrite an existing output directory.
Predictions, period/sector scores, dependence-aware comparisons, covariance risk probes, feature coefficients, and pilot diagnostics are retained.
The earlier `study_20261007` and `study_20261007_verified` directories are diagnostic runs; use the final directory for conclusions.

## Contract and limitations

Information through session t determines forecasts, execution is at close t+1, and the H-session return is P(t+1+H)/P(t+1)-1.
Variance targets sum sessions t+2 through t+1+H.
Training labels must end strictly before a test block begins, with five-year training windows and 63-session refits.
Forecast generation does not require future labels; unavailable labels are excluded only during scoring.
Targets and rolling features use a common trading calendar, preserving missing symbol sessions.

Daily inputs contain 146 stocks in a current universe snapshot, plus ETFs and indices used for context or intraday pilots.
Daily models are scored in 2024 and a fixed 2025-2026 retrospective suffix, ending at the locally available October 2026 history.
The suffix was excluded from this study's initial baseline inspection, but other project experiments may already have examined it.
Historical universe membership and sector classifications have not been reconstructed, so survivorship and selection effects remain.
Historical price corrections are also not reconstructed as publisher vintages.
There are no local dividend files, so return labels are split-adjusted price returns, not total returns.

Macro features use both observation dates and ALFRED validity intervals, including available revisions for CPI and payroll growth.
A publication on day t is available to the next-morning decision; intraday release times are unknown.
Financial inputs are VIX, VXN, two- and ten-year yields, the yield curve and oil, with observation ages and 21-session changes.
The economic block adds CPI and payroll year-over-year growth.
No future macro vintage or imputation statistic enters an earlier forecast.

## Sensible model set

The volatility baselines are EWMA and stock, sector and coefficient-shrunk HAR.
Ridge models fit log variance with standardized features and training-only residual smearing.
Context features add negative recent returns, overnight magnitude, sector and market variance, and relative volume.
Sector-context Ridge blends global and sector predictions, with pooling strength based on unique training sessions.
Financial and slow economic blocks are controlled additions to the same context model.
The nonlinear candidate has 60 shallow boosting iterations, seven leaves, no random early-stopping split, and Gamma loss.
Gamma deviance corresponds to twice QLIKE for positive variance targets, making this a sensible small nonlinear challenger; see the [scikit-learn model specification](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).

Return models compare zero and shrunk per-stock historical means against shared Ridge, sector-shrunk Ridge, macro-augmented Ridge and a small squared-error tree.
Their inputs include recent reversal, 5/21/63-session momentum, longer momentum excluding the latest month, volatility and market context.
All hyperparameters were fixed for this pass; there was no broad search for the winning configuration.

QLIKE(y,f) = y/f - log(y/f) - 1, with a numerical variance floor.
Its proxy-robust ranking result requires assumptions such as conditional unbiasedness; the OHLC proxy used here is not established to satisfy them.
See [Patton's proxy-comparison paper](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf).

## Daily volatility results

QLIKE below is evaluated on common eligible stock/session rows; lower is better.

| Model | H=3, 2024 | H=3, 2025-26 | H=21, 2024 | H=21, 2025-26 |
|---|---:|---:|---:|---:|
| EWMA | 0.5402 | 0.4351 | 0.3564 | 0.2557 |
| Stock HAR | 0.4448 | 0.3809 | 0.2479 | 0.2091 |
| Shrunk HAR | 0.4458 | 0.3784 | 0.2423 | 0.2013 |
| Sector HAR | 0.4571 | 0.3819 | 0.2603 | 0.2021 |
| Shared context Ridge | 0.4638 | 0.3834 | 0.2696 | 0.1986 |
| Sector-context Ridge | 0.4583 | 0.3808 | 0.2603 | 0.1957 |
| Financial Ridge | 0.4647 | 0.3971 | 0.2729 | 0.2335 |
| Economic Ridge | 0.4679 | 0.3937 | 0.2746 | 0.2262 |
| Financial Gamma tree | 0.4640 | 0.3871 | 0.2854 | 0.2024 |

At H=3, shrunk HAR remains the strongest aggregate candidate in the evaluation suffix.
At H=21, sector-context Ridge has a 2.8% lower point loss than shrunk HAR, but was worse in 2024.
Its exploratory date-averaged, horizon-aware comparison has one-sided p=0.251, so this is insufficient evidence of a reliable improvement.
There are 435 evaluation sessions at H=3 and 417 at H=21, not tens of thousands of independent observations.
These comparison p-values are exploratory and unadjusted for the multiple models and sector slices.

Sector differences are material.
In the H=21 suffix, shared context Ridge scores 0.1499 versus shrunk HAR's 0.3384 for Memory & Storage, and 0.1777 versus 0.2063 for Semiconductors.
For Retail & Consumer Staples, the same comparison is 0.1911 versus 0.1271, and for Financials & Fintech it is 0.1793 versus 0.1448.
These post-hoc slices suggest heterogeneous persistence and pooling needs; they do not justify choosing a separate champion for every sector from this sample.

The economic thesis was that common funding conditions and activity/inflation indicators could explain shared risk beyond volatility history.
The first feature implementation does not support a stable aggregate gain: macro-heavy Ridge variants underperform context-only models in the suffix.
There is strong year dependence; at H=21 economic Ridge loses to HAR in 2025 but has lower point loss in 2026.
This motivates testing macro transformations, long-run components and prespecified sector interactions on later data, while retaining the simple baseline.
The final context model's negative-return coefficients are small and directionally consistent with leverage effects, but correlated features prevent a causal interpretation.

## Covariance and portfolio risk

Candidates are 252-session Ledoit-Wolf, market/sector factor covariance, macro-augmented factor covariance, and Ledoit-Wolf correlations scaled by HAR/Ridge/tree variance forecasts.
All matrices are checked through Cholesky-based scoring, and daily covariance is multiplied by H.
That scaling and the use of proxy variances in simple-return covariance remain approximations.
The cohort is selected from past complete histories and the top 40 median reported share volumes; this is not a verified liquidity ranking.
An unavailable future price invalidates the entire risk probe, without retrospectively changing the selected cohort.

The score is (log det Sigma + e' Sigma^-1 e)/n, with e centered using H times half the past daily mean.
Portfolio probes set initial weights and evaluate H-session buy-and-hold price returns, using non-overlapping windows, equal weights, seeded random long-only weights and long-only minimum variance with an initial 15% name cap.
They are not a strategy PnL backtest and contain no trading costs or slippage.
Risk ratios include possible mean-estimation error as well as covariance error.

| Covariance model | H=3 matrix score | H=3 GMV risk ratio | H=21 matrix score | H=21 GMV risk ratio |
|---|---:|---:|---:|---:|
| Ledoit-Wolf | -5.2650 | 1.063 | -3.1679 | 1.690 |
| Sector factor | -5.1900 | 1.200 | -2.9999 | 1.885 |
| Macro factor | -5.1957 | 1.204 | -3.0108 | 1.894 |
| HAR-scaled correlation | -5.2072 | 1.257 | -3.0580 | 1.684 |
| Ridge-scaled correlation | -5.1940 | 1.114 | -2.9949 | 1.785 |
| Tree-scaled correlation | -5.1756 | 1.136 | -3.0038 | 1.611 |

These aggregate scores cover 2024 through the evaluation suffix, with 138 H=3 and only 32 H=21 windows.
Ledoit-Wolf has the best matrix score at both horizons in this pass.
H=21 optimized portfolios often realize more squared innovation than their predicted variance, reinforcing the need to test optimized-portfolio calibration explicitly.
Uncertainty is large: the suffix's HAR-scaled GMV ratio is 1.338 with an exploratory block interval of approximately [0.257, 3.009].
The evidence does not support setting a universal risk multiplier of 1.68 from the aggregate point ratio.
The saved intervals use five-probe circular blocks, and their sensitivity to block length remains a follow-up study.

## Return results

In the suffix, H=3 Ridge reduces MSE versus zero by 0.36%, compared with 0.38% for the shrunk historical mean.
At H=21 those reductions are 2.30% and 2.38% respectively.
H=3 Ridge's mean cross-sectional rank IC is 0.034; H=21 Ridge's is 0.010.
Macro return Ridge has negative out-of-sample R2 versus zero: -2.45% at H=3 and -4.12% at H=21.
The H=21 tree has slightly positive MSE improvement but negative rank IC, illustrating that forecasting a common mean and ranking stocks are separate objectives.
No return candidate establishes an economically usable advantage over simple mean estimates, especially before dividends, transaction costs and selection effects are addressed.

## Sampling-frequency pilot

The minute lake covers 35 sessions, with 4,665 symbol/session combinations passing common coverage checks across 1-, 5-, and 15-minute sampling.
This pilot includes stocks and ETFs from the local lake and scores each model on the same eligible rows.
Prices are sampled within sessions with missing bins unfilled; overnight variance comes from split-adjusted daily bars to avoid raw-price split artifacts.
The common future target uses five-minute realized variance plus adjusted overnight variance.
Each Ridge uses only daily/weekly sampled variance and overnight magnitude, which is appropriate for this short history.

| Input frequency | H=1 Ridge QLIKE | H=3 Ridge QLIKE |
|---|---:|---:|
| 1 minute | 0.2584 | 0.1260 |
| 5 minutes | 0.2929 | 0.1400 |
| 15 minutes | 0.3097 | 0.1617 |

One-minute inputs have the best point loss in six test sessions per horizon.
At H=3, their realized/forecast ratio is 0.795, so they also overforecast the common proxy on average.
These results cannot establish the optimal sampling frequency, resistance to microstructure noise, or performance through a market stress episode.
The bars also do not reconstruct every trade, closing auction or off-exchange print.
Retain the five-minute reference while collecting substantially more sessions and comparing additional noise-robust targets.

## Quotes and genuine order books

The quote lake contains 77,964 records across six sessions, with bid/ask prices and quote timestamps but no sizes or depth.
The pilot rejects 6,092 stale, crossed, invalid or timestamp-inconsistent records.
Availability uses `observed_at` rounded to the next completed five-minute bin, since nominal snapshots may predate collection.
Four sessions train the small models and two sessions test 15-minute midquote targets.
There are 19,361 test rows, but only two independent test sessions.

Adding spread and quote age lowers variance QLIKE from 1.0189 for midquote-context Ridge to 0.8289, an 18.6% point improvement.
The short recent-RV persistence baseline scores 9.6718 and is sensitive to flat-price windows and the numerical floor.
Neither return Ridge beats zero MSE; adding spreads changes R2 from -0.184% to -0.208%.
The median quoted relative spread is approximately 5.21 basis points, and quoted spread is not a complete execution-cost model.
There is no demonstrated short-horizon return edge.

Physical US equity order-flow and dollar-return experiments still require a suitable licensed input with original prices, sizes and event timestamps.
The implemented `book_features` helper refuses price-only inputs and computes best-book event OFI and queue imbalance when valid sizes are supplied.
For an initial equity-book study, use regularized linear OFI/depth impact, logistic next-move prediction from queue imbalance, and a small positive-variance model with spread/depth and lagged midquote RV.
Use event-time and fixed-clock targets separately, preserving symbol/session boundaries and purging future target windows.
Cont, Kukanov and Stoikov provide the economic motivation for an OFI/depth impact baseline in [The Price Impact of Order Book Events](https://arxiv.org/abs/1011.6402).
Sparse five-minute snapshots would only measure coarse changes and cannot recover all intervening order flow.

The public FI-2010 benchmark uses normalized representations of five Nordic stocks over ten sessions; see the [dataset authors' paper](https://arxiv.org/abs/1705.03233).
A separate event-direction experiment has now been run on the [56 MB subset supplied by the DeepLOB authors](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/tree/master/data).
Its CC BY 4.0 licence was confirmed in the research-dataset section of the official Fairdata metadata, which is preserved alongside the downloaded archive.
The archive uses decimal-precision normalization and contains seven training days plus subsequent days eight, nine and ten.
The verified artifacts are `data/cache/model_research/book_pilot_20261007/results_verified/`.

Only the first 40 contemporaneous ten-level book features are used; the other 104 engineered features and five label rows never enter the input matrix.
Training takes every fifth observation with a 100-observation terminal purge.
The fixed candidates are a class-prior baseline, top-of-book logistic regression, ten-level logistic regression, and a shallow 60-iteration boosted classifier.
Logistic regression uses C=0.1 and training-only standardization; boosting has seven leaves and no random early-stopping split.
Day eight is reported as validation, with no hyperparameter selection from it; days nine and ten are the test period.
Targets are the published smoothed mid-price direction classes at 10 or 50 benchmark observation steps, with unknown physical elapsed time.
Original symbol/session boundaries and publisher normalization parameters cannot be reconstructed, so this is a published-fold feasibility experiment, not a certified point-in-time trading test.

| Model | 10-step test log loss | 10-step balanced accuracy | 50-step test log loss | 50-step balanced accuracy |
|---|---:|---:|---:|---:|
| Class prior | 0.8502 | 0.3333 | 1.1076 | 0.3333 |
| Top-of-book logistic | 0.8439 | 0.3333 | 1.0987 | 0.3757 |
| Ten-level logistic | 0.8347 | 0.3337 | 1.0832 | 0.4004 |
| Ten-level shallow tree | 0.8103 | 0.3402 | 1.0652 | 0.4217 |

At 10 steps, hard predictions remain overwhelmingly stationary; ordinary accuracy conceals near-chance balanced performance.
At 50 steps, including ten levels improves log loss and balanced accuracy over top-of-book logistic regression in both test days.
The tree's pooled macro F1 is 0.4214 at 50 steps, with 0.4216 on day nine and 0.4210 on day ten.
This is limited evidence that contemporaneous book shape carries directional information in this benchmark.
It does not establish an order-flow mechanism, a return magnitude, or a profitable execution policy.
The 84,109 pooled test observations come from only two days, and the future-label smoothing induces dependence.
There is no basis for a precise significance claim or for projecting the result onto the current portfolio universe.
The public benchmark does not provide a clean substitute for current US equity dollar-return, execution-cost and covariance targets.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m core.model_research.book_benchmark ARCHIVE_ZIP NEW_OUTPUT_DIRECTORY
```

No paid feed, licence acceptance, or cloud collector change was performed.

## Decision

Keep shrunk HAR and Ledoit-Wolf as research reference models.
Carry sector-context Ridge forward as a prespecified H=21 challenger, with strong attention to sector and year stability.
Prioritize risk calibration of optimized portfolios over selecting a model from small proxy-loss differences.
Keep macro feature blocks experimental until their extrapolation and time variation are better controlled.
Continue collecting intraday and quote histories, and obtain original equity event-time prices/sizes before physical book-based risk or execution research.
Revisit investable strategy performance only after total-return inputs, historical membership and a cost-aware engine backtest are available.
