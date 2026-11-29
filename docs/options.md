# Options: strategies, vol forecasts and the shock gate

The Options tab scores ten stylized option strategies on today's chain under the vol forecast, and pauses the ones that sell premium while a vol shock is under way.
This page covers the method, the research behind each rule, what was tried and dropped, and the limits of the evidence.
The code is `core/options` (one module per step) and `app/backend/options.py`; nothing in either places, previews or routes an order.

## 1. What the tab shows

The Today view answers, in order, the questions a trade starts from.

- **Which underlying and expiry.** The chips hold SPY, QQQ and every symbol with a saved chain; the search box finds any of the trading universe's stocks and funds by ticker or name. The expiry picker lists every expiry Robinhood lists (a saved snapshot offers only the ones it holds), grouped as under two weeks, the backtest's 14 to 45 days, and longer; the default is the one nearest 30 days out.
- **What the market expects.** The price, the expected move options price by expiry (one standard deviation, from the ATM implied vol), the vol regime from the shock detector, and the model's vol. The model's vol sets the odds below; its gap to implied vol is not a signal, and the tab says so, because ranking trades by that gap did worse than ignoring it (section 6).
- **What do you expect the price to do.** Filter chips group the library by the view each strategy pays on: stays in a range (the four premium sellers on both sides), moves a lot (the long straddle and strangle), rises (the put credit spread and cash-secured put), falls (the call credit spread and put debit spread).
- **The trades.** For each strategy built from listed strikes: what opening collects or costs at mid, the prices at expiry where it makes money, the forecast's chance of profit, the max loss, the average result over the forecast's worst 5% of outcomes in dollars, the capital it ties up, and the backtest's Sharpe where that applies.
- **The chosen trade in words**, with its legs, greeks and a payoff chart over the forecast's price distribution.
- **The smile**: the chain's out-of-the-money implied vols and the three-parameter fit, drawn over the moneyness the fit uses.
- **Your open options** from the Robinhood account: P&L, delta in shares, the forecast's chance of finishing in the money, and the stock a short put would buy if assigned.
- **Backtest & research**: the forecast comparison, the detector's timing in each stress episode, and the strategy backtest (sections 4 to 6).

Quotes are fetched per expiry when one is picked and merged into the day's snapshot, so the saved chain grows with use.

The strategies are the same everywhere; the models decide three things about them.

| Model | Feeds | How |
|-------|-------|-----|
| Vol forecast (HAR-IV on SPY and QQQ; the vol pipeline's champion or HAR on single stocks) | P(profit), tail loss, P(ITM), payoff density | forecast vol over the option's life times the quantiles of the model's own past errors |
| Shock detector (CUSUM) | the gate | credit strategies are marked paused while it is at or above 4 |
| Backtest (SPY + QQQ) | the default order | Sharpe with the gate, shown only for the underlyings it was run on, at expiries 14 to 45 days out |

A single stock, or an expiry outside that window (the backtest holds trades 21 sessions), shows no backtest column and keeps the library's order.
The backtest prices past options off a vol index, which only SPY (VIX) and QQQ (VXN) have, so its numbers say nothing specific about SNDK or NBIS.
Sorting single stocks by P(profit) instead would put the high-probability, fat-tailed premium sellers first, which section 6 shows is the wrong ranking.

## 2. Data

- Daily bars (split-adjusted) from the lake, `pm_lake.bars_1d`, since 2016.
- VIX, VXN and the 3-month T-bill from the FRED vintages in `pm_lake.macro_daily`, latest vintage of each observation.
- Chains from Robinhood through the pipeline's read-only token (`core/options/chain.py`), within a log-moneyness band of 1.0 around spot, saved as `data/cache/options/chains/<SYMBOL>/<date>.parquet` on every fetch.
  Implied-vol history builds up from the first snapshot on; until there is enough of it, the backtest cannot use real option prices (section 7).
- The lake has no option history, so every past option price in the backtest is modeled (section 5).

## 3. Why the vol model got crushed in the crash

HAR, the vol pipeline's model, regresses next month's variance on the last day's, week's and month's realized variance.
It only looks back, so it trails every vol shock by construction.
In October 2026 its 21-session forecasts for the chip names rose from 58% to 65% while realized vol went from 57% to 114%.
Two things went wrong at once.

1. **The information was elsewhere.** Implied vol moved before realized vol did; the forecast ignored it.
2. **The errors are not normal.** A 21-day return in units of the forecast vol has skew −2.3 and kurtosis 17.8 (4,818 SPY and QQQ forecasts since 2017). A lognormal outlook with the right vol still understates the left tail several times over.

The fixes, in order of what they bought:

- **HAR-IV** adds the log of implied variance (VIX for SPY, VXN for QQQ, scaled to 21 sessions) as a fourth regressor.
- **The outlook draws on the model's own errors.** Terminal prices are F·exp(sd·z) over the 200 quantiles of past standardized errors known at the time, recentred and rescaled so their mean is the forward, so the measured fat tail is in every P(profit) and tail loss.
- **A shock detector** pauses premium selling while realized vol keeps running above its own quarterly level (section 4).

Forecasts (`core/options/forecast.py`) are walk-forward from March 2017 with a purge: refit every 21 sessions on the rows whose target window ended before the block, at least 250 of them.

## 4. The shock detector

The surprise on session t is log(realized variance_t / EWMA_{t−1}), with the EWMA's mean age one quarter (63 sessions, three option lives).
The detector is an upper CUSUM of the surprises, each standardized by the trailing 252 sessions' mean and sd through the day before: C_t = max(0, C_{t−1} + z_t − 0.5).
At C ≥ 4 the alarm is on and every strategy that opens for a credit is paused.
It builds while realized vol keeps running above its quarterly level and decays once vol rolls over, so it stays on through a regime and does not chase single spikes.

It was on for 33% of sessions on SPY and 32% on QQQ since 2018, with 1.9 (SPY) and 2.6 (QQQ) alarms a year that began more than a month away from any named stress window.

| Stress window | SPY first alarm | SPY fall by then, of the full fall | QQQ first alarm | QQQ fall by then |
|---|---|---|---|---|
| 2018 Volmageddon (from Jan 29) | Jan 26, a session before | 0% of 10% | Feb 1, 3 sessions in | 2% of 10% |
| 2020 Covid crash (from Feb 20) | already on | 2% of 34% | already on | 4% of 29% |
| 2022 bear market (from Jan 3) | already on | 4% of 25% | already on | 5% of 35% |
| 2024 yen unwind (from Jul 16) | Jul 25, 7 sessions in | 5% of 8% | Jul 22, 4 sessions in | 4% of 14% |
| 2025 tariff shock (from Mar 10) | Mar 5, 3 sessions before | 5% of 19% | Mar 6, 2 before | 10% of 23% |
| 2026 chip crash (from Oct 1) | Nov 5, 25 sessions in | 5% of 11% | Nov 10, 28 sessions in | 10% of 19% |

The 2026 chip crash is the detector's failure, and the reason the forecast now uses implied vol.
The indices only cracked in November.
On the chip names the October rise in vol was steady enough to look like the new normal: SMH, MU, SNDK and AEHR fired on November 5 and 6, after falls of 25% to 56%, and NBIS on October 21.
No realized-vol detector tested here caught that slow burn (section 6).

## 5. The backtest

`core/options/backtest.py` enters every library strategy on SPY and QQQ every fifth session at the close since 2018, expiring 21 sessions later, held to expiry and marked to market daily.

- **Prices**: Black-Scholes on today's fitted smile shape, scaled each day so that its 30-day variance-swap vol equals that day's VIX or VXN.
  The vol index is exactly that replication, so the ratio of ATM vol to it follows from the shape (0.85 on SPY, 0.83 on QQQ for the November 27 chains).
- **Smile**: iv = atm·max(0.3, 1 + slope·z + curve·z²) in standardized moneyness z = ln(K/F)/(atm·√T), flat beyond |z| = 4.
- **Costs**: half the bid-ask spread on every leg to open, from a non-negative least-squares fit to today's quotes (a share of the premium plus a share of spot); expiry settles at intrinsic value.
- **Capital**: the max loss for defined-risk positions and long premium, the strike for a cash-secured put, and a stylized 20% of spot for naked short premium.
  Each trade commits one unit of capital; a book holds about four overlapping trades at a weight of 5/21 and its daily P&L adds up arithmetically.
  Compounding cannot represent a fully committed short-premium book losing more than its capital in a crash, so there is none.
- **Statistics**: Sharpe on committed capital; drawdowns, the worst month and each stress window in units of the book's own annual vol, so books of different sizes compare.
- **Is the gate's gain luck?** A moving-block bootstrap (21-session blocks for the overlap, 2,000 draws) of the Sharpe gap between the gated and the plain book on the same days.

## 6. Results

### Forecasts (QLIKE, lower is better, SPY + QQQ, 21 sessions ahead)

| Model | All days | Vol shocks | 2018 | 2020 | 2022 | 2024 | 2025 | 2026 | p vs HAR |
|---|---|---|---|---|---|---|---|---|---|
| HAR | 0.368 | 1.60 | 0.76 | 3.48 | 0.11 | 0.33 | 0.79 | 0.39 | |
| HAR + implied vol | **0.343** | **1.38** | **0.67** | **2.46** | **0.09** | **0.31** | 1.00 | **0.26** | 0.16 |

Vol-shock days are those where the next month's variance came in at more than double the trailing month's.
The p-value is a Diebold-Mariano test with overlapping errors; at 0.16 the overall gain is suggestive, and it is concentrated where it matters (2020, the 2026 crash, shock days).
The 2025 tariff shock is the exception: VIX spiked further than realized vol went.

### Strategies (2018-01-02 to 2026-11-27, 888 trades each)

| Strategy | Sharpe | gated | p | Drawdown (vols) | gated | Won | P(profit) forecast |
|---|---|---|---|---|---|---|---|
| Cash-secured put | 0.49 | 0.89 | 0.11 | −2.1 | −1.5 | 87% | 83% |
| Short strangle | 0.19 | 0.64 | 0.03 | −2.2 | −1.1 | 76% | 79% |
| Put credit spread | 0.21 | 0.41 | 0.15 | −2.4 | −1.8 | 87% | 82% |
| Short straddle | −0.16 | 0.28 | 0.01 | −3.3 | −2.3 | 56% | 61% |
| Iron condor | −0.08 | 0.23 | 0.05 | −2.8 | −1.7 | 73% | 76% |
| Iron butterfly | −0.53 | −0.14 | 0.01 | −6.6 | −3.8 | 47% | 53% |
| Call credit spread | −0.82 | −0.50 | 0.05 | −8.2 | −6.3 | 67% | 76% |
| Long straddle | 0.05 | | | −2.8 | | 42% | 38% |
| Long strangle | −0.07 | | | −3.2 | | 32% | 29% |
| Put debit spread | −0.41 | | | −5.0 | | 22% | 26% |

- The gate raised the Sharpe of all seven premium sellers by 0.2 to 0.45 and cut their deepest drawdown by a fifth to a half; p < 0.05 for five of them.
- Long premium is never gated. It earns in crashes (long straddle +1.6 vols in the 2020 window, put debit spread +2.2 in 2022) and bleeds the rest of the time.
- P(profit) is calibrated to within about 5 points, except the call credit spread, where nine years of rising markets beat the forecast's zero-drift assumption.
- The worst single trade of every strategy but one lost about its whole capital or more (−1.0 to −1.5); the cash-secured put's worst was −0.29 of its strike.

### What was tried and dropped

The goal was the smallest set of models that each earn their place.
Each of these was built, run on the same walk-forward and backtest, and removed:

| Tried | Result | Why it went |
|---|---|---|
| Two-state Gaussian HMM (Baum-Welch, filtered state probabilities), as a gate | the states split calm from elevated vol (41-44% of sessions elevated); gating on them helped some strategies and hurt others | the CUSUM gate is simpler and better everywhere |
| Bayesian online change-point detection (BOCPD) | small effect on the backtest | no gain over the CUSUM |
| HAR-IV with regime interactions, and a fast-refit HAR-IV | no QLIKE gain over HAR-IV | implied vol already carries the regime |
| Ridge and gradient-boosted selectors choosing a strategy per entry | Sharpe near 0, bootstrap p of beating static 0.9 to 1.0 | they learned noise |
| Ranking by the forecast's expected P&L | worse than every static strategy (p 0.78 to 0.99); the information coefficient was negative (cash-secured put −0.49, put credit spread −0.45, strangle −0.23) | the expected return ranks trades backwards (below) |
| Gating on the variance risk premium (implied over forecast) | hurt | same reason |
| A fast CUSUM baseline (EWMA 0.94, mean age 17 sessions) | helped in 2018-2021 only | it forgives a slow build-up |
| A CUSUM on surprises against the HAR forecast | worse than against the EWMA | the forecast absorbs the shock it should flag |

Why the expected P&L ranks backwards: returns rise with the level of implied vol, not with its premium over the forecast.
The lowest-premium fifth of entries (mean implied vol 27.8%) earned the most and the highest-premium fifth (17.2%) lost.
A high premium over the forecast mostly marks calm markets whose vol is about to rise, the case the forecast misses.
So the tab keeps the forecast for P(profit) and the tail, where it is calibrated, and never recommends by expected value.

### Intraday data

Robinhood's 1-minute bars (73 sessions in the lake) were tested as a faster input.
5-minute realized variance tracks the daily Garman-Klass estimate closely (correlation 0.94 to 0.97 on the ETFs) and predicts the next five sessions' variance a little better on the ETFs (R² 0.55 to 0.58 against 0.49), and worse on SNDK.
On November 5 SMH and SNDK passed twice their daily forecast by 09:34 (the gap at the open), SPY by 11:09.
With only 73 sessions there is no stress episode to validate an intraday alarm on, so it is not in the product.
The test turned up a bug, now fixed: minute bars are raw prices, so a split read as a huge overnight gap; `core.volatility.realized_variance(..., daily=)` now takes the overnight return from the split-adjusted daily bars.

## 7. Limits of the evidence

- **Stylized prices.** Every past price comes from today's smile shape and today's spreads; skew dynamics, term structure and wider spreads in a crash are not modeled. Collecting a daily chain snapshot (section 8) is what would replace this.
- **Overlap and few episodes.** Trades overlap four deep, and the sample holds six named stress episodes, two of them (2020, 2022) carrying most of the gate's gain. The bootstrap accounts for the overlap, not for the small number of regimes.
- **A chosen baseline.** The detector's 63-session baseline was picked after comparing several speeds on the same sample; the gain holds in both halves of it.
- **Index evidence only.** The backtest covers SPY and QQQ; single stocks get the forecast and the gate but no backtest (section 1). The detector was slow on the chip names in 2026.
- **Timing conventions.** Sessions to expiry count weekdays (exchange holidays are not taken out). The vol pipeline's champion forecasts sessions t+2 to t+22 (the engine's one-session lag); the screen uses it as the next 21 sessions.
- **Zero drift.** The outlook assumes the forward as the mean, which made the call credit spread look better than it did in a nine-year bull market.

## 8. Commands

```bash
just options-snapshot SPY QQQ SMH      # fetch and save today's chains (read-only Robinhood token, needs `aws login`)
just options-research                  # rerun the research above (about 4 s with the lake cache warm)
.venv/bin/python scripts/options_demo_fixtures.py   # the synthetic data behind the static demo's Options tab
```

The research reads the latest saved SPY and QQQ chains for the calibration and writes `data/cache/options/research/research.json`, which the Backtest & research view serves.
The demo fixtures run the same code on a simulated market; none of their numbers come from real markets or a real account.

Natural next steps, each a production change for the owner to deploy: a daily chain-snapshot collector in the pipeline, so the backtest can move to real option prices as history builds up; and option positions in the weekly risk check (`risk_limits.toml`), which today sees stock and cash only.
