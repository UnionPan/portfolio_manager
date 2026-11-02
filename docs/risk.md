# Risk controls

Status: design approved on November 1, 2026, with the check weekly; built in the order of section 9.

One set of limits, used three ways:

1. A weekly check of the live book, Mondays at 09:00 ET, with an email when a hard limit is broken.
2. The engine's optimizer, so its proposals respect the same limits, and a "fix" that finds the smallest trades that clear a breach.
3. Stress tests: what historical episodes and chosen shocks would do to today's book, margin call included.

The engine still never places orders.
Robinhood stays read-only.

## 1. The limits

Weights are fractions of the account's equity (net liquidation value), as everywhere in the engine.
Each limit has a warning level, shown on the dashboard, and a hard level, which also emails.
The levels below are targets, so today's book is in breach of most of them, and the first report proposes the trades to get inside.

| Limit | Definition | Warn | Hard | Book on Nov 1 |
|---|---|---|---|---|
| Margin cushion | The uniform drop in every stock price at which equity falls below Robinhood's maintenance requirement | below 30% | below 20% | 7.8% |
| Gross exposure | Σ\|position value\| / equity | 1.3× | 1.5× | 2.46× |
| Largest name | \|value\| / equity | 20% | 25% | 48% (SNDK) |
| Largest theme | Σ\|value\| over the theme / equity ([themes.md](themes.md)) | 40% | 50% | 95% (Memory & Storage) |
| Forecast vol | Annualized, 21-session horizon: the vol champion's forecasts with the engine's QIS correlation | 45% | 60% | 129% |
| Expected shortfall | 97.5%, one session, as a share of equity (section 4) | 6% | 8% | first report |
| Drawdown | Equity below its running peak, deposits and withdrawals removed (dashboard only) | 15% | 25% | not yet |
| Market beta | Σ wᵢβᵢ, each name's beta to SPY over one year of daily returns | 1.3 | 1.6 | 7.35 |

The levels live in `risk_limits.toml` at the repo root, versioned like `pipeline/universe.csv`; the dashboard and the cloud job both read it.
A limit can be switched off by leaving its levels out.

### The margin cushion

Robinhood publishes each stock's maintenance ratio mᵢ on its public instruments endpoint (`api.robinhood.com/instruments/?symbol=SNDK` gives 0.45), no login needed.
With long weights wᵢ, the positions are worth E·Σwᵢ, the loan is E·(Σwᵢ − 1), and the requirement is E·Σmᵢwᵢ.
After every price falls by x, the account is in a call when (1 − x)·Σ(1 − mᵢ)wᵢ < Σwᵢ − 1.
So the cushion is c = 1 − (Σwᵢ − 1) / Σ(1 − mᵢ)wᵢ, and "cushion ≥ c" is a linear constraint on w, which the optimizer can hold exactly.
On November 1: positions $84,488, loan $50,098, requirement $30,120 against equity $34,390, cushion 7.8%.
The memory names alone falling 21%, everything else flat, also reaches a call; the stress tests report such concentrated cases.
Robinhood can add concentration surcharges that the published ratios leave out, so the true cushion can only be smaller; the dashboard says so next to the number.

## 2. Data

GCP can't log in to Robinhood (the session lives in AWS), so the weekly check needs the account handed to it.
The AWS job `account_snapshot` (Mondays 07:00 ET) overwrites one small file, `account/latest.json`, which the mirror copies to GCS: cash (negative for a margin loan), total and equity value, buying power, and each position's quantity, average cost and maintenance ratio.
Positions come from the pipeline's Robinhood MCP session; ratios from the public instruments endpoint.
Only the default account is read, and only its number's last four digits are kept.

No history is kept.
The dashboard reads the account live, Robinhood keeps the equity history, and the dashboard's paper ledger is the track record.
So the drawdown limit is the dashboard's alone, from Robinhood's equity history and transfers; the weekly email leaves it out.

## 3. The weekly check (GCP job `risk-check`, Mondays 09:00 ET)

09:00 ET is the engine's decision time (portfolio-engine.md, section 1), so the check sees the book as of Monday 07:00, priced at Friday's close, before the week's first session; the morning mirror has landed by then.
The job:

1. reads `account/latest.json` (and refuses one older than a day), prices, the vol champion and correlations through the engine;
2. computes every limit, the stress tests (section 5) and, when a hard limit is broken, the fix (section 6);
3. writes one row per limit and per scenario to a `risk_reports` table in BigQuery, so every check is kept;
4. emails through the GCP project's single alert channel (the one address in terraform.tfvars), by a log-based alert on a structured log entry the job writes.

An email goes out each Monday that a hard limit is broken.
It names the broken limits, their values and the top trades of the fix; the full report is on the dashboard.

The job runs in its own image (the engine needs cvxpy, which the vol-train image does not have), built and deployed like `vol-train`.

## 4. Expected shortfall

Filtered historical simulation: each held name's daily returns over the last two years, each rescaled by today's forecast vol over the vol forecast at that date, applied to today's weights.
ES at 97.5% is the mean loss over the worst 2.5% of those scenarios.
A name with less history uses the scenarios it has, and its theme's average where it has none; the report lists those names.
The same scenarios make the optimizer's ES constraint (Rockafellar-Uryasev, linear in w).

## 5. Stress tests

Historical episodes, each name's cumulative total return over the window applied to today's book:

| Episode | Window |
|---|---|
| Covid crash | 2020-02-19 to 2020-03-23 |
| 2022 rate shock | 2022-01-03 to 2022-10-12 |
| Yen carry unwind | 2024-07-10 to 2024-08-05 |
| DeepSeek selloff | 2025-01-24 to 2025-01-27 |
| Tariff shock | 2025-04-02 to 2025-04-08 |

A name that did not trade during an episode (SNDK listed in February 2025, for example) takes its theme's average return over the window, then its FactSet sector's, then SPY's times its beta; the report marks every proxied name.

Chosen shocks: the market −10% (each name by its beta), each held theme −25% alone, the largest name −40% alone.

For every scenario the report shows the P&L, equity after, the margin cushion after, and whether it ends in a margin call.

## 6. The optimizer and the fix

The limits become constraints of the engine's problem (portfolio-engine.md, section 3), each convex: gross, names and themes are linear, the margin cushion is linear (section 1), ES is linear with auxiliary variables, forecast vol is a second-order cone, beta is linear.
Optimizer proposals then respect the hard limits by construction.

The fix answers "what is the least I can trade to be back inside every hard limit":

minimize Σᵢ sᵢ\|wᵢ − w⁻ᵢ\| + κ Σᵢ \|wᵢ − w⁻ᵢ\|  subject to every hard limit,

with sᵢ the half-spread from the 5-minute quotes and κ a small turnover penalty that prefers fewer, larger trades.
By default it only trims existing positions (no new names, no buys), and sale proceeds pay down the margin loan.
It returns a trade list in shares and dollars, with the limit each trade serves.

## 7. The dashboard

A Risk tab:

- each limit with its value, warning and hard levels, and the room left, live from the dashboard's prices;
- the stress table;
- the fix's trade list when a hard limit is broken;
- the weekly report's time, and a note when the live view and that report disagree.

## 8. Next: the intraday margin watch

The 5-minute quote collector on AWS recomputes the margin cushion and gross exposure from the account (read live through the same session) and its quotes, and emails when the cushion falls below its hard level during the session.
It reuses section 1's formula; nothing else runs intraday.
It runs on AWS, so its email goes to the AWS alert address (yp1170@nyu.edu), unlike the weekly report's.
It comes after the weekly check is in place.

## 9. Build order

1. `core/engine/limits.py`: the limits file, every measure and the checks, with tests on hand-computed books.
2. The account file (`account/latest.json`).
3. Stress tests and ES.
4. The constraints in the optimizer, and the fix.
5. The weekly `risk-check` job, `risk_reports`, the email.
6. The Risk tab.
7. The intraday margin watch.

Each step is tested and usable on its own.
Steps 1 and 2 are done: `GET /api/engine/limits` checks the live book against the file (the Risk tab, step 6, will show it), and the account file is written once deployed.

## Open questions

- Whether the fix may also buy, for example a hedge, or only trims (the default).
- Short positions: none today; the margin formula above is for longs, and shorts would add their own requirement.
