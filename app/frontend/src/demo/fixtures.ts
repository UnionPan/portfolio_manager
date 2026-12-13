// Synthetic demo data for the static GitHub Pages build (VITE_DEMO=1).
// None of these numbers come from a real portfolio.
import type {
  AgentResult,
  BookRisk,
  FileContent,
  FileMeta,
  Frontier,
  Holdings,
  PositionsSync,
  RiskSummary,
} from "../types";

// FactSet's classification, as the real universe catalog has it
const DEMO_SECTORS: Record<string, string> = { AAPL: "Electronic Technology", MSFT: "Technology Services", GOOGL: "Technology Services", AMZN: "Retail Trade", NVDA: "Electronic Technology", JPM: "Finance", XOM: "Energy Minerals", QQQ: "Miscellaneous" };
const DEMO_VOL: Record<string, number> = { AAPL: 0.27, MSFT: 0.24, NVDA: 0.48, JPM: 0.22, AMZN: 0.31, GOOGL: 0.28, XOM: 0.25, QQQ: 0.21 };
const DEMO_RISK: Record<string, number> = { AAPL: 0.16, MSFT: 0.12, NVDA: 0.25, JPM: 0.08, AMZN: 0.12, GOOGL: 0.1, XOM: 0.07, QQQ: 0.1 };
// the book's exposure as shares of the account value, shared by every demo tab. QQQ is the Options
// tab's short put (2 QQQ 560P), held as the stock it moves like: delta 39.6 shares x 620.79 = 24,557
export const DEMO_W: Record<string, number> = { AAPL: 0.182, MSFT: 0.164, NVDA: 0.148, JPM: 0.121, AMZN: 0.117, GOOGL: 0.109, XOM: 0.109, QQQ: 0.099 };

export const demoBookRisk: BookRisk = {
  as_of: "2026-07-02",
  horizon: 3,
  sigma: 0.018,
  sigma_ann: 0.165,
  names: Object.fromEntries(Object.keys(DEMO_W).map((s) => [s, {
    sector: DEMO_SECTORS[s], weight: DEMO_W[s], vol_ann: DEMO_VOL[s], risk_share: DEMO_RISK[s],
  }])),
  by_sector: Object.values(DEMO_SECTORS).reduce<BookRisk["by_sector"]>((acc, sector) => {
    if (acc[sector]) return acc;
    const members = Object.keys(DEMO_W).filter((s) => DEMO_SECTORS[s] === sector);
    const weight = members.reduce((a, s) => a + DEMO_W[s], 0);
    acc[sector] = { weight, gross: weight, risk_share: members.reduce((a, s) => a + DEMO_RISK[s], 0) };
    return acc;
  }, {}),
  not_modeled: {},
  beta_adjusted_net: 1.08,
  earnings: [{ symbol: "JPM", date: "2026-07-14", timing: "am", weight: 0.121 }],
  models: { vol: "HAR, sector-shrunk", corr: "QIS" },
};

export const demoPositionsSync: PositionsSync = {
  auto: false,
  max_age_hours: 5,
  synced_at: null,
  edited_since_sync: true,
  file_modified: "2026-07-02T20:05:00+00:00",
  next_sync: null,
  error: null,
};

export const demoHoldings: Holdings = {
  as_of: "2026-07-02",
  market_value: 248650,
  // the short put's premium is in the cash and its mark (10.99) is a liability; the weights' CASH is
  // what is left after its stock exposure, (14,630.5 − 2,198 − 24,557) / 248,650 = −4.9%
  cash: 14630.5,
  options_value: -2198,
  options_exposure: 24557,
  n_positions: 7,
  weights: { ...DEMO_W, CASH: -0.049 },
  unrealized_pnl: {
    AAPL: 6120.4,
    MSFT: 4890.1,
    NVDA: 11240.75,
    JPM: 1980.3,
    AMZN: -1240.6,
    GOOGL: 2310.85,
    XOM: -860.2,
  },
  day_change: { AAPL: 412.3, MSFT: -96.4, NVDA: 1180.2, JPM: 88.1, AMZN: -310.7, GOOGL: 145.9, XOM: -52.6, QQQ: 152.6 },
  day_pnl: 1519.4,
  sectors: DEMO_SECTORS,
  themes: { AAPL: "Mega-cap Platforms", MSFT: "Mega-cap Platforms", GOOGL: "Mega-cap Platforms", AMZN: "Mega-cap Platforms", NVDA: "Compute & Data-center Chips", JPM: "Banks & Capital Markets", XOM: "Energy", QQQ: "ETFs" },
  industries: { AAPL: "Telecommunications Equipment", MSFT: "Packaged Software", GOOGL: "Internet Software/Services", AMZN: "Internet Retail", NVDA: "Semiconductors", JPM: "Major Banks", XOM: "Integrated Oil", QQQ: "Investment Trusts Or Mutual Funds" },
  prices_date: "2026-07-02",
  missing_prices: [],
};

export const demoRisk: RiskSummary = {
  lookback_days: 365,
  n_obs: 251,
  annualized_return_pct: 21.4,
  annualized_vol_pct: 18.9,
  sharpe: 1.06,
  sortino: 1.48,
  max_drawdown_pct: -16.2,
  var_95_pct: -1.9,
  cvar_95_pct: -2.8,
  beta_to_spy: 1.08,
};

const frontierCurve = [
  [0.110, 0.065], [0.116, 0.084], [0.125, 0.102], [0.137, 0.120], [0.151, 0.138], [0.166, 0.156],
  [0.182, 0.175], [0.199, 0.190], [0.216, 0.206], [0.233, 0.220], [0.249, 0.232], [0.265, 0.243],
];

export const demoFrontier: Frontier = {
  as_of: "2026-07-02",
  horizon: 21,
  returns: "momentum",
  risk: "forecast",
  rf: 0.042,
  rf_source: "3-month T-bill (FRED DGS3MO), 2026-07-01",
  max_weight: 1,
  n_names: 8,
  frontier: frontierCurve.map(([vol, ret]) => ({ vol, ret })),
  min_variance: { vol: 0.11, ret: 0.065 },
  max_sharpe: { vol: 0.182, ret: 0.175, sharpe: 0.73 },
  cml: { sharpe: 0.73, line: [[0, 0.042], [0.305, 0.265]] },
  account: { vol: 0.209, ret: 0.165, leverage: 1.05, sharpe: 0.59 },     // 1.05x the mix, borrowing at rf
  mix: { vol: 0.199, ret: 0.159 },
  not_modeled: {},
  models: { vol: "HAR, sector-shrunk", corr: "QIS", returns: "12-1 momentum" },
};

const DEMO_MEMO_NAME = "2026-07-02-nvda-earnings-runup.md";
const DEMO_PROPOSAL_NAME = "2026-07-02-max-sharpe-25cap.md";

export const DEMO_MEMO = `# NVDA into the earnings run-up

*Demo memo: synthetic content generated for the static demo site.*

## Question

Is the portfolio's NVDA position (14.8%) appropriately sized ahead of the
July earnings print, given current implied volatility?

## Findings

- **Implied move**: options are pricing roughly a ±9% single-day move,
  above the trailing 4-quarter average realized move of ±7.1%.
- **Position contribution**: NVDA contributes an estimated 24% of total
  portfolio variance despite a 14.8% weight, the largest single risk
  contributor.
- **Correlation cluster**: NVDA, MSFT and GOOGL form a tight AI-capex
  cluster (pairwise correlation 0.62–0.71 over 90 days). Effective
  exposure to the theme is closer to 42% of the book.

## Recommendation

Hold the position but consider trimming 2–3% into strength before the
print, or hedging the cluster with a small QQQ put spread. The book's
Sharpe is currently driven disproportionately by one name's momentum.

*Generated by the research agent (demo fixture).*
`;

export const DEMO_PROPOSAL = `# Rebalance proposal: max-Sharpe, 25% position cap

*Demo proposal: synthetic content generated for the static demo site.*

## Objective

Move current weights toward the constrained max-Sharpe portfolio
(long-only, 25% single-position cap, cash floor 3%).

## Proposed trades

| Ticker | Current | Target | Δ | Action |
|--------|---------|--------|-----|--------|
| AAPL   | 18.2%   | 16.0%  | -2.2% | Trim |
| MSFT   | 16.4%   | 18.5%  | +2.1% | Add |
| NVDA   | 14.8%   | 12.5%  | -2.3% | Trim |
| JPM    | 12.1%   | 14.0%  | +1.9% | Add |
| AMZN   | 11.7%   | 11.0%  | -0.7% | Trim |
| GOOGL  | 10.9%   | 12.0%  | +1.1% | Add |
| XOM    | 10.9%   | 11.0%  | +0.1% | Hold |
| CASH   | 5.0%    | 5.0%   | 0.0%  | Hold |

## Expected effect

- Estimated Sharpe: 1.06 → 1.13 (ex-ante, Ledoit-Wolf covariance)
- Estimated annualized vol: 18.9% → 17.6%
- Largest single risk contributor drops from 24% to 18% of variance.

## Caveats

Ex-ante estimates are sensitive to the lookback window; turnover is ~10%,
so transaction costs are modest but nonzero.

*Generated by the rebalance agent (demo fixture).*
`;

export const demoMemos: FileMeta[] = [
  { name: DEMO_MEMO_NAME, size: DEMO_MEMO.length, modified: 1_782_000_000 },
];

export const demoProposals: FileMeta[] = [
  { name: DEMO_PROPOSAL_NAME, size: DEMO_PROPOSAL.length, modified: 1_782_003_600 },
];

export function demoMemo(name: string): FileContent {
  return { name, content: DEMO_MEMO };
}

export function demoProposal(name: string): FileContent {
  return { name, content: DEMO_PROPOSAL };
}

export const demoResearchResult: AgentResult = {
  answer:
    "Demo mode: the research agent runs locally against live market data. " +
    "This static demo shows a previously generated memo instead.",
  file: DEMO_MEMO_NAME,
  tools_used: [],
  steps: 0,
};

export const demoRebalanceResult: AgentResult = {
  answer:
    "Demo mode: the rebalance agent runs locally against your portfolio. " +
    "This static demo shows a previously generated proposal instead.",
  file: DEMO_PROPOSAL_NAME,
  tools_used: [],
  steps: 0,
};
