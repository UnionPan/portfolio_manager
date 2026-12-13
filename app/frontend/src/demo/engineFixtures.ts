// Synthetic Optimizer-tab data for the static demo build (VITE_DEMO=1).
// None of these numbers come from real markets or a real book.
import type { EngineDecision, EngineOptions, EngineRow, EngineSpec } from "../types";
import { DEMO_W } from "./fixtures";

const DEFAULT_SPEC: EngineSpec = {
  universe: { mode: "held", sectors: [], top_n: null, include_held: true },
  horizon: 3,
  vol_model: "champion",
  corr_model: "qis",
  return_model: "implied_book",
  gamma: 5,
  constraints: { kind: "long_short", gross: 1.5, net_min: 0, net_max: 1, max_weight: 0.15 },
  as_of: null,
};

export const demoEngineOptions: EngineOptions = {
  models: {
    vol: {
      champion: "the registered champion, as served (HAR with its pooling for past dates)",
      har_shrunk: "HAR per stock, shrunk toward its sector (refit monthly)",
      har_sector: "HAR, one regression per sector (refit monthly)",
      ewma: "RiskMetrics EWMA, the baseline",
      trailing: "trailing 1-year sample variance (the pre-engine method)",
    },
    corr: {
      qis: "nonlinear shrinkage (QIS), 1 year",
      ledoit_wolf: "Ledoit-Wolf linear shrinkage, 1 year",
      sector_factor: "market + sector factor model, 1 year",
    },
    returns: {
      implied_book: "implied by your current book: optimal as it is at gamma 5; lower gamma adds risk, higher trims it",
      zero: "zero: pure risk management (tends toward cash)",
      momentum: "12-1 month momentum alpha (Grinold; IC from its own track record up to the decision date)",
    },
  },
  horizons: [1, 3, 5, 10, 21],
  sectors: ["Electronic Technology", "Energy Minerals", "Finance", "Miscellaneous", "Retail Trade", "Technology Services"],
  default: DEFAULT_SPEC,
  data_date: "2026-10-06",
  loaded_at: "2026-10-07T13:05:00+00:00",
  note: "Proposal only: nothing is sent to a broker. Review it, then trade it yourself if you agree.",
};

const BOOK: [string, string, number, number][] = [
  // symbol, sector, proposed weight, vol (annualized); the current weight is the demo book's (DEMO_W)
  ["AAPL", "Electronic Technology", 0.15, 0.26],
  ["MSFT", "Technology Services", 0.15, 0.24],
  ["NVDA", "Electronic Technology", 0.141, 0.48],
  ["JPM", "Finance", 0.124, 0.22],
  ["AMZN", "Retail Trade", 0.118, 0.31],
  ["GOOGL", "Technology Services", 0.112, 0.29],
  ["XOM", "Energy Minerals", 0.115, 0.25],
  ["QQQ", "Miscellaneous", 0.06, 0.21],
];
const GROSS_NOW = Object.values(DEMO_W).reduce((a, w) => a + Math.abs(w), 0);

export function demoEngineDecision(spec: EngineSpec): EngineDecision {
  const cap = spec.constraints.max_weight;
  const rows: EngineRow[] = BOOK.map(([symbol, sector, proposed, vol]) => {
    const prev = DEMO_W[symbol];
    const target = Math.min(proposed, cap);
    const trade = target - prev;
    const reason = prev > cap ? `trim to the ${Math.round(cap * 100)}% limit`
      : Math.abs(trade) < 5e-4 ? "hold: already where the model wants it"
      : `${trade > 0 ? "add" : "trim"}: rebalances risk after the other trades`;
    return { symbol, sector, prev, target, trade, risk_share: target * vol / 0.29 * 0.9, vol_ann: vol,
             mu: null, gain: 0, spread: 0.0004, frozen: false, reason };
  });
  const gross = rows.reduce((a, r) => a + Math.abs(r.target), 0);
  return {
    note: demoEngineOptions.note,
    spec,
    summary: {
      as_of: "2026-10-06", horizon: spec.horizon, status: "optimal", names: rows.length,
      gross, net: gross, gross_before: GROSS_NOW, net_before: GROSS_NOW,
      expected_return: 0.0021, expected_return_ann: 0.178,
      vol_ann: 0.184, vol_ann_model: 0.171, vol_ann_flat: 0.184,
      turnover: rows.reduce((a, r) => a + Math.abs(r.trade), 0), cost: 0.00003,
      binding: [`|weight| <= ${Math.round(cap * 100)}%`],
    },
    rows,
    risk_by_sector: [
      { sector: "Electronic Technology", share: 0.41 },
      { sector: "Technology Services", share: 0.26 },
      { sector: "Retail Trade", share: 0.1 },
      { sector: "Finance", share: 0.09 },
      { sector: "Energy Minerals", share: 0.08 },
      { sector: "Miscellaneous", share: 0.06 },
    ],
    provenance: {
      vol: "har_shrunk fit on data to 2026-09-04 (target window t+2..t+4)",
      corr: "qis on 252 sessions to 2026-10-06",
      returns: "implied by your current book (delta 5.0)",
      data: "through 2026-10-06 (synthetic demo)",
    },
    dropped: {},
    frozen: [],
    risk_check: { backtest: { book: 0.92, gmv_long_only: 1.10, gmv_long_short: 1.55 } },
    loaded_at: demoEngineOptions.loaded_at,
  };
}
