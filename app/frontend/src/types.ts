// Shape of the JSON DTOs returned by the FastAPI backend (app/backend).

export interface Holdings {
  as_of: string;
  market_value: number;
  cash: number;
  n_positions: number;
  weights: Record<string, number>;          // shares of the account value; CASH included, shorts negative
  unrealized_pnl: Record<string, number | null>;   // null when the cost basis is unknown
  missing_prices: string[];
}

/** How positions.csv relates to the Robinhood account (app/backend/positions_sync.py). Times are ISO, UTC. */
export interface PositionsSync {
  auto: boolean;                 // automatic sync on (PM_POSITIONS_AUTO_SYNC=1)
  max_age_hours: number;
  synced_at: string | null;      // last successful sync from Robinhood
  edited_since_sync: boolean;    // the file was written by something else after that
  file_modified: string | null;
  next_sync: string | null;
  error: string | null;          // why the last sync failed, with how to fix it
}

export interface RiskSummary {
  lookback_days: number;
  n_obs: number;
  annualized_return_pct: number | null;
  annualized_vol_pct: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown_pct: number | null;
  var_95_pct: number | null;
  cvar_95_pct: number | null;
  beta_to_spy: number | null;
  error?: string;
}

export interface FrontierPoint {
  achieved_return_pct: number;
  achieved_vol_pct: number;
  sharpe: number | null;
  weights: Record<string, number>;
}

export interface FrontierMarker {
  return_pct: number;
  vol_pct: number;
  sharpe: number | null;
  weights: Record<string, number>;
}

export interface Frontier {
  lookback_days: number;
  n_points: number;
  frontier: FrontierPoint[];
  markers: Record<string, FrontierMarker>;
  current: { return_pct: number; vol_pct: number } | null;
  error?: string;
}

export interface FileMeta {
  name: string;
  size: number;
  modified: number;
}

export interface FileContent {
  name: string;
  content: string;
}

export interface AgentResult {
  answer: string;
  file: string | null;
  tools_used: string[];
  steps: number;
}

// ---- Volatility tab (/api/vol/*) ------------------------------------
// Every vol is annualized, in percent. A forecast made at session t covers
// sessions t+1 .. t+horizon.

export interface VolLiveScore {
  qlike: number;              // all scored sessions
  n: number;                  // forecasts whose horizon has passed
  sessions: number;
  qlike_window: number | null; // the last `live_window` sessions
  sessions_window: number;
}

export interface VolModel {
  name: string;       // ewma, har_stock, har_shrunk, har_sector
  is_champion: boolean;
  is_baseline: boolean;
  qlike_backtest: number;
  live: VolLiveScore | null;
}

export interface VolRow {
  symbol: string;
  name: string;
  sector: string;
  weight: number | null;          // share of the account, negative for shorts
  forecast: number | null;        // champion, next `horizon` sessions
  ewma: number | null;
  as_of: string | null;
  realized_date: string | null;
  realized_1d: number | null;
  realized_1w: number | null;
  realized_1m: number | null;
  vs_1m: number | null;           // forecast / realized_1m - 1
  qlike: number | null;           // champion's backtest QLIKE on this symbol
  qlike_ewma: number | null;
}

export interface VolOverview {
  horizon: number;           // H: the forecast covers sessions t+1+lag .. t+lag+H
  lag: number;               // 1: trade at the next session's close (docs/portfolio-engine.md)
  horizons: number[];        // horizons with published forecasts or a backtest
  data_date: string | null;
  forecast_date: string | null;
  loaded_at: string;
  champion: { variant: string; model_name: string; model_version: string } | null;
  models: VolModel[];
  backtest: { run_id: string | null; start: string | null; end: string | null };
  rows: VolRow[];
  held_outside_universe: string[];
  live_daily: { as_of: string; [variant: string]: string | number | null }[];  // mean QLIKE per session
  live_window: number;
}

/** One session: realized vol plus "backtest:<model>" and "published:<variant>" forecasts. */
export interface VolPoint {
  date: string;
  realized_1d: number | null;
  realized_next: number | null;
  [series: string]: string | number | null;
}

export interface VolTicker {
  symbol: string;
  name: string;
  sector: string;
  horizon: number;
  lag: number;
  champion: string | null;
  qlike: Record<string, number>;
  points: VolPoint[];
}

// ---- Optimizer tab (/api/engine/*) ----------------------------------
// Weights are fractions of the account (negative = short). Returns and vols
// are fractions too; *_ann are annualized.

export interface EngineSpec {
  universe: { mode: "held" | "sectors" | "all"; sectors: string[]; top_n: number | null; include_held: boolean };
  horizon: number;
  vol_model: string;
  corr_model: string;
  return_model: string;
  gamma: number;
  constraints: { kind: "long_short" | "long_only"; gross: number; net_min: number; net_max: number; max_weight: number };
  as_of: string | null;
}

export interface EngineOptions {
  models: { vol: Record<string, string>; corr: Record<string, string>; returns: Record<string, string> };
  horizons: number[];
  sectors: string[];
  default: EngineSpec;
  data_date: string;
  loaded_at: string;
  note: string;
}

export interface EngineRow {
  symbol: string;
  sector: string | null;
  prev: number;
  target: number;
  trade: number;
  risk_share: number | null;   // share of the book's modeled variance
  vol_ann: number | null;
  mu: number | null;           // expected return over the window, in excess of cash
  gain: number | null;         // mu - gamma (Σ w_prev): the gain from buying at the current weights
  spread: number | null;
  frozen: boolean;
  reason: string;
}

export interface EngineCalibration {
  sessions: number;
  bias: number;   // realized / reported variance
  lo: number | null;
  hi: number | null;
}

export interface EngineDecision {
  note: string;
  spec: EngineSpec;
  summary: {
    as_of: string;
    horizon: number;
    status: string;
    names: number;
    gross: number;
    net: number;
    gross_before: number;
    net_before: number;
    expected_return: number;
    expected_return_ann: number;
    vol_ann: number;          // reported: the larger of the model and the flat-correlation check
    vol_ann_model: number;
    vol_ann_flat: number;
    turnover: number;
    cost: number;
    binding: string[];
  };
  rows: EngineRow[];
  risk_by_sector: { sector: string; share: number }[];
  provenance: Record<string, string>;
  dropped: Record<string, string[]>;
  frozen: string[];
  risk_check: {
    live: Record<string, EngineCalibration>;
    backtest: Record<string, number>;
  };
  loaded_at: string;
}
