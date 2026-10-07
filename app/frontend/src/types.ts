// Shape of the JSON DTOs returned by the FastAPI backend (app/backend).

export interface Holdings {
  as_of: string;
  market_value: number;
  cash: number;
  n_positions: number;
  weights: Record<string, number>;
  unrealized_pnl: Record<string, number>;
  missing_prices: string[];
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
