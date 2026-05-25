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
