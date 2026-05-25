import { api } from "../api";
import type { RiskSummary } from "../types";
import { useAsync } from "../useAsync";

const fmt = (x: number | null, suffix = "") => (x == null ? "—" : `${x}${suffix}`);

const METRICS: { key: keyof RiskSummary; label: string; suffix?: string }[] = [
  { key: "annualized_return_pct", label: "Annualized return", suffix: "%" },
  { key: "annualized_vol_pct", label: "Annualized vol", suffix: "%" },
  { key: "sharpe", label: "Sharpe" },
  { key: "sortino", label: "Sortino" },
  { key: "max_drawdown_pct", label: "Max drawdown", suffix: "%" },
  { key: "var_95_pct", label: "VaR 95%", suffix: "%" },
  { key: "cvar_95_pct", label: "CVaR 95%", suffix: "%" },
  { key: "beta_to_spy", label: "Beta to SPY" },
];

export default function Risk() {
  const { data, loading, error } = useAsync(() => api.risk(365), []);

  if (loading) return <div className="spinner">Computing risk metrics…</div>;
  if (error) return <div className="error">{error}</div>;
  if (!data) return null;
  if (data.error) return <div className="error">{data.error}</div>;

  return (
    <div className="panel">
      <h2>Risk summary — last {data.lookback_days} days ({data.n_obs} obs)</h2>
      <div className="metrics">
        {METRICS.map((m) => (
          <div className="metric" key={m.key}>
            <div className="label">{m.label}</div>
            <div className="value">{fmt(data[m.key] as number | null, m.suffix)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
