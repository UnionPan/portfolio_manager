import { api } from "../api";
import type { RiskSummary } from "../types";
import { useAsync } from "../useAsync";
import { num, pct } from "./format";

const METRICS: { key: keyof RiskSummary; label: string; title: string; format: (x: number | null) => string }[] = [
  { key: "annualized_return_pct", label: "Return / yr", title: "Annualized return", format: (x) => pct(x) },
  { key: "annualized_vol_pct", label: "Vol / yr", title: "Annualized volatility", format: (x) => pct(x) },
  { key: "sharpe", label: "Sharpe", title: "Annualized return over volatility (no risk-free rate)", format: (x) => num(x) },
  { key: "sortino", label: "Sortino", title: "Annualized return over downside volatility", format: (x) => num(x) },
  { key: "max_drawdown_pct", label: "Max DD", title: "Max drawdown: the largest fall from a peak", format: (x) => pct(x) },
  { key: "beta_to_spy", label: "Beta SPY", title: "Beta to SPY: sensitivity to the S&P 500", format: (x) => num(x) },
  { key: "var_95_pct", label: "VaR 1d", title: "95% value at risk: the daily loss exceeded on 5% of days", format: (x) => pct(x, 2) },
  { key: "cvar_95_pct", label: "CVaR 1d", title: "95% expected shortfall: the average loss on the 5% worst days", format: (x) => pct(x, 2) },
];

/** What today's weights would have done over the past year (a replay, not the account's history). */
export default function Risk() {
  const { data, loading, error } = useAsync(() => api.risk(365), []);

  if (loading) return <div className="panel"><div className="spinner">Computing risk metrics…</div></div>;
  if (error) return <div className="panel"><h2>Risk</h2><div className="error">{error}</div></div>;
  if (!data) return null;
  if (data.error) return <div className="panel"><h2>Risk</h2><div className="error">{data.error}</div></div>;

  return (
    <div className="panel ov-risk">
      <h2>Risk · today's book over the past year</h2>
      <div className="ov-risk-grid">
        {METRICS.map((m) => {
          const x = data[m.key] as number | null;
          const tone = m.key === "max_drawdown_pct" || m.key.startsWith("var") || m.key.startsWith("cvar") ? "neg"
            : m.key === "annualized_return_pct" && x != null ? (x >= 0 ? "pos" : "neg") : "";
          return (
            <div className="ov-stat" key={m.key} title={m.title}>
              <div className="label">{m.label}</div>
              <div className={`value ${tone}`}>{m.format(x)}</div>
            </div>
          );
        })}
      </div>
      <p className="chart-note">
        Today's weights replayed over the last {data.n_obs} sessions: what this book would have done, not the account's
        actual P&amp;L. The Optimizer tab has the forward-looking risk.
      </p>
    </div>
  );
}
