import {
  CartesianGrid,
  Legend,
  Line,
  ComposedChart,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "../api";
import { useAsync } from "../useAsync";

export default function Frontier() {
  const { data, loading, error } = useAsync(() => api.frontier(25), []);

  if (loading) return <div className="spinner">Tracing the efficient frontier…</div>;
  if (error) return <div className="error">{error}</div>;
  if (!data) return null;
  if (data.error) return <div className="error">{data.error}</div>;

  const curve = data.frontier.map((p) => ({ vol: p.achieved_vol_pct, ret: p.achieved_return_pct }));
  const markerPoints = Object.entries(data.markers).map(([name, m]) => ({
    name,
    vol: m.vol_pct,
    ret: m.return_pct,
  }));
  const current = data.current ? [{ vol: data.current.vol_pct, ret: data.current.return_pct }] : [];

  return (
    <div className="panel">
      <h2>Efficient frontier (Ledoit-Wolf covariance)</h2>
      <ResponsiveContainer width="100%" height={420}>
        <ComposedChart margin={{ top: 10, right: 20, bottom: 30, left: 10 }}>
          <CartesianGrid stroke="#2a2f3a" />
          <XAxis
            type="number" dataKey="vol" name="Volatility"
            unit="%" stroke="#9aa3b2"
            label={{ value: "Annualized volatility (%)", position: "bottom", fill: "#9aa3b2" }}
          />
          <YAxis
            type="number" dataKey="ret" name="Return"
            unit="%" stroke="#9aa3b2"
            label={{ value: "Return (%)", angle: -90, position: "insideLeft", fill: "#9aa3b2" }}
          />
          <Tooltip
            contentStyle={{ background: "#181b22", border: "1px solid #2a2f3a", color: "#e6e8eb" }}
            formatter={(v: number) => `${v}%`}
          />
          <Legend />
          <Line
            data={curve} dataKey="ret" name="Frontier" stroke="#4f8cff"
            dot={false} strokeWidth={2} isAnimationActive={false}
          />
          <Scatter data={markerPoints} dataKey="ret" name="Max-Sharpe / Min-Var" fill="#3fb950" />
          {current.length > 0 && (
            <Scatter data={current} dataKey="ret" name="Current" fill="#f85149" />
          )}
        </ComposedChart>
      </ResponsiveContainer>
      <p className="muted">
        Green = max-Sharpe & min-variance optima; red = your current weights. Closer to the
        curve's upper-left is more efficient.
      </p>
    </div>
  );
}
