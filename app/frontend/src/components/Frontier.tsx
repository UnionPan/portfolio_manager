import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "../api";
import { useAsync } from "../useAsync";

// Bloomberg-ish terminal palette (warm amber on espresso).
const COL_FRONTIER = "#e6b329";   // amber
const COL_MARKER   = "#74b35a";   // green
const COL_CURRENT  = "#d9603a";   // burnt orange / oxblood
const COL_GRID     = "#3a3024";   // dim warm grid
const COL_AXIS     = "#c9b78f";   // parchment text on dark

export default function Frontier() {
  const { data, loading, error } = useAsync(() => api.frontier(25), []);

  if (loading) return <div className="panel"><h2>Efficient frontier</h2><div className="spinner">Tracing the efficient frontier…</div></div>;
  if (error) return <div className="panel"><h2>Efficient frontier</h2><div className="error">{error}</div></div>;
  if (!data) return null;
  if (data.error) return <div className="panel"><h2>Efficient frontier</h2><div className="error">{data.error}</div></div>;

  const curve = data.frontier.map((p) => ({ vol: p.achieved_vol_pct, ret: p.achieved_return_pct }));
  const markerPoints = Object.entries(data.markers).map(([name, m]) => ({
    name,
    vol: m.vol_pct,
    ret: m.return_pct,
  }));
  const current = data.current ? [{ vol: data.current.vol_pct, ret: data.current.return_pct }] : [];

  return (
    <div className="panel">
      <h2>Efficient frontier · Ledoit-Wolf</h2>
      <div className="chart-terminal">
        <div className="term-head">
          <span>FRONTIER ▸ {data.lookback_days}-DAY · {data.n_points} POINTS</span>
          <span>UNIT: % ANNUALIZED</span>
        </div>
        <ResponsiveContainer width="100%" height={320}>
          {/* A scatter chart, so every series is placed by its own (vol, ret): in a ComposedChart the
              scatter points did not share the line's numeric x scale. The frontier is a scatter drawn as a line. */}
          <ScatterChart margin={{ top: 4, right: 18, bottom: 22, left: 6 }}>
            <CartesianGrid stroke={COL_GRID} strokeDasharray="2 4" />
            <XAxis
              type="number" dataKey="vol" name="Volatility" unit="%"
              stroke={COL_AXIS} tick={{ fill: COL_AXIS, fontSize: 10 }}
              label={{ value: "ANN. VOL (%)", position: "bottom", fill: COL_AXIS, fontSize: 10, letterSpacing: 1 }}
            />
            <YAxis
              type="number" dataKey="ret" name="Return" unit="%"
              stroke={COL_AXIS} tick={{ fill: COL_AXIS, fontSize: 10 }}
              label={{ value: "RETURN (%)", angle: -90, position: "insideLeft", fill: COL_AXIS, fontSize: 10, letterSpacing: 1 }}
            />
            <Tooltip
              contentStyle={{ background: "#0c0a06", border: `1px solid ${COL_GRID}`, color: COL_AXIS, fontFamily: "ui-monospace, Menlo, monospace", fontSize: 11 }}
              cursor={{ stroke: COL_AXIS, strokeDasharray: "2 3" }}
              formatter={(v: number) => `${v}%`}
            />
            <Legend verticalAlign="top" height={26}
                    wrapperStyle={{ color: COL_AXIS, fontSize: 11, fontFamily: "ui-monospace, Menlo, monospace" }} />
            <Scatter
              data={curve} name="Frontier" fill={COL_FRONTIER} line={{ stroke: COL_FRONTIER, strokeWidth: 1.6 }}
              shape={() => <g />} legendType="line" isAnimationActive={false}
            />
            <Scatter data={markerPoints} name="Max-Sharpe / Min-Var" fill={COL_MARKER} isAnimationActive={false} />
            {current.length > 0 && (
              <Scatter data={current} name="Current" fill={COL_CURRENT} isAnimationActive={false} />
            )}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="chart-note">
        amber = frontier · green = max-Sharpe / min-variance optima · orange = your current weights.
        Upper-left is more efficient (more return per unit of risk).
      </p>
    </div>
  );
}
