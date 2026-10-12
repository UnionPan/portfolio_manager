import { useEffect, useState } from "react";
import { CartesianGrid, LabelList, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";

import { api } from "../api";
import type { Frontier as FrontierData, FrontierParams, FrontierReturns, FrontierRisk } from "../types";

// Bloomberg-ish terminal palette (warm amber on espresso).
const COL_FRONTIER = "#e6b329";
const COL_MARKER = "#74b35a";
const COL_ACCOUNT = "#e0663f";
const COL_LINE = "#c9b78f";
const COL_BORROW = "#d9603a";
const COL_GRID = "#3a3024";
const COL_AXIS = "#c9b78f";
const MONO = "ui-monospace, Menlo, monospace";

const STORAGE_KEY = "overview.frontier";
const DEFAULTS: FrontierParams = { returns: "momentum", risk: "forecast", lookback: 252, max_weight: 1, rf: null, borrow: null };
const RETURNS: [FrontierReturns, string, string][] = [
  ["momentum", "Momentum", "12-1 momentum, sized by its measured IC: the one signal with an edge, and a small one"],
  ["implied", "Your views", "What your current book implies you expect (reverse optimization)"],
  ["historical", "Historical", "Each name's plain average return over the lookback: mostly last year's winners"],
  ["zero", "None", "No view: every name earns the risk-free rate, so only the minimum-variance mix is meaningful"],
];
const RISK: [FrontierRisk, string, string][] = [
  ["forecast", "Forecast", "HAR volatilities x QIS correlations, the engine's default (checked live every day)"],
  ["historical", "Historical", "Trailing 1-year volatility x Ledoit-Wolf correlations"],
];
const LOOKBACKS: [number, string][] = [[63, "3m"], [126, "6m"], [252, "1y"], [504, "2y"], [756, "3y"]];

function readParams(): FrontierParams {
  try {
    return { ...DEFAULTS, ...JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}") };
  } catch {
    return DEFAULTS;
  }
}

/** Evenly spaced round ticks covering [lo, hi]. */
function ticks(lo: number, hi: number, count = 5): number[] {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let t = Math.floor(lo / step) * step; t <= hi + 1e-9; t += step) out.push(Number(t.toFixed(6)));
  if (out[out.length - 1] < hi) out.push(out[out.length - 1] + step);
  return out;
}

const pct = (x: number, digits = 0) => `${x < 0 ? "−" : ""}${Math.abs(x * 100).toFixed(digits)}%`;

function RateInput({ label, value, auto, onChange, title }: {
  label: string; value: number | null; auto: string; onChange: (v: number | null) => void; title: string;
}) {
  const [text, setText] = useState(value == null ? "" : (value * 100).toFixed(2));
  useEffect(() => setText(value == null ? "" : (value * 100).toFixed(2)), [value]);
  const commit = () => {
    const v = text.trim() === "" ? null : Number(text) / 100;
    if (v == null || Number.isFinite(v)) onChange(v);
  };
  return (
    <label className="fr-rate" title={title}>
      <span>{label}</span>
      <input inputMode="decimal" value={text} placeholder={auto} onChange={(e) => setText(e.target.value)}
             onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
      <span className="muted">%</span>
    </label>
  );
}

/** The efficient frontier of the names you hold, from the engine's forecasts, with your account on it. */
export default function Frontier() {
  const [params, setParams] = useState<FrontierParams>(readParams);
  const [cap, setCap] = useState(params.max_weight);       // the slider moves freely; requests follow on release
  const [data, setData] = useState<FrontierData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(true);

  const set = (patch: Partial<FrontierParams>) => setParams((p) => ({ ...p, ...patch }));

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(params));
    } catch {
      /* private mode */
    }
    let live = true;
    setBusy(true);
    const timer = window.setTimeout(() => {
      api.frontier(params)
        .then((d) => { if (live) { setData(d); setError(null); } })
        .catch((e: Error) => { if (live) setError(e.message); })
        .finally(() => { if (live) setBusy(false); });
    }, 250);
    return () => { live = false; window.clearTimeout(timer); };
  }, [params]);

  const controls = (
    <div className="fr-controls">
      <div className="fr-row">
        <span className="fr-label">Returns</span>
        <div className="chips">
          {RETURNS.map(([k, label, title]) => (
            <button key={k} className={`chip ${params.returns === k ? "on" : ""}`} title={title} onClick={() => set({ returns: k })}>{label}</button>
          ))}
        </div>
        {params.returns === "historical" && (
          <div className="chips" aria-label="lookback">
            {LOOKBACKS.map(([n, label]) => (
              <button key={n} className={`chip range ${params.lookback === n ? "on" : ""}`} onClick={() => set({ lookback: n })}>{label}</button>
            ))}
          </div>
        )}
      </div>
      <div className="fr-row">
        <span className="fr-label">Risk</span>
        <div className="chips">
          {RISK.map(([k, label, title]) => (
            <button key={k} className={`chip ${params.risk === k ? "on" : ""}`} title={title} onClick={() => set({ risk: k })}>{label}</button>
          ))}
        </div>
        <label className="fr-cap" title="The most any one name may hold, as a share of the portfolio">
          <span className="fr-label">Max per name</span>
          <input type="range" min={0.05} max={1} step={0.05} value={cap}
                 onChange={(e) => setCap(Number(e.target.value))}
                 onPointerUp={() => set({ max_weight: cap })} onKeyUp={() => set({ max_weight: cap })} />
          <span className="fr-cap-value">{pct(cap)}</span>
        </label>
      </div>
      <div className="fr-row">
        <RateInput label="Risk-free" value={params.rf} onChange={(rf) => set({ rf })}
                   auto={data ? (data.rf * 100).toFixed(2) : "auto"}
                   title={`What cash earns with no risk. Empty: ${data?.rf_source ?? "the 3-month T-bill yield"}`} />
        <RateInput label="Margin rate" value={params.borrow} onChange={(borrow) => set({ borrow })}
                   auto={data ? (data.borrow * 100).toFixed(2) : "= risk-free"}
                   title="What your broker charges on borrowed money: the cost of the account's margin and of the line beyond the max-Sharpe point" />
      </div>
    </div>
  );

  const body = (() => {
    if (error) return <div className="error">{error}</div>;
    if (!data) return <div className="spinner">Tracing the efficient frontier…</div>;
    const toPts = (xs: { vol: number; ret: number }[]) => xs.map((p) => ({ vol: p.vol * 100, ret: p.ret * 100 }));
    const curve = toPts(data.frontier);
    const lend = data.cml ? data.cml.lend.map(([v, r]) => ({ vol: v * 100, ret: r * 100 })) : [];
    const borrowLine = data.cml ? data.cml.borrow.map(([v, r]) => ({ vol: v * 100, ret: r * 100 })) : [];
    const tangent = data.max_sharpe ? [{ ...toPts([data.max_sharpe])[0], label: `Max Sharpe ${data.max_sharpe.sharpe?.toFixed(2)}` }] : [];
    const minVar = [{ ...toPts([data.min_variance])[0], label: "Min variance" }];
    const account = [{ ...toPts([data.account])[0], label: `You ${data.account.leverage.toFixed(2)}x` }];
    const mix = data.mix ? [{ ...toPts([data.mix])[0], label: "Your mix at 1x" }] : [];
    const allVol = [...curve, ...account, ...borrowLine].map((p) => p.vol);
    const allRet = [...curve, ...account, ...lend, ...borrowLine].map((p) => p.ret);
    const xTicks = ticks(0, Math.max(...allVol));
    const yTicks = ticks(Math.min(0, ...allRet), Math.max(...allRet));
    const label = (fill: string) => (
      <LabelList dataKey="label" content={(p: unknown) => {
        const { x, y, value } = p as { x: number; y: number; value: string };
        return <text x={x + 12} y={y + 4} fill={fill} fontSize={10} fontFamily={MONO} style={{ whiteSpace: "pre" }}>{value}</text>;
      }} />
    );
    return (
      <div className={`chart-terminal ${busy ? "fr-busy" : ""}`}>
        <div className="term-head">
          <span>FRONTIER ▸ {data.returns === "historical" ? `${params.lookback}-DAY AVERAGE` : data.returns.toUpperCase()} · {data.risk.toUpperCase()} RISK</span>
          <span>% ANNUALIZED</span>
        </div>
        <ResponsiveContainer width="100%" height={330}>
          <ScatterChart margin={{ top: 10, right: 24, bottom: 22, left: 6 }}>
            <CartesianGrid stroke={COL_GRID} strokeDasharray="2 4" />
            <XAxis type="number" dataKey="vol" domain={[xTicks[0], xTicks[xTicks.length - 1]]} ticks={xTicks} stroke={COL_AXIS} tick={{ fill: COL_AXIS, fontSize: 10 }}
                   label={{ value: "VOLATILITY (%)", position: "bottom", fill: COL_AXIS, fontSize: 10, letterSpacing: 1 }} />
            <YAxis type="number" dataKey="ret" domain={[yTicks[0], yTicks[yTicks.length - 1]]} ticks={yTicks} stroke={COL_AXIS} tick={{ fill: COL_AXIS, fontSize: 10 }}
                   label={{ value: "EXPECTED RETURN (%)", angle: -90, position: "insideLeft", fill: COL_AXIS, fontSize: 10, letterSpacing: 1, dy: 60 }} />
            <Tooltip
              contentStyle={{ background: "#0c0a06", border: `1px solid ${COL_GRID}`, color: COL_AXIS, fontFamily: MONO, fontSize: 11 }}
              cursor={{ stroke: COL_AXIS, strokeDasharray: "2 3" }}
              formatter={(v: number, n: string) => [`${v.toFixed(1)}%`, n === "vol" ? "volatility" : "return"]} />
            {lend.length > 0 && (
              <Scatter data={lend} name="lending" line={{ stroke: COL_LINE, strokeWidth: 1.2, strokeDasharray: "5 4" }}
                       shape={() => <g />} isAnimationActive={false} />
            )}
            {borrowLine.length > 0 && (
              <Scatter data={borrowLine} name="borrowing" line={{ stroke: COL_BORROW, strokeWidth: 1.2, strokeDasharray: "5 4" }}
                       shape={() => <g />} isAnimationActive={false} />
            )}
            <Scatter data={curve} name="frontier" line={{ stroke: COL_FRONTIER, strokeWidth: 1.8 }} shape={() => <g />} isAnimationActive={false} />
            <Scatter data={minVar} name="min variance" fill={COL_MARKER} isAnimationActive={false}>{label(COL_MARKER)}</Scatter>
            {tangent.length > 0 && <Scatter data={tangent} name="max Sharpe" fill={COL_MARKER} isAnimationActive={false}>{label(COL_MARKER)}</Scatter>}
            {mix.length > 0 && (
              <Scatter data={mix} name="your mix" isAnimationActive={false}
                       shape={(p: unknown) => { const { cx, cy } = p as { cx: number; cy: number }; return <circle cx={cx} cy={cy} r={5} fill="none" stroke={COL_ACCOUNT} strokeWidth={1.6} />; }}>
                {label(COL_ACCOUNT)}
              </Scatter>
            )}
            <Scatter data={account} name="your account" fill={COL_ACCOUNT} isAnimationActive={false}>{label(COL_ACCOUNT)}</Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    );
  })();

  const excluded = data ? Object.entries(data.not_modeled) : [];
  return (
    <div className="panel ov-frontier">
      <h2>Efficient frontier · your names</h2>
      {controls}
      {body}
      {data && (
        <p className="chart-note">
          Each point on the amber curve is a long-only mix of the names you hold, the least volatile for its expected return.
          The dashed line runs from the risk-free rate ({pct(data.rf, 2)}) through the max-Sharpe mix; its slope
          {data.cml ? ` is that mix's Sharpe ratio, ${data.cml.sharpe.toFixed(2)}` : " needs a name expected to beat cash"}, and past it
          (rust) you would be borrowing at {pct(data.borrow, 2)}. Your account sits at its {data.account.leverage.toFixed(2)}x leverage
          {data.account.sharpe != null ? ` (Sharpe ${data.account.sharpe.toFixed(2)})` : ""}; the hollow dot is the same positions without margin.
          {excluded.length > 0 && ` Left out (under 3 months of history): ${excluded.map(([s, w]) => `${s} ${pct(w, 1)}`).join(", ")}.`}
        </p>
      )}
    </div>
  );
}
