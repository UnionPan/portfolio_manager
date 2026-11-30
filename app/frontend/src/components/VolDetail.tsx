import { useMemo, useState } from "react";
import {
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "../api";
import type { VolOverview, VolPoint, VolRow } from "../types";
import { useAsync } from "../useAsync";
import { HelpMark, HelpText, useHelp } from "./Help";
import { COL_AXIS, COL_DAILY, COL_GRID, COL_REALIZED, MODEL_LABEL, colorOf, fmtVol } from "./volFormat";

const RANGES: { id: string; sessions: number | null }[] = [
  { id: "3M", sessions: 63 },
  { id: "6M", sessions: 126 },
  { id: "1Y", sessions: 252 },
  { id: "3Y", sessions: 756 },
  { id: "All", sessions: null },
];

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const shortDate = (d: string) => `${MONTHS[Number(d.slice(5, 7)) - 1]} ’${d.slice(2, 4)}`;
const num = (v: unknown): number | null => (typeof v === "number" ? v : null);

/** X ticks at month starts: every month for short ranges, quarters or years for long ones. */
function monthTicks(points: VolPoint[]): string[] {
  const every = points.length <= 160 ? 1 : points.length <= 800 ? 3 : 12;
  const ticks: string[] = [];
  for (let i = 1; i < points.length; i++) {
    const m = Number(points[i].date.slice(5, 7));
    if (points[i].date.slice(5, 7) !== points[i - 1].date.slice(5, 7) && (m - 1) % every === 0) {
      ticks.push(points[i].date);
    }
  }
  return ticks;
}

/** The forecast for a session: today's, served by the champion, if it exists, else the backtest's. */
function forecastAt(p: VolPoint, model: string): { value: number | null; published: boolean } {
  const pub = num(p[`published:${model}`]);
  return pub != null ? { value: pub, published: true } : { value: num(p[`backtest:${model}`]), published: false };
}

function RecentTable({ points, champion, horizon }: { points: VolPoint[]; champion: string; horizon: number }) {
  const recent = points.slice(-10).reverse();
  return (
    <table className="vol-recent">
      <thead>
        <tr>
          <th>Session</th>
          <th title="Champion forecast made at this session's close">Forecast</th>
          <th title="EWMA baseline forecast made at this session's close">EWMA</th>
          <th title={`Realized over the ${horizon} sessions after the next close: what the forecasts aim at`}>
            Realized ({horizon}d)
          </th>
          <th title="Forecast / realized - 1">Error</th>
          <th title="Realized vol of this session alone">That day</th>
        </tr>
      </thead>
      <tbody>
        {recent.map((p) => {
          const f = forecastAt(p, champion);
          const e = forecastAt(p, "ewma");
          const real = p.realized_next;
          const err = f.value != null && real != null ? f.value / real - 1 : null;
          return (
            <tr key={p.date}>
              <td>{p.date}</td>
              <td>
                {fmtVol(f.value)}
                {f.value != null && <span className={`vol-tag ${f.published ? "live" : ""}`}>{f.published ? "today" : "bt"}</span>}
              </td>
              <td className="muted">{fmtVol(e.value)}</td>
              <td>{real == null ? <span className="muted">pending</span> : fmtVol(real)}</td>
              <td className={err == null ? "muted" : Math.abs(err) > 0.3 ? "neg" : ""}>
                {err == null ? "-" : `${err > 0 ? "+" : "−"}${Math.abs(err * 100).toFixed(0)}%`}
              </td>
              <td className="muted">{fmtVol(p.realized_1d)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export default function VolDetail({ symbol, overview, row }: {
  symbol: string; overview: VolOverview; row: VolRow | null;
}) {
  const { data, loading, error } = useAsync(() => api.volTicker(symbol, overview.horizon), [symbol, overview.horizon]);
  const models = overview.models.map((m) => m.name);
  const champion = overview.champion?.variant ?? models.find((m) => m !== "ewma") ?? "ewma";
  const [shown, setShown] = useState<Set<string>>(() => new Set([champion, "ewma"]));
  const [daily, setDaily] = useState(false);
  const [range, setRange] = useState("6M");

  const toggle = (m: string) =>
    setShown((s) => {
      const next = new Set(s);
      if (next.has(m)) next.delete(m);
      else next.add(m);
      return next;
    });

  const sessions = RANGES.find((r) => r.id === range)?.sessions ?? null;
  const points = useMemo(() => {
    if (!data) return [];
    return sessions == null ? data.points : data.points.slice(-sessions);
  }, [data, sessions]);
  const firstLive = useMemo(
    () => data?.points.find((p) => num(p[`published:${champion}`]) != null)?.date ?? null,
    [data, champion],
  );

  const weight = row?.weight;
  const help = useHelp();
  return (
    <div className="panel vol-detail">
      <h2>
        {symbol}
        <span className="vol-name"> · {row?.name ?? data?.name ?? ""} · {row?.theme || data?.theme || row?.sector || data?.sector || ""}</span>
        <HelpMark open={help.open} onToggle={help.toggle} controls={help.id} />
        {weight != null && (
          <span className={`vol-pos ${weight < 0 ? "short" : ""}`}>
            {weight < 0 ? "short" : "long"} {Math.abs(weight * 100).toFixed(1)}%
          </span>
        )}
      </h2>
      <HelpText id={help.id} open={help.open}>
        Each forecast is plotted at the session it was made and covers the {overview.horizon}{" "}
        {overview.horizon === 1 ? "session" : "sessions"} after the next close (when you would trade); the parchment line
        is what those sessions turned out to be. Lines are the walk-forward backtest (each point from a model fit only on
        earlier data); the dot is today's forecast, served by the champion.
      </HelpText>

      <div className="vol-controls">
        <div className="chips">
          {models.map((m) => (
            <button key={m} className={`chip ${shown.has(m) ? "on" : ""}`} onClick={() => toggle(m)}
                    title={data?.qlike[m] != null ? `QLIKE on ${symbol} (backtest): ${data.qlike[m].toFixed(3)}` : undefined}>
              <span className="swatch" style={{ background: colorOf(m) }} />
              {MODEL_LABEL(m)}{m === champion ? " ★" : ""}
              {data?.qlike[m] != null && <span className="chip-q">{data.qlike[m].toFixed(2)}</span>}
            </button>
          ))}
          <button className={`chip ${daily ? "on" : ""}`} onClick={() => setDaily((d) => !d)}
                  title="Each session's own realized vol (noisy)">
            <span className="swatch" style={{ background: COL_DAILY }} />Daily realized
          </button>
        </div>
        <div className="chips">
          {RANGES.map((r) => (
            <button key={r.id} className={`chip range ${range === r.id ? "on" : ""}`} onClick={() => setRange(r.id)}>
              {r.id}
            </button>
          ))}
        </div>
      </div>

      {loading && <div className="spinner">Loading {symbol}…</div>}
      {error && <div className="error">{error}</div>}
      {data && (
        <>
          <div className="chart-terminal">
            <div className="term-head">
              <span>{symbol} ▸ {overview.horizon}-SESSION VOL · FORECAST VS REALIZED</span>
              <span>UNIT: % ANNUALIZED</span>
            </div>
            <ResponsiveContainer width="100%" height={330}>
              <ComposedChart data={points} margin={{ top: 8, right: 22, bottom: 4, left: 0 }}>
                <CartesianGrid stroke={COL_GRID} strokeDasharray="2 4" />
                <XAxis dataKey="date" ticks={monthTicks(points)} interval={0} tickFormatter={shortDate}
                       stroke={COL_AXIS} tick={{ fill: COL_AXIS, fontSize: 10 }} />
                <YAxis unit="%" width={46} stroke={COL_AXIS} tick={{ fill: COL_AXIS, fontSize: 10 }}
                       domain={[0, "auto"]} allowDecimals={false} />
                <Tooltip
                  contentStyle={{ background: "#0c0a06", border: `1px solid ${COL_GRID}`, color: COL_AXIS,
                                  fontFamily: "ui-monospace, Menlo, monospace", fontSize: 11 }}
                  labelStyle={{ color: "#e6b329" }}
                  cursor={{ stroke: COL_AXIS, strokeDasharray: "2 3" }}
                  formatter={(v: number, name: string) => [fmtVol(v), name]}
                />
                {firstLive && (
                  <ReferenceLine x={firstLive} stroke="#6d8f5e" strokeDasharray="3 3"
                                 label={{ value: "backtest · today →", position: "insideTopRight", fill: "#74b35a", fontSize: 10 }} />
                )}
                {daily && (
                  <Line dataKey="realized_1d" name="Realized, that day" stroke={COL_DAILY} strokeWidth={0.8}
                        dot={false} isAnimationActive={false} />
                )}
                <Line dataKey="realized_next" name={`Realized, ${overview.horizon}d window`} stroke={COL_REALIZED}
                      strokeWidth={1.1} dot={false} isAnimationActive={false} />
                {models.filter((m) => shown.has(m)).map((m) => (
                  <Line key={`bt-${m}`} dataKey={`backtest:${m}`} name={`${MODEL_LABEL(m)} (backtest)`}
                        stroke={colorOf(m)} strokeWidth={m === champion ? 1.7 : 1.2} dot={false}
                        isAnimationActive={false} />
                ))}
                {models.filter((m) => shown.has(m)).map((m) => (
                  <Line key={`pub-${m}`} dataKey={`published:${m}`} name={`${MODEL_LABEL(m)} (today)`}
                        stroke={colorOf(m)} strokeWidth={1.7} isAnimationActive={false}
                        dot={{ r: 3, fill: colorOf(m), stroke: "#16120c", strokeWidth: 1 }} />
                ))}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <RecentTable points={data.points} champion={champion} horizon={overview.horizon} />
        </>
      )}
    </div>
  );
}
