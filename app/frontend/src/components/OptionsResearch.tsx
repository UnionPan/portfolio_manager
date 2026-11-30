import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { api } from "../api";
import type { DetectorHit, OptionsResearch as Research } from "../types";
import { useAsync } from "../useAsync";
import { Explained } from "./Help";
import { COL_GATED, COL_PNL, fixed, niceTicks, pctOf, signed } from "./optionsFormat";
import { COL_AXIS, COL_GRID } from "./volFormat";

const AXIS = { stroke: COL_AXIS, tick: { fill: COL_AXIS, fontSize: 10 } };
/** A stress window as a two-line column head: the year over its name. */
function WindowHead({ w, title }: { w: string; title?: string }) {
  const [year, ...name] = w.split(" ");
  return <th title={title ?? w}>{year}<span className="ox-sub">{name.join(" ")}</span></th>;
}

function ForecastPanel({ r }: { r: Research }) {
  const windows = Object.keys(r.forecast.models[0]?.windows ?? {});
  const best = (get: (m: Research["forecast"]["models"][number]) => number | null) =>
    Math.min(...r.forecast.models.map((m) => get(m) ?? Infinity));
  return (
    <div className="panel">
      <Explained head="Why the vol model missed the crash">
        <p>
          HAR, the vol pipeline’s model, forecasts from past realized variance only, so it trails every shock:
          in October 2026 its month-ahead forecasts for the chip names rose from 58% to 65% while realized vol
          went from 57% to 114%. Implied vol moves first. Adding it (HAR-IV) is what fixes most of the miss;
          regime models (a two-state HMM, change-point detection, online refits) added nothing on top of it.
        </p>
        <p>
          The forecast’s errors are far from normal: skew {fixed(r.forecast.errors.skew, 1)}, kurtosis{" "}
          {fixed(r.forecast.errors.kurtosis, 0)} over {r.forecast.errors.n.toLocaleString()} sessions. The screen’s
          P(profit) and tail loss draw on those errors directly.
        </p>
      </Explained>
      <p className="ox-text">
        QLIKE, lower is better · SPY and QQQ, {r.forecast.horizon} sessions ahead · walk-forward since {r.forecast.start}
      </p>
      <div className="ox-scroll">
        <table className="ox-research">
          <thead>
            <tr>
              <th>Model</th><th>All days</th><th title="The next month's variance more than double the past month's">Vol shocks</th>
              {windows.map((w) => <WindowHead key={w} w={w} />)}
              <th title="Diebold-Mariano: the probability the gain over HAR is luck">p<span className="ox-sub">vs HAR</span></th>
            </tr>
          </thead>
          <tbody>
            {r.forecast.models.map((m) => (
              <tr key={m.name}>
                <td>{m.label}</td>
                <td className={m.qlike === best((x) => x.qlike) ? "strong" : ""}>{fixed(m.qlike, 3)}</td>
                <td className={m.qlike_shock === best((x) => x.qlike_shock) ? "strong" : ""}>{fixed(m.qlike_shock, 2)}</td>
                {windows.map((w) => (
                  <td key={w} className={m.windows[w] === best((x) => x.windows[w]) ? "strong" : ""}>{fixed(m.windows[w], 2)}</td>
                ))}
                <td className="muted">{m.dm_p == null ? "" : fixed(m.dm_p, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function DetectorPanel({ r }: { r: Research }) {
  const d = r.detector;
  return (
    <div className="panel">
      <Explained head="The shock detector">
        <p>
          A CUSUM of daily surprises, the log of realized variance over its own quarterly average: it builds while
          realized vol keeps running above that level and decays once vol rolls over.
        </p>
        <p>
          Late on the 2026 chip crash: the indices only cracked in November, and the chip names’ October rise in vol was
          steady enough to look like the new normal. No realized-vol detector caught it early; implied vol did, which
          is why the forecast now uses it.
        </p>
      </Explained>
      <p className="ox-text">
        Pauses every premium seller at a reading of {fixed(d.threshold, 0)} · on for{" "}
        {r.symbols.map((s) => `${pctOf(d.symbols[s].alarm_share)} of ${s} sessions`).join(", ")}
      </p>
      <div className="ox-scroll">
        <table className="ox-research">
          <thead>
            <tr>
              <th>Stress window</th>
              {r.symbols.map((s) => <th key={s} title={`${s}: the first alarm from ten sessions before the window`}>{s} alarm</th>)}
              {r.symbols.map((s) => <th key={`${s}-dd`} title={`${s}: the fall from the prior peak by the alarm, and at the low`}>{s} fall by then</th>)}
            </tr>
          </thead>
          <tbody>
            {d.windows.map((w) => (
              <tr key={w.window}>
                <td>{w.window}</td>
                {r.symbols.map((s) => {
                  const h = w[s] as DetectorHit;
                  const n = h.sessions_after_start;
                  if (h.first_alarm == null) return <td key={s} className="muted">no alarm</td>;
                  if (n != null && n <= -10) return <td key={s}>already on</td>;   // on before the window opened
                  return (
                    <td key={s}>
                      {h.first_alarm}
                      <span className="muted"> {n == null ? "" : n <= 0 ? `${-n}d before` : `+${n}d`}</span>
                    </td>
                  );
                })}
                {r.symbols.map((s) => {
                  const h = w[s] as DetectorHit;
                  if (h.first_alarm == null) return <td key={`${s}-dd`} className="muted">fell {pctOf(-h.max_drawdown)}</td>;
                  return <td key={`${s}-dd`}>{pctOf(h.drawdown_at_alarm)}<span className="muted"> of {pctOf(h.max_drawdown)}</span></td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function StrategiesPanel({ r }: { r: Research }) {
  const [picked, setPicked] = useState("short_strangle");
  const windows = Object.keys(r.forecast.models[0]?.windows ?? {});
  const s = r.strategies.find((x) => x.name === picked) ?? r.strategies[0];
  const data = useMemo(() => r.curves.dates.map((d, i) => ({
    date: d, plain: r.curves.series[s.name]?.[i] ?? null, gated: r.curves.series[`${s.name}:gated`]?.[i] ?? null,
  })), [r, s]);
  const years = useMemo(() => r.curves.dates.filter((d, i) => i > 0 && d.slice(0, 4) !== r.curves.dates[i - 1].slice(0, 4)), [r]);
  const yTicks = useMemo(() => {
    const v = data.flatMap((d) => [d.plain, s.gated_by_shock ? d.gated : null]).filter((x): x is number => x != null);
    return niceTicks(Math.min(0, ...v), Math.max(0, ...v), 5, true);
  }, [data, s]);
  return (
    <div className="panel">
      <Explained head={`Strategy backtest · ${r.symbols.join(" + ")}, weekly since ${r.start}`}>
        <p>
          Every library strategy entered every fifth session at the close, 21 sessions to expiry, held to expiry; priced on
          today’s smile scaled by VIX or VXN, with half the bid-ask spread paid on every leg. Sharpe is annualized on
          committed capital; drawdowns and stress windows are in units of each book’s own annual vol, so books of
          different sizes compare.
        </p>
        <p>
          It is stylized: the lake has no option history, so every price comes from today’s smile shape;
          trades overlap and the sample holds only six named stress episodes; and the detector’s quarterly
          baseline was chosen after comparing several speeds, though the gain holds in both halves of the sample.
          Ranking strategies by the forecast’s own expected P&amp;L, or by ridge and boosted-tree selectors, did worse
          than the plain strategies, so the screen does not recommend by expected value.
        </p>
      </Explained>
      <p className="ox-text">Stylized, not a track record: every price comes from today’s smile.</p>
      <div className="ox-scroll">
        <table className="ox-research ox-bt">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Sharpe</th>
              <th title="Short premium paused while the shock detector is on">gated</th>
              <th title="Block bootstrap: the probability the gate's gain is luck">p</th>
              <th title="Deepest drawdown, in annual vols">Drawdown</th>
              <th>gated</th>
              {windows.map((w) => <WindowHead key={w} w={w} title={`${w}, gated, in annual vols`} />)}
              <th title="Share of trades that made money">Won</th>
              <th title="The forecast's average P(profit) at entry">P(profit)<span className="ox-sub">forecast</span></th>
            </tr>
          </thead>
          <tbody>
            {r.strategies.map((x) => (
              <tr key={x.name} onClick={() => setPicked(x.name)} className={x.name === s.name ? "selected" : ""}
                  title={`Chart ${x.label}`}>
                <td>{x.label}</td>
                <td>{fixed(x.static.sharpe)}</td>
                <td className="strong">{x.gated_by_shock ? fixed(x.gated.sharpe) : ""}</td>
                <td className="muted">{x.gap ? fixed(x.gap.p_not_better, 2) : ""}</td>
                <td>{fixed(x.static.dd_vol, 1)}</td>
                <td>{x.gated_by_shock ? fixed(x.gated.dd_vol, 1) : ""}</td>
                {windows.map((w) => {
                  const v = x.gated[w];
                  return <td key={w} className={v == null ? "" : v < -0.5 ? "neg" : v > 0.5 ? "pos" : ""}>{signed(v, 1)}</td>;
                })}
                <td>{pctOf(x.win_rate)}</td>
                <td className="muted">{pctOf(x.pop_forecast)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="chart-terminal ox-curve">
        <div className="term-head">
          <span>{s.label.toUpperCase()} ▸ CUMULATIVE P&amp;L ON COMMITTED CAPITAL</span>
          <span>{s.gated_by_shock ? "AS IS VS SHOCK-GATED" : "NOT GATED: BUYS PREMIUM"}</span>
        </div>
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={COL_GRID} strokeDasharray="2 4" />
            <XAxis dataKey="date" ticks={years} interval={0} tickFormatter={(d: string) => d.slice(0, 4)} {...AXIS} />
            <YAxis width={46} domain={[yTicks[0], yTicks[yTicks.length - 1]]} ticks={yTicks} interval={0}
                   tickFormatter={(v: number) => pctOf(v)} {...AXIS} />
            <Tooltip contentStyle={{ background: "#0c0a06", border: `1px solid ${COL_GRID}`, color: COL_AXIS,
                                     fontFamily: "ui-monospace, Menlo, monospace", fontSize: 11 }}
                     labelStyle={{ color: "#e6b329" }}
                     formatter={(v: number, name: string) => [pctOf(v, 1), name === "gated" ? "shock-gated" : "as is"]} />
            <ReferenceLine y={0} stroke={COL_AXIS} strokeOpacity={0.5} />
            <Line dataKey="plain" stroke={COL_PNL} strokeWidth={1.4} dot={false} isAnimationActive={false} />
            {s.gated_by_shock && <Line dataKey="gated" stroke={COL_GATED} strokeWidth={1.6} dot={false} isAnimationActive={false} />}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export default function OptionsResearch() {
  const { data, loading, error } = useAsync(() => api.optionsResearch(), []);
  if (loading) return <div className="panel"><div className="spinner">Loading the options research…</div></div>;
  if (error) return <div className="panel"><h2>Backtest &amp; research</h2><div className="error">{error}</div></div>;
  if (!data) return null;
  return (
    <div>
      <ForecastPanel r={data} />
      <DetectorPanel r={data} />
      <StrategiesPanel r={data} />
      <p className="ox-footer">Research run {data.generated_at.slice(0, 16).replace("T", " ")} UTC · data through {data.data_date}</p>
    </div>
  );
}
