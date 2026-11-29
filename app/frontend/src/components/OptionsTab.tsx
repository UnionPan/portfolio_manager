import { useMemo, useState } from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "../api";
import type { OptionPosition, OptionsScreen, OptionStrategy } from "../types";
import { useAsync } from "../useAsync";
import OptionsResearch from "./OptionsResearch";
import {
  COL_PNL, COL_PROB, COL_QUOTE, MODEL_NAME, dollars, fixed, niceTicks, pctOf, price, signed, strike,
} from "./optionsFormat";
import { COL_AXIS, COL_GRID } from "./volFormat";

type View = "today" | "research";
type SortKey = "label" | "premium" | "max_loss" | "pop" | "tail_5" | "theta" | "evidence";

const TOOLTIP_STYLE = {
  contentStyle: { background: "#0c0a06", border: `1px solid ${COL_GRID}`, color: COL_AXIS,
                  fontFamily: "ui-monospace, Menlo, monospace", fontSize: 11 },
  labelStyle: { color: "#e6b329" },
};
const AXIS = { stroke: COL_AXIS, tick: { fill: COL_AXIS, fontSize: 10 } };

const legsText = (s: OptionStrategy): string => s.legs.map((l) => strike(l.strike)).join(" / ");
const evidence = (s: OptionStrategy): number | null =>
  s.backtest == null ? null : s.backtest.gated ? s.backtest.sharpe_gated : s.backtest.sharpe;

function sortValue(s: OptionStrategy, key: SortKey): number | string | null {
  switch (key) {
    case "label": return s.label;
    case "premium": return s.credit ? s.premium : -s.premium;
    case "max_loss": return s.max_loss;
    case "evidence": return evidence(s);
    default: return s[key];
  }
}

// ---- header and summary ------------------------------------------------------------------- //

function Header({ symbols, symbol, onSymbol, view, onView }: {
  symbols: string[]; symbol: string; onSymbol: (s: string) => void; view: View; onView: (v: View) => void;
}) {
  return (
    <div className="ox-head">
      {view === "today" && (
        <>
          <span className="label">Underlying</span>
          <div className="chips">
            {symbols.map((s) => (
              <button key={s} className={`chip range ${s === symbol ? "on" : ""}`} onClick={() => onSymbol(s)}>{s}</button>
            ))}
          </div>
        </>
      )}
      <div className="chips ox-views">
        <button className={`chip ${view === "today" ? "on" : ""}`} onClick={() => onView("today")}>Today’s chain</button>
        <button className={`chip ${view === "research" ? "on" : ""}`} onClick={() => onView("research")}>Backtest &amp; research</button>
      </div>
    </div>
  );
}

function Summary({ s, onReload, reloading }: { s: OptionsScreen; onReload: () => void; reloading: boolean }) {
  const vrp = s.atm_iv / s.forecast_vol - 1;
  return (
    <div className="panel metrics ox-summary">
      <div className="metric">
        <div className="label">Spot</div>
        <div className="value">{dollars(s.spot, 2)}</div>
        <div className="sub">forward {dollars(s.forward, 2)}</div>
      </div>
      <div className="metric">
        <div className="label">Expiry</div>
        <div className="value">{s.expiration}</div>
        <div className="sub">{s.days} days · {s.sessions} sessions</div>
      </div>
      <div className="metric">
        <div className="label">ATM implied</div>
        <div className="value">{pctOf(s.atm_iv, 1)}</div>
        <div className="sub">{s.iv_index != null ? `index ${pctOf(s.iv_index, 1)}` : "from the chain’s smile"}</div>
      </div>
      <div className="metric">
        <div className="label">Forecast realized</div>
        <div className="value">{pctOf(s.forecast_vol, 1)}</div>
        <div className="sub" title={`Forecast at the ${s.forecast_date} close`}>
          {MODEL_NAME[s.model] ?? s.model} · implied <span className={vrp > 0 ? "pos" : "neg"}>{signed(vrp * 100, 0)}%</span>
        </div>
      </div>
      <div className="metric">
        <div className="label">Shock detector</div>
        <div className={`value ${s.alarm ? "neg" : "pos"}`}>{s.alarm ? "Vol rising" : "Clear"}</div>
        <div className="sub">CUSUM {fixed(s.cusum, 1)} · alarm at {fixed(s.shock_threshold, 0)}</div>
      </div>
      <div className="metric vol-refresh">
        <div className="label">
          {s.source === "live" ? "Live quotes" : s.source.replace("snapshot", "Snapshot")} · {s.quoted_at.slice(11, 16)} ET
        </div>
        <button className="ghost" onClick={onReload} disabled={reloading}>{reloading ? "Reloading…" : "Reload chain"}</button>
      </div>
    </div>
  );
}

/** Why a single stock has no backtest, and what that means for the gate. */
function NotBacktested({ symbol }: { symbol: string }) {
  return (
    <>
      {" "}{symbol} has no backtest: it prices past options off a vol index, which only SPY and QQQ have, so the
      strategies are in library order and the gate is a rule of thumb here. On single stocks the detector is slow:
      in the October 2026 crash it fired on the chip names only after 25-56% falls.
    </>
  );
}

/** "raised their Sharpe by 0.20 to 0.45"; when the strategies went both ways,
 *  "raised their Sharpe by up to 0.25 for some and lowered it by up to 0.10 for others". */
function moved(what: string, [lo, hi]: [number, number], fmt: (x: number) => string, up: string, down: string): string {
  if (lo >= 0) return `${up} ${what} by ${fmt(lo)} to ${fmt(hi)}`;
  if (hi <= 0) return `${down} ${what} by ${fmt(-hi)} to ${fmt(-lo)}`;
  return `${up} ${what} by up to ${fmt(hi)} for some and ${down} it by up to ${fmt(-lo)} for others`;
}

function Verdict({ s }: { s: OptionsScreen }) {
  if (s.alarm) {
    const g = s.gate;
    return (
      <div className="callout ox-verdict alarm">
        <strong>Stand aside from selling premium on {s.symbol}.</strong>{" "}
        Realized vol is running above its quarterly level (CUSUM {fixed(s.cusum, 1)}, alarm at {fixed(s.shock_threshold, 0)}).
        {g && <>{" "}On {g.symbols.join(" and ")}, pausing the {g.strategies} premium sellers through these spells{" "}
          {moved("their Sharpe", g.sharpe_gain, (x) => fixed(x), "raised", "lowered")} and{" "}
          {moved("their deepest drawdown", g.drawdown_cut, (x) => pctOf(x), "cut", "worsened")}.</>}
        {" "}They stay listed below, marked paused.
        {!s.backtested && <NotBacktested symbol={s.symbol} />}
      </div>
    );
  }
  return (
    <div className="callout ox-verdict">
      <strong>No vol shock under way on {s.symbol}.</strong>{" "}
      {s.backtested
        ? "The rule lets every strategy trade; the backtest column ranks them by their record with the shock gate (SPY and QQQ, weekly since 2018, stylized)."
        : "The rule lets every strategy trade."}
      {" "}P(profit) and the tail loss use the forecast vol and the model’s own past errors, so the fat left tail is in.
      {!s.backtested && <NotBacktested symbol={s.symbol} />}
    </div>
  );
}

// ---- strategies ------------------------------------------------------------------------------ //

const COLUMNS: { key: SortKey; label: string; title: string }[] = [
  { key: "label", label: "Strategy", title: "The library's stylized strategy, built from today's listed strikes" },
  { key: "premium", label: "Premium", title: "What opening collects (+, a credit) or costs (−, a debit) at mid, per contract" },
  { key: "max_loss", label: "Max loss", title: "The worst case at expiry, per contract" },
  { key: "pop", label: "P(profit)", title: "The forecast's probability of a profit at expiry, after the bid-ask spread" },
  { key: "tail_5", label: "Tail 5%", title: "Mean return on capital in the forecast's worst 5% of outcomes" },
  { key: "theta", label: "Θ / day", title: "Time decay per day, per contract" },
  { key: "evidence", label: "Backtest", title: "Sharpe in the stylized backtest (SPY + QQQ, weekly entries since 2018), with the shock gate for credit strategies" },
];

function StrategyTable({ rows, backtested, selected, onSelect }: {
  rows: OptionStrategy[]; backtested: boolean; selected: string | null; onSelect: (n: string) => void;
}) {
  // by the backtest where there is one, else in the library's order (null)
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean } | null>(backtested ? { key: "evidence", desc: true } : null);
  const columns = backtested ? COLUMNS : COLUMNS.filter((c) => c.key !== "evidence");
  const shown = useMemo(() => {
    const out = [...rows];
    if (sort == null) return out;
    out.sort((a, b) => {
      const x = sortValue(a, sort.key);
      const y = sortValue(b, sort.key);
      if (x == null && y == null) return 0;
      if (x == null) return 1;
      if (y == null) return -1;
      const c = typeof x === "string" ? x.localeCompare(y as string) : (x as number) - (y as number);
      return sort.desc ? -c : c;
    });
    return out;
  }, [rows, sort]);
  const click = (key: SortKey) =>
    setSort((s) => (s?.key === key ? { key, desc: !s.desc } : { key, desc: key !== "label" && key !== "max_loss" }));

  return (
    <div className="panel ox-strategies">
      <h2>Strategies · {rows.length}</h2>
      <div className="vol-table-wrap ox-table-wrap">
        <table className="vol-table ox-table">
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c.key} title={c.title} onClick={() => click(c.key)} className={sort?.key === c.key ? "sorted" : ""}>
                  {c.label}{sort?.key === c.key ? (sort.desc ? " ▾" : " ▴") : ""}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.name} onClick={() => onSelect(r.name)}
                  className={`${r.name === selected ? "selected" : ""} ${r.paused ? "paused" : ""}`}>
                <td>
                  <div className="ox-name">{r.label}{r.paused && <span className="vol-tag">paused</span>}</div>
                  <div className="ox-strikes">{legsText(r)}</div>
                </td>
                <td className={r.credit ? "pos" : ""}>{r.credit ? "+" : "−"}{dollars(r.premium).replace("−", "")}</td>
                <td>{dollars(r.max_loss)}</td>
                <td className="strong">{pctOf(r.pop)}</td>
                <td className={r.tail_5 < -1 ? "neg" : ""}>{pctOf(r.tail_5)}</td>
                <td className={r.theta > 0 ? "pos" : "neg"}>{dollars(r.theta)}</td>
                {backtested && <td className="strong">{fixed(evidence(r))}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function PayoffChart({ s, row }: { s: OptionsScreen; row: OptionStrategy }) {
  const data = s.prices.map((p, i) => ({ price: p, pnl: row.pnl[i], prob: s.density[i] * 100 }));
  const step = s.prices[1] - s.prices[0];
  const domain: [number, number] = [s.prices[0] - step / 2, s.prices[s.prices.length - 1] + step / 2];
  return (
    <div className="chart-terminal">
      <div className="term-head">
        <span>{s.symbol} ▸ {row.label.toUpperCase()} · P&amp;L AT EXPIRY</span>
        <span>{s.expiration}</span>
      </div>
      <ResponsiveContainer width="100%" height={230}>
        <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 4, left: 0 }}>
          <CartesianGrid stroke={COL_GRID} strokeDasharray="2 4" />
          <XAxis dataKey="price" type="number" domain={domain} ticks={niceTicks(...domain)} interval={0}
                 tickFormatter={(v: number) => strike(v)} {...AXIS} />
          <YAxis yAxisId="pnl" width={58} tickFormatter={(v: number) => dollars(v)} {...AXIS} />
          <YAxis yAxisId="prob" orientation="right" hide domain={[0, (max: number) => max * 3]} />
          <Tooltip {...TOOLTIP_STYLE} labelFormatter={(v: number) => `at ${dollars(v, 2)}`}
                   formatter={(v: number, name: string) => (name === "pnl" ? [dollars(v), "P&L"] : [`${v.toFixed(1)}%`, "forecast probability"])} />
          <Bar yAxisId="prob" dataKey="prob" fill={COL_PROB} fillOpacity={0.35} isAnimationActive={false} barSize={6} />
          <ReferenceLine yAxisId="pnl" y={0} stroke={COL_AXIS} strokeOpacity={0.5} />
          <ReferenceLine yAxisId="pnl" x={s.spot} stroke={COL_QUOTE} strokeDasharray="3 3"
                         label={{ value: "spot", position: "insideTopLeft", fill: COL_QUOTE, fontSize: 10 }} />
          {row.breakevens.map((b) => (
            <ReferenceLine key={b} yAxisId="pnl" x={b} stroke={COL_PNL} strokeOpacity={0.45} strokeDasharray="2 3" />
          ))}
          <Line yAxisId="pnl" dataKey="pnl" stroke={COL_PNL} strokeWidth={1.8} dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function StrategyDetail({ s, row }: { s: OptionsScreen; row: OptionStrategy }) {
  const bt = row.backtest;
  return (
    <div className="panel ox-detail">
      <h2>
        {row.label}
        <span className="vol-name"> · {row.family} · {row.view}</span>
      </h2>
      <table className="ox-legs">
        <thead>
          <tr><th>Leg</th><th>Strike</th><th>Bid</th><th>Ask</th><th>IV</th><th>Δ</th></tr>
        </thead>
        <tbody>
          {row.legs.map((l, i) => (
            <tr key={i}>
              <td className={l.side === "sell" ? "neg" : "pos"}>{l.side} {l.kind}</td>
              <td>{strike(l.strike)}</td>
              <td>{fixed(l.bid)}</td>
              <td>{fixed(l.ask)}</td>
              <td>{pctOf(l.iv, 1)}</td>
              <td>{fixed(l.delta)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <dl className="ox-facts">
        <div><dt>{row.credit ? "Credit" : "Debit"}</dt><dd>{dollars(row.premium)}<span>spread {dollars(row.spread)}</span></dd></div>
        <div><dt>Max profit</dt><dd>{dollars(row.max_profit)}</dd></div>
        <div><dt>Max loss</dt><dd>{dollars(row.max_loss)}</dd></div>
        <div><dt>Capital</dt><dd>{dollars(row.capital)}{row.return_on_capital != null && <span>best {pctOf(row.return_on_capital, 1)}</span>}</dd></div>
        <div><dt>Breakeven</dt><dd>{row.breakevens.length ? row.breakevens.map(price).join(" · ") : "-"}</dd></div>
        <div><dt>P(profit)</dt><dd>{pctOf(row.pop)}<span>tail 5% {pctOf(row.tail_5)}</span></dd></div>
        <div><dt>Δ · Γ</dt><dd>{fixed(row.delta, 1)}<span>{fixed(row.gamma, 2)}</span></dd></div>
        <div><dt>Θ · Vega</dt><dd>{dollars(row.theta)}<span>{dollars(row.vega)} / pt</span></dd></div>
      </dl>
      <PayoffChart s={s} row={row} />
      <p className="chart-note">
        The amber line is the position’s P&amp;L at expiry per contract; the bars are the forecast’s probability of each
        price ({pctOf(s.forecast_vol, 0)} vol, the model’s own past errors for the tails).
        {bt && (
          <> Backtest on SPY and QQQ: Sharpe {fixed(bt.sharpe)} as is{bt.gated ? `, ${fixed(bt.sharpe_gated)} with the shock gate` : ""};
            {" "}{pctOf(bt.win_rate)} of trades won.</>
        )}
      </p>
    </div>
  );
}

function SmileChart({ s }: { s: OptionsScreen }) {
  const quotes = s.smile.strike.map((k, i) => ({ strike: k, iv: s.smile.iv[i] * 100 }));
  const fit = s.smile.fit_strike.map((k, i) => ({ strike: k, fit: s.smile.fit_iv[i] * 100 }));
  const domain: [number, number] = [Math.min(...s.smile.strike), Math.max(...s.smile.strike)];
  return (
    <div className="panel ox-smile">
      <h2>Smile · {s.expiration}</h2>
      <div className="chart-terminal">
        <div className="term-head"><span>{s.symbol} ▸ IMPLIED VOL BY STRIKE · OUT OF THE MONEY</span><span>UNIT: %</span></div>
        <ResponsiveContainer width="100%" height={220}>
          <ComposedChart margin={{ top: 8, right: 8, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={COL_GRID} strokeDasharray="2 4" />
            <XAxis dataKey="strike" type="number" domain={domain} ticks={niceTicks(...domain, 8)} interval={0}
                   allowDuplicatedCategory={false} tickFormatter={(v: number) => strike(v)} {...AXIS} />
            <YAxis unit="%" width={46} domain={["auto", "auto"]} tickFormatter={(v: number) => v.toFixed(0)} {...AXIS} />
            <Tooltip {...TOOLTIP_STYLE} labelFormatter={(v: number) => `strike ${v}`}
                     formatter={(v: number, name: string) => [`${v.toFixed(1)}%`, name === "fit" ? "fitted smile" : "quote"]} />
            <ReferenceLine x={s.forward} stroke={COL_PNL} strokeDasharray="3 3" strokeOpacity={0.6}
                           label={{ value: "forward", position: "insideTopRight", fill: COL_PNL, fontSize: 10 }} />
            <Scatter data={quotes} dataKey="iv" fill={COL_QUOTE} shape="circle" isAnimationActive={false} r={2} />
            <Line data={fit} dataKey="fit" stroke={COL_PROB} strokeWidth={1.6} dot={false} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="chart-note">
        Dots are the chain’s implied vols (puts below the forward, calls above); the line is the three-parameter smile
        the backtest scales by the vol index.
      </p>
    </div>
  );
}

// ---- open positions ------------------------------------------------------------------------- //

function Positions({ onPick }: { onPick: (symbol: string) => void }) {
  const { data, loading, error } = useAsync(() => api.optionsPositions(), []);
  return (
    <div className="panel ox-positions">
      <h2>Open options</h2>
      {loading && <div className="spinner">Reading the account’s options from Robinhood…</div>}
      {error && <div className="error">{error}</div>}
      {data && data.positions.length === 0 && <div className="muted">No open option positions.</div>}
      {data && data.positions.length > 0 && <PositionsTable rows={data.positions} onPick={onPick} />}
    </div>
  );
}

function PositionsTable({ rows, onPick }: { rows: OptionPosition[]; onPick: (symbol: string) => void }) {
  const assignment = rows.reduce((a, r) => a + (r.assignment ?? 0), 0);
  return (
    <>
      <table className="ox-held">
        <thead>
          <tr>
            <th>Contract</th>
            <th title="Contracts; negative = short">Qty</th>
            <th title="Opened at, per share">Avg</th>
            <th title="Mark, per share">Mark</th>
            <th>P&amp;L</th>
            <th>IV</th>
            <th title="Delta in shares of the underlying">Δ sh</th>
            <th>Days</th>
            <th title="The forecast's probability of finishing in the money (the forecast for a month, then the long-run level)">P(ITM)</th>
            <th title="Stock a short put would buy if assigned">If assigned</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={`${r.symbol}-${r.expiration}-${r.strike}-${r.kind}`} onClick={() => onPick(r.symbol)}>
              <td>
                <span className="ox-name">{r.symbol} {strike(r.strike)}{r.kind === "put" ? "P" : "C"}</span>
                <span className="muted"> {r.expiration}</span>
                {r.alarm && <span className="vol-tag" title="The underlying's shock detector is on">vol rising</span>}
              </td>
              <td className={r.quantity < 0 ? "neg" : ""}>{signed(r.quantity, 0)}</td>
              <td>{fixed(r.average_price)}</td>
              <td>{fixed(r.mark)}</td>
              <td className={r.pnl >= 0 ? "pos" : "neg"}>{dollars(r.pnl)}</td>
              <td>{pctOf(r.iv, 0)}</td>
              <td>{fixed(r.delta, 0)}</td>
              <td>{r.days}</td>
              <td className="strong">{pctOf(r.p_itm)}</td>
              <td>{r.assignment == null ? "" : dollars(r.assignment)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {assignment > 0 && (
        <p className="chart-note">If every short put were assigned the account would buy {dollars(assignment)} of stock.
          Click a contract to screen its underlying.</p>
      )}
    </>
  );
}

// ---- the tab ------------------------------------------------------------------------------- //

function Today({ symbol, onSymbol }: { symbol: string; onSymbol: (s: string) => void }) {
  const [reload, setReload] = useState(0);
  const [reloading, setReloading] = useState(false);
  const [picked, setPicked] = useState<string | null>(null);
  const { data, loading, error } = useAsync(() => api.optionsScreen(symbol), [symbol, reload]);

  const refresh = async () => {
    setReloading(true);
    try {
      await api.optionsRefresh();
    } finally {
      setReloading(false);
      setReload((n) => n + 1);
    }
  };

  // until a row is clicked, the table's top row: the best backtest record, or the library's first
  const top = data && data.backtested
    ? [...data.strategies].sort((a, b) => (evidence(b) ?? -Infinity) - (evidence(a) ?? -Infinity))[0]
    : data?.strategies[0];
  const row = data?.strategies.find((r) => r.name === picked) ?? top ?? null;
  return (
    <>
      {loading && <div className="panel"><div className="spinner">Loading the {symbol} chain and forecast…</div></div>}
      {error && <div className="panel"><h2>{symbol}</h2><div className="error">{error}</div></div>}
      {data && (
        <>
          <Summary s={data} onReload={refresh} reloading={reloading} />
          {data.live_error && (
            <div className="callout">Live quotes unavailable ({data.live_error}); showing the saved snapshot.</div>
          )}
          <Verdict s={data} />
          <div className="ox-grid">
            <StrategyTable key={data.symbol} rows={data.strategies} backtested={data.backtested}
                           selected={row?.name ?? null} onSelect={setPicked} />
            {row && <StrategyDetail s={data} row={row} />}
          </div>
          <SmileChart s={data} />
        </>
      )}
      <Positions onPick={onSymbol} />
    </>
  );
}

/** Today's chain scored for every library strategy under the vol forecast, and the research behind it. */
export default function OptionsTab() {
  const [view, setView] = useState<View>("today");
  const [symbol, setSymbol] = useState("SPY");
  const symbols = useAsync(() => api.optionsSymbols(), []);
  const list = symbols.data ? Array.from(new Set([...symbols.data.symbols, symbol])) : [symbol];
  const pick = (s: string) => {
    setSymbol(s);
    setView("today");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  return (
    <div>
      <Header symbols={list} symbol={symbol} onSymbol={setSymbol} view={view} onView={setView} />
      {view === "today" ? <Today symbol={symbol} onSymbol={pick} /> : <OptionsResearch />}
    </div>
  );
}
