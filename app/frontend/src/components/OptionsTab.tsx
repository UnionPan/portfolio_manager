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
  ZAxis,
} from "recharts";

import { api } from "../api";
import type { OptionLeg, OptionPosition, OptionsScreen, OptionsSymbols, OptionStrategy, Outlook } from "../types";
import { useAsync } from "../useAsync";
import { Explained } from "./Help";
import OptionsResearch from "./OptionsResearch";
import {
  COL_PNL, COL_PROB, COL_QUOTE, MODEL_NAME, dollars, fixed, niceTicks, pctOf, price, signed, strike,
} from "./optionsFormat";
import { COL_AXIS, COL_GRID } from "./volFormat";

type View = "today" | "research";
type SortKey = "label" | "premium" | "pop" | "max_loss" | "tail" | "capital" | "evidence";
type Universe = OptionsSymbols["universe"];

const OUTLOOKS: { key: Outlook; label: string }[] = [
  { key: "range", label: "Stays in a range" },
  { key: "move", label: "Moves a lot" },
  { key: "up", label: "Rises" },
  { key: "down", label: "Falls" },
];
const OUTLOOK_LABEL = Object.fromEntries(OUTLOOKS.map((o) => [o.key, o.label])) as Record<Outlook, string>;

const TOOLTIP_STYLE = {
  contentStyle: { background: "#0c0a06", border: `1px solid ${COL_GRID}`, color: COL_AXIS,
                  fontFamily: "ui-monospace, Menlo, monospace", fontSize: 11 },
  labelStyle: { color: "#e6b329" },
};
const AXIS = { stroke: COL_AXIS, tick: { fill: COL_AXIS, fontSize: 10 } };
const TICKER = /^[A-Z][A-Z0-9.-]{0,9}$/;

// ---- words for numbers ---------------------------------------------------------------------- //

/** "Dec 24", or "Jan 15 '27" outside `year` (the quote's). */
function day(iso: string, year?: string): string {
  const d = new Date(`${iso.slice(0, 10)}T12:00:00Z`);
  const short = d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
  return year && iso.slice(0, 4) !== year ? `${short} '${iso.slice(2, 4)}` : short;
}

const andList = (xs: string[]): string =>
  xs.length <= 1 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`;

/** Where a trade makes money at expiry: "61.45 – 120.43", "under 64.55 or over 105.45". */
function zones(r: OptionStrategy, prose = false): string {
  if (r.profit_zones.length === 0) return "nowhere";
  return r.profit_zones.map(([lo, hi]) => {
    if (lo <= 0 && hi == null) return "anywhere";
    if (lo <= 0) return `under ${price(hi as number)}`;
    if (hi == null) return `over ${price(lo)}`;
    return prose ? `between ${price(lo)} and ${price(hi)}` : `${price(lo)} – ${price(hi)}`;
  }).join(" or ");
}

/** +50P −65P −116.88C +141.25C: buys and sells, puts and calls. */
const legsShort = (r: OptionStrategy): string =>
  r.legs.map((l) => `${l.side === "buy" ? "+" : "−"}${strike(l.strike)}${l.kind === "put" ? "P" : "C"}`).join(" ");

/** The mean $ result over the model's worst 5% of outcomes (negative: a loss). */
const tailDollars = (r: OptionStrategy): number => r.tail_5 * r.capital;

const evidence = (r: OptionStrategy): number | null =>
  r.backtest == null ? null : r.backtest.gated ? r.backtest.sharpe_gated : r.backtest.sharpe;

const loginNeeded = (error: string): boolean => /aws login|LoginRefresh|credentials have changed/i.test(error);

function sortValue(r: OptionStrategy, key: SortKey): number | string | null {
  switch (key) {
    case "label": return r.label;
    case "premium": return r.credit ? r.premium : -r.premium;
    case "max_loss": return r.max_loss ?? Infinity;
    case "tail": return tailDollars(r);
    case "evidence": return evidence(r);
    default: return r[key];
  }
}

// ---- picking the underlying ---------------------------------------------------------------- //

function TickerSearch({ universe, onPick }: { universe: Universe; onPick: (s: string) => void }) {
  const [text, setText] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const q = text.trim().toUpperCase();
  const matches = useMemo(() => {
    if (!q) return [];
    const starts = universe.filter((u) => u.symbol.startsWith(q));
    const named = universe.filter((u) => !u.symbol.startsWith(q) && (u.name ?? "").toUpperCase().includes(q));
    return [...starts, ...named].slice(0, 8);
  }, [q, universe]);
  const free = universe.length === 0 && TICKER.test(q);     // no universe to check against: any ticker
  const pick = (s: string) => {
    onPick(s);
    setText("");
    setOpen(false);
  };
  const onKey = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && matches.length) {
      e.preventDefault();
      setActive((i) => (i + (e.key === "ArrowDown" ? 1 : matches.length - 1)) % matches.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (matches[active]) pick(matches[active].symbol);
      else if (free) pick(q);
    } else if (e.key === "Escape") {
      setOpen(false);
    }
  };
  return (
    <div className="ox-search">
      <input type="text" value={text} spellCheck={false} maxLength={30} aria-label="Find an underlying"
             placeholder={universe.length ? "Find a ticker or company…" : "Other ticker ↵"}
             title={universe.length ? `Any of the ${universe.length} stocks and funds in the trading universe` : undefined}
             onChange={(e) => { setText(e.target.value); setActive(0); setOpen(true); }}
             onFocus={() => setOpen(true)} onBlur={() => setOpen(false)} onKeyDown={onKey} />
      {open && q && (
        <ul className="ox-suggest" role="listbox">
          {matches.map((u, i) => (
            <li key={u.symbol} role="option" aria-selected={i === active} className={i === active ? "on" : ""}
                onMouseEnter={() => setActive(i)} onMouseDown={(e) => { e.preventDefault(); pick(u.symbol); }}>
              <span className="ox-suggest-sym">{u.symbol}</span>
              <span className="ox-suggest-name">{u.name}</span>
              {u.theme && <span className="ox-suggest-theme">{u.theme}</span>}
            </li>
          ))}
          {matches.length === 0 && (
            <li className="ox-suggest-none">{free ? `Enter to screen ${q}` : `${q} is not in the trading universe`}</li>
          )}
        </ul>
      )}
    </div>
  );
}

function Header({ symbols, universe, symbol, onSymbol, view, onView }: {
  symbols: string[]; universe: Universe; symbol: string; onSymbol: (s: string) => void;
  view: View; onView: (v: View) => void;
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
          <TickerSearch universe={universe} onPick={onSymbol} />
        </>
      )}
      <div className="chips ox-views">
        <button className={`chip ${view === "today" ? "on" : ""}`} onClick={() => onView("today")}>Today</button>
        <button className={`chip ${view === "research" ? "on" : ""}`} onClick={() => onView("research")}>Backtest &amp; research</button>
      </div>
    </div>
  );
}

// ---- the market read ------------------------------------------------------------------------- //

function Summary({ s, name, expiration, onExpiration, onReload, busy }: {
  s: OptionsScreen; name: string | null; expiration: string; onExpiration: (e: string) => void;
  onReload: () => void; busy: boolean;
}) {
  const move = s.spot * s.atm_iv * Math.sqrt(s.days / 365);
  const [lo, hi] = s.backtest_days;
  const groups = [
    { label: "Under two weeks", items: s.expirations.filter((e) => e.days < lo) },
    { label: `${lo} to ${hi} days: the backtest's range`, items: s.expirations.filter((e) => e.days >= lo && e.days <= hi) },
    { label: `Over ${hi} days`, items: s.expirations.filter((e) => e.days > hi) },
  ].filter((g) => g.items.length);
  const model = MODEL_NAME[s.model] ?? s.model;
  return (
    <div className="panel metrics ox-summary">
      <div className="metric">
        <div className="label">{s.symbol}</div>
        <div className="value">{dollars(s.spot, 2)}</div>
        <div className="sub ox-ellipsis" title={name ?? undefined}>{name ?? `forward ${dollars(s.forward, 2)}`}</div>
      </div>
      <div className="metric ox-expiry">
        <label className="label" htmlFor="ox-expiry">Expiry</label>
        <select id="ox-expiry" value={expiration} onChange={(e) => onExpiration(e.target.value)}>
          {groups.map((g) => (
            <optgroup key={g.label} label={g.label}>
              {g.items.map((e) => <option key={e.date} value={e.date}>{day(e.date)} · {e.days}d</option>)}
            </optgroup>
          ))}
        </select>
        <div className="sub">{s.days} days · {s.sessions} sessions</div>
      </div>
      <div className="metric" title={`What option prices imply: a one-standard-deviation range of ${dollars(s.spot - move, 2)} to `
                                     + `${dollars(s.spot + move, 2)} at expiry: about two times in three the price ends inside it.`}>
        <div className="label">Expected move</div>
        <div className="value">±{dollars(move, move >= 100 ? 0 : 2)}</div>
        <div className="sub">±{pctOf(move / s.spot, 1)} · implied {pctOf(s.atm_iv, 0)}</div>
      </div>
      <div className="metric" title={`The shock detector reads ${fixed(s.cusum, 1)} and switches on at ${fixed(s.shock_threshold, 0)}: `
                                     + "it adds up how far each day's realized variance runs above its quarterly average."}>
        <div className="label">Vol regime</div>
        <div className={`value ${s.alarm ? "neg" : "pos"}`}>{s.alarm ? "Shock" : "Calm"}</div>
        <div className="sub">{s.alarm ? "selling options paused" : "every trade open"}</div>
      </div>
      <div className="metric" title={`It sets the chance of profit and the worst 5% below. ${model}, at the ${s.forecast_date} close, `
                                     + `over the ${s.sessions} sessions to expiry`
                                     + (s.sessions > 21 ? "; past 21 sessions it is the trailing year's level." : ".")}>
        <div className="label">Model's vol</div>
        <div className="value">{pctOf(s.forecast_vol, 1)}</div>
        <div className="sub">{model}</div>
      </div>
      <div className="metric vol-refresh">
        <div>
          <div className="label">{busy ? "Loading…" : s.source === "live" ? "Live quotes" : "Saved quotes"}</div>
          <div className="sub">{day(s.quoted_at)} · {s.quoted_at.slice(11, 16)} ET</div>
        </div>
        <button className="ghost" onClick={onReload} disabled={busy}>Reload</button>
      </div>
    </div>
  );
}

function Saved({ s }: { s: OptionsScreen }) {
  if (!s.live_error) return null;
  const n = s.expirations.length;
  return (
    <div className="ox-notice" title={s.live_error}>
      These are the quotes saved {day(s.quoted_at)} at {s.quoted_at.slice(11, 16)} ET, for the {n === 1 ? "one expiry" : `${n} expiries`} saved
      then. {loginNeeded(s.live_error) ? <>Live quotes, and any other expiry, need <code>aws login</code>.</>
                                        : "Live quotes are unavailable right now."}
    </div>
  );
}

/** What the pause did in the backtest: "raised the 7 sellers' Sharpe by 0.21 to 0.45 and cut their
 *  deepest drawdown by 23% to 49%", or, when it helped some and hurt others, that it was mixed. */
function gateRecord(g: NonNullable<OptionsScreen["gate"]>): string {
  const where = `On ${g.symbols.join(" and ")}`;
  const [s0, s1] = g.sharpe_gain;
  const [d0, d1] = g.drawdown_cut;
  if (s0 >= 0 && d0 >= 0) {
    return `${where}, sitting out these spells raised the ${g.strategies} sellers' Sharpe by ${fixed(s0)} to ${fixed(s1)}`
           + ` and cut their deepest drawdown by ${pctOf(d0)} to ${pctOf(d1)}.`;
  }
  if (s1 <= 0 && d1 <= 0) {
    return `${where}, sitting out these spells cost the ${g.strategies} sellers ${fixed(-s1)} to ${fixed(-s0)} of Sharpe.`;
  }
  return `${where}, the pause's record is mixed: it helped some of the ${g.strategies} sellers and hurt others`
         + ` (Sharpe ${signed(s0)} to ${signed(s1)}).`;
}

/** The verdict in a line, with any caveat about the backtest; the reasoning behind a "?". */
function Verdict({ s }: { s: OptionsScreen }) {
  const sym = s.symbol;
  const g = s.gate;
  const gap = s.forecast_vol / s.atm_iv - 1;
  const [lo, hi] = s.backtest_days;
  const caveat = s.untested === "symbol" ? `${sym} has no backtest of its own.`
    : s.untested === "expiry" ? `This expiry is outside the backtest's ${lo} to ${hi} days.` : null;
  const untested = s.untested === "symbol"
    ? <p>The backtest needs a vol index's history, which only SPY and QQQ have. On single stocks the detector is also
         slow: in the October 2026 chip crash it switched on only after 25-56% falls.</p>
    : s.untested === "expiry"
      ? <p>The backtest held trades about a month, so its record shows for expiries {lo} to {hi} days out; this one
           is {s.days} days out.</p>
      : null;
  const gapNote = Math.abs(gap) >= 0.05 && (
    <p>The model's vol ({pctOf(s.forecast_vol, 0)}) is {gap > 0 ? "above" : "below"} what options imply
       ({pctOf(s.atm_iv, 0)}). That does not make options {gap > 0 ? "cheap" : "rich"}: in the backtest, trades ranked
       by that gap did worse than ignoring it.</p>
  );
  const head = (
    <>
      <strong>{s.alarm ? `Vol shock on ${sym}: the trades that sell options are paused.` : `No vol shock on ${sym}: every trade is open.`}</strong>
      {caveat && ` ${caveat}`}
    </>
  );
  return (
    <Explained as="div" inside className={`callout ox-verdict ${s.alarm ? "alarm" : ""}`} head={head}>
      {s.alarm ? (
        <p>{sym} has been moving far more each day than its three-month norm, and the pause holds until that calms.
           {g && ` ${gateRecord(g)}`} The paused trades stay listed, greyed out.</p>
      ) : (
        <p>Pick the trade that matches what you expect {sym} to do by {day(s.expiration, s.quoted_at.slice(0, 4))}. The
           chance of profit and the worst-5% loss come from the vol model, counting its own past misses, so crash risk
           is in them.</p>
      )}
      {untested}
      {gapNote}
    </Explained>
  );
}

// ---- the trades ------------------------------------------------------------------------------ //

const COLUMNS: { key: SortKey | "zone"; label: string; title: string }[] = [
  { key: "label", label: "Trade", title: "A stylized strategy built from this expiry's listed strikes: + buys, − sells, P a put, C a call" },
  { key: "premium", label: "You get / pay", title: "Collected (+) or paid (−) to open, at mid prices, per contract of each leg" },
  { key: "zone", label: "Profits if it ends", title: "The prices at expiry where the trade makes money, at mid prices" },
  { key: "pop", label: "Chance of profit", title: "The vol model's probability of a profit at expiry, after the bid-ask spread" },
  { key: "max_loss", label: "Max loss", title: "The worst case at expiry" },
  { key: "tail", label: "Worst 5%", title: "The average result over the vol model's worst 5% of outcomes, its own past misses included" },
  { key: "capital", label: "Ties up", title: "The capital the trade holds: its max loss, the cash to buy the shares, or a stylized 20% margin" },
  { key: "evidence", label: "Backtest", title: "Sharpe in the stylized backtest on SPY and QQQ (weekly month-long trades since 2018), with the shock pause for sellers" },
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
    setSort((s) => (s?.key === key ? { key, desc: !s.desc } : { key, desc: !["label", "max_loss", "capital"].includes(key) }));

  return (
    <div className="vol-table-wrap ox-table-wrap">
      <table className="vol-table ox-table">
        <thead>
          <tr>
            {columns.map((c) => c.key === "zone"
              ? <th key={c.key} title={c.title} className="unsorted">{c.label}</th>
              : (
                <th key={c.key} title={c.title} onClick={() => click(c.key as SortKey)} className={sort?.key === c.key ? "sorted" : ""}>
                  {c.label}{sort?.key === c.key ? (sort.desc ? " ▾" : " ▴") : ""}
                </th>
              ))}
          </tr>
        </thead>
        <tbody>
          {shown.map((r) => {
            const tail = tailDollars(r);
            return (
              <tr key={r.name} onClick={() => onSelect(r.name)}
                  className={`${r.name === selected ? "selected" : ""} ${r.paused ? "paused" : ""}`}>
                <td>
                  <div className="ox-name">{r.label}{r.paused && <span className="vol-tag">paused</span>}</div>
                  <div className="ox-strikes">{legsShort(r)}</div>
                </td>
                <td className={r.credit ? "pos" : ""}>{r.credit ? "+" : "−"}{dollars(r.premium)}</td>
                <td className="ox-zone">{zones(r)}</td>
                <td className="strong">{pctOf(r.pop)}</td>
                <td>{dollars(r.max_loss)}</td>
                <td className={tail < 0 ? "neg" : "pos"}>{tail < 0 ? dollars(tail) : `+${dollars(tail)}`}</td>
                <td>{dollars(r.capital)}</td>
                {backtested && <td className="strong">{fixed(evidence(r))}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Strategies({ s, outlook, onOutlook, selected, onSelect }: {
  s: OptionsScreen; outlook: Outlook | null; onOutlook: (o: Outlook | null) => void;
  selected: string | null; onSelect: (n: string) => void;
}) {
  const count = (o: Outlook) => s.strategies.filter((r) => r.outlook === o).length;
  const rows = s.strategies.filter((r) => outlook == null || r.outlook === outlook);
  return (
    <div className="panel ox-strategies">
      <h2>Trades on {s.symbol} to {day(s.expiration, s.quoted_at.slice(0, 4))}</h2>
      <div className="ox-outlook">
        <span className="label">What do you expect?</span>
        <div className="chips">
          <button className={`chip ${outlook == null ? "on" : ""}`} onClick={() => onOutlook(null)}>
            Anything <span className="chip-q">{s.strategies.length}</span>
          </button>
          {OUTLOOKS.map((o) => (
            <button key={o.key} className={`chip ${outlook === o.key ? "on" : ""}`} disabled={count(o.key) === 0}
                    onClick={() => onOutlook(o.key)}>
              {o.label} <span className="chip-q">{count(o.key)}</span>
            </button>
          ))}
        </div>
      </div>
      {s.strategies.length === 0
        ? <div className="muted">No strategy fits this expiry's listed strikes.</div>
        : <StrategyTable key={`${s.symbol}:${s.backtested}`} rows={rows} backtested={s.backtested}
                         selected={selected} onSelect={onSelect} />}
    </div>
  );
}

/** The trade in a line: what to open and what it collects or costs. */
function tradeLine(s: OptionsScreen, r: OptionStrategy) {
  const when = day(s.expiration, s.quoted_at.slice(0, 4));
  const name = (l: OptionLeg) => `the ${strike(l.strike)} ${l.kind}`;
  const sells = r.legs.filter((l) => l.side === "sell").map(name);
  const buys = r.legs.filter((l) => l.side === "buy").map(name);
  const acts = [sells.length ? `sell ${andList(sells)}` : "", buys.length ? `buy ${andList(buys)}` : ""]
    .filter(Boolean).join(" and ");
  const all = r.legs.length === 1 ? "expiring" : r.legs.length === 2 ? "both expiring" : "all expiring";
  return (
    <>
      {r.paused && <><strong>Paused while the vol shock lasts.</strong>{" "}</>}
      {acts.charAt(0).toUpperCase() + acts.slice(1)}, {all} {when}.{" "}
      {r.credit ? <>You collect <strong>{dollars(r.premium)}</strong> up front.</> : <>It costs <strong>{dollars(r.premium)}</strong>.</>}
    </>
  );
}

/** The rest of the trade in words: the spread, where it pays, the odds, the capital. */
function TradeWords({ s, r }: { s: OptionsScreen; r: OptionStrategy }) {
  const tail = tailDollars(r);
  const ties = {
    max_loss: `It ties up ${dollars(r.capital)}, its max loss.`,
    strike: `It ties up ${dollars(r.capital)} in cash, to buy the shares if they are put to you.`,
    margin: `It ties up about ${dollars(r.capital)} of margin (a stylized 20% of the stock).`,
  }[r.capital_basis];
  return (
    <p>
      {r.credit ? `About ${dollars(r.spread)} of the premium goes to the bid-ask spread.`
                : `Add about ${dollars(r.spread)} of bid-ask spread.`}{" "}
      It makes money if {s.symbol} ends {zones(r, true)}
      {r.max_loss == null ? `; its loss has no limit if ${s.symbol} rises far.` : `; the most it can lose is ${dollars(r.max_loss)}.`}{" "}
      The vol model gives it a {pctOf(r.pop)} chance of profit;{" "}
      {tail < 0 ? `over the model's worst 5% of outcomes it loses ${dollars(-tail)} on average.`
                : `even the model's worst 5% of outcomes average a gain of ${dollars(tail)}.`}{" "}
      {ties}
    </p>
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
      <ResponsiveContainer width="100%" height={260}>
        <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 4, left: 0 }}>
          <CartesianGrid stroke={COL_GRID} strokeDasharray="2 4" />
          <XAxis dataKey="price" type="number" domain={domain} ticks={niceTicks(...domain)} interval={0}
                 tickFormatter={(v: number) => strike(v)} {...AXIS} />
          <YAxis yAxisId="pnl" width={58} tickFormatter={(v: number) => dollars(v)} {...AXIS} />
          <YAxis yAxisId="prob" orientation="right" hide domain={[0, (max: number) => max * 3]} />
          <Tooltip {...TOOLTIP_STYLE} labelFormatter={(v: number) => `at ${dollars(v, 2)}`}
                   formatter={(v: number, name: string) => (name === "pnl" ? [dollars(v), "P&L"] : [`${v.toFixed(1)}%`, "model's probability"])} />
          <Bar yAxisId="prob" dataKey="prob" fill={COL_PROB} fillOpacity={0.35} isAnimationActive={false} barSize={6} />
          <ReferenceLine yAxisId="pnl" y={0} stroke={COL_AXIS} strokeOpacity={0.5} />
          <ReferenceLine yAxisId="pnl" x={s.spot} stroke={COL_QUOTE} strokeDasharray="3 3"
                         label={{ value: "now", position: "insideTopLeft", fill: COL_QUOTE, fontSize: 10 }} />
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
  const tail = tailDollars(row);
  const built = row.view.includes(": ") ? row.view.slice(row.view.indexOf(": ") + 2) : row.view;
  return (
    <div className="panel ox-detail">
      <h2>
        {row.label}
        <span className="vol-name"> · pays if {s.symbol} {OUTLOOK_LABEL[row.outlook].toLowerCase()}</span>
      </h2>
      <div className="ox-detail-body">
        <div>
          <Explained as="p" className="ox-say" head={tradeLine(s, row)}>
            <TradeWords s={s} r={row} />
            <p>
              On the chart, the amber line is the trade's P&amp;L at expiry and the teal bars are how likely the vol model
              makes each price ({pctOf(s.forecast_vol, 0)} vol, with the fat tails of its own past misses). Built as: {built}.
              {bt && (
                <> Backtest on SPY and QQQ: Sharpe {fixed(bt.sharpe)} as is{bt.gated ? `, ${fixed(bt.sharpe_gated)} with the shock pause` : ""};
                  {" "}{pctOf(bt.win_rate)} of trades won.</>
              )}
            </p>
          </Explained>
          <table className="ox-legs">
            <thead>
              <tr><th>Leg</th><th>Strike</th><th>Bid</th><th>Ask</th><th>Implied vol</th><th>Delta</th></tr>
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
            <div><dt>Max profit</dt><dd>{dollars(row.max_profit)}</dd></div>
            <div><dt>Max loss</dt><dd>{dollars(row.max_loss)}</dd></div>
            <div><dt>Breakeven</dt><dd>{row.breakevens.length ? row.breakevens.map(price).join(" · ") : "-"}</dd></div>
            <div><dt>Ties up</dt><dd>{dollars(row.capital)}</dd></div>
            <div><dt>Chance of profit</dt><dd>{pctOf(row.pop)}</dd></div>
            <div><dt>Worst 5%</dt><dd className={tail < 0 ? "neg" : ""}>{dollars(tail)}<span>average</span></dd></div>
            <div title="Share-equivalents: the trade moves like this many shares for a small move">
              <dt>Delta</dt><dd>{fixed(row.delta, 0)}<span>shares</span></dd>
            </div>
            <div title="Theta: what a day's passing earns (+) or costs (−). Vega: the change for one point of implied vol">
              <dt>Per day · per vol pt</dt><dd>{dollars(row.theta)}<span>{dollars(row.vega)}</span></dd>
            </div>
          </dl>
        </div>
        <div>
          <PayoffChart s={s} row={row} />
        </div>
      </div>
    </div>
  );
}

function SmileChart({ s }: { s: OptionsScreen }) {
  const quotes = s.smile.strike.map((k, i) => ({ strike: k, iv: s.smile.iv[i] * 100 }));
  const fit = s.smile.fit_strike.map((k, i) => ({ strike: k, fit: s.smile.fit_iv[i] * 100 }));
  const domain: [number, number] = [Math.min(...s.smile.strike), Math.max(...s.smile.strike)];
  const dot = quotes.length > 120 ? 10 : quotes.length > 60 ? 14 : 22;    // marker area: dense strikes, smaller dots
  return (
    <div className="panel ox-smile">
      <Explained head={`Implied vol by strike · ${day(s.expiration, s.quoted_at.slice(0, 4))}`}>
        Each dot is one option's implied vol, the swing its price assumes: puts below the price, calls above. Puts
        usually cost more because they insure against a fall. The line is a smooth fit through the quotes within
        about three expected moves of the price; farther out, quotes are thin.
      </Explained>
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
            <ReferenceLine x={s.spot} stroke={COL_PNL} strokeDasharray="3 3" strokeOpacity={0.6}
                           label={{ value: "now", position: "insideTopRight", fill: COL_PNL, fontSize: 10 }} />
            <ZAxis range={[dot, dot]} />
            <Scatter data={quotes} dataKey="iv" fill={COL_QUOTE} shape="circle" isAnimationActive={false} />
            <Line data={fit} dataKey="fit" stroke={COL_PROB} strokeWidth={1.6} dot={false} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

// ---- open positions ------------------------------------------------------------------------- //

function Positions({ onPick }: { onPick: (symbol: string) => void }) {
  const { data, loading, error } = useAsync(() => api.optionsPositions(), []);
  return (
    <div className="panel ox-positions">
      <h2>Your open options</h2>
      {loading && <div className="spinner">Reading the account's options from Robinhood…</div>}
      {error && (loginNeeded(error)
        ? <div className="muted">Reading your options from Robinhood needs a live connection: run <code>aws login</code>, then Reload.</div>
        : <div className="error">{error}</div>)}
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
            <th title="Opened at, per share">Opened at</th>
            <th title="Mark, per share">Now</th>
            <th>P&amp;L</th>
            <th>Implied vol</th>
            <th title="Share-equivalents: the position moves like this many shares">Delta</th>
            <th>Days left</th>
            <th title="The vol model's probability that it finishes in the money (the forecast for a month, then the long-run level)">Chance ITM</th>
            <th title="Stock a short put would buy if assigned">If assigned</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={`${r.symbol}-${r.expiration}-${r.strike}-${r.kind}`} onClick={() => onPick(r.symbol)}
                title={`Screen ${r.symbol}`}>
              <td>
                <span className="ox-name">{r.symbol} {strike(r.strike)}{r.kind === "put" ? "P" : "C"}</span>
                <span className="muted"> {r.expiration}</span>
                {r.alarm && <span className="vol-tag" title="The underlying's shock detector is on">vol shock</span>}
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
      {assignment > 0 && <p className="chart-note">If every short put were assigned, the account would buy {dollars(assignment)} of stock.</p>}
    </>
  );
}

// ---- the tab ------------------------------------------------------------------------------- //

function Today({ symbol, name, expiration, onExpiration, onSymbol }: {
  symbol: string; name: string | null; expiration: string | null; onExpiration: (e: string) => void;
  onSymbol: (s: string) => void;
}) {
  const [reload, setReload] = useState(0);
  const [reloading, setReloading] = useState(false);
  const [picked, setPicked] = useState<string | null>(null);
  const [outlook, setOutlook] = useState<Outlook | null>(null);
  // the last screen stays up, dimmed, while the next symbol or expiry loads
  const { data, loading, error } = useAsync(() => api.optionsScreen(symbol, expiration), [symbol, expiration, reload], true);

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
  const shown = data ? data.strategies.filter((r) => outlook == null || r.outlook === outlook) : [];
  const top = data?.backtested ? [...shown].sort((a, b) => (evidence(b) ?? -Infinity) - (evidence(a) ?? -Infinity))[0] : shown[0];
  const row = shown.find((r) => r.name === picked) ?? top ?? null;
  const busy = loading || reloading;
  return (
    <>
      {loading && !data && <div className="panel"><div className="spinner">Loading the {symbol} chain and forecast…</div></div>}
      {error && <div className="panel"><h2>{symbol}{expiration ? ` · ${expiration}` : ""}</h2><div className="error">{error}</div></div>}
      {data && (
        <div className={busy ? "ox-stale" : ""}>
          <Summary s={data} name={data.symbol === symbol ? name : null} expiration={expiration ?? data.expiration}
                   onExpiration={onExpiration} onReload={refresh} busy={busy} />
          <Saved s={data} />
          <Verdict s={data} />
          <Strategies s={data} outlook={outlook} onOutlook={setOutlook} selected={row?.name ?? null} onSelect={setPicked} />
          {row && <StrategyDetail s={data} row={row} />}
          <SmileChart s={data} />
        </div>
      )}
      <Positions onPick={onSymbol} />
    </>
  );
}

/** Option trades on any underlying and expiry, scored under the vol forecast, and the research behind it. */
export default function OptionsTab() {
  const [view, setView] = useState<View>("today");
  const [symbol, setSymbol] = useState("SPY");
  const [expiration, setExpiration] = useState<string | null>(null);   // null: the one nearest a month out
  const symbols = useAsync(() => api.optionsSymbols(), []);
  const universe = useMemo(() => symbols.data?.universe ?? [], [symbols.data]);
  const name = universe.find((u) => u.symbol === symbol)?.name ?? null;
  const list = symbols.data ? Array.from(new Set([...symbols.data.symbols, symbol])) : [symbol];
  const choose = (s: string) => {
    setSymbol(s);
    setExpiration(null);
  };
  const pick = (s: string) => {
    choose(s);
    setView("today");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  return (
    <div>
      <Header symbols={list} universe={universe} symbol={symbol} onSymbol={choose} view={view} onView={setView} />
      {view === "today"
        ? <Today symbol={symbol} name={name} expiration={expiration} onExpiration={setExpiration} onSymbol={pick} />
        : <OptionsResearch />}
    </div>
  );
}

