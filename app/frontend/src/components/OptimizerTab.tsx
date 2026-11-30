import type { Dispatch, ReactNode, SetStateAction } from "react";
import { useEffect, useMemo, useState } from "react";

import { api } from "../api";
import type { EngineDecision, EngineOptions, EngineRow, EngineSpec } from "../types";
import { useAsync } from "../useAsync";
import { Explained, HelpMark, useHelp } from "./Help";

// All weights and returns from the API are fractions; shown as percentages.
function pct(x: number | null | undefined, digits = 1): string {
  if (x == null) return "-";
  const shown = (x * 100).toFixed(digits);
  return `${Number(shown) === 0 ? (0).toFixed(digits) : shown.replace("-", "−")}%`;  // no "-0%"
}

/** Constraint labels from the optimizer ("gross <= 150%") with proper symbols. */
const limitLabel = (s: string): string => s.replace("<=", "≤").replace(">=", "≥");

function signed(x: number | null | undefined, digits = 1): string {
  if (x == null) return "-";
  const shown = Math.abs(x * 100).toFixed(digits);
  if (Number(shown) === 0) return "";
  return `${x > 0 ? "+" : "−"}${shown}%`;
}

const HORIZONS = [1, 3, 5, 10, 21];

/** JSON with sorted keys, to compare specs regardless of key order. */
function canon(x: unknown): string {
  if (Array.isArray(x)) return `[${x.map(canon).join(",")}]`;
  if (x && typeof x === "object") {
    return `{${Object.keys(x).sort().map((k) => `${JSON.stringify(k)}:${canon((x as Record<string, unknown>)[k])}`).join(",")}}`;
  }
  return JSON.stringify(x);
}

const PORTFOLIO_LABEL: Record<string, string> = {
  book: "books like yours",
  gmv_long_only: "min-variance long-only",
  gmv_long_short: "min-variance long/short",
};

// ---- spec form ------------------------------------------------------

interface Draft {
  spec: EngineSpec;
  topN: string;          // text inputs, parsed on submit
  gross: string;
  netMin: string;
  netMax: string;
  maxWeight: string;
  gamma: string;
}

function toDraft(spec: EngineSpec): Draft {
  const c = spec.constraints;
  return {
    spec, topN: spec.universe.top_n == null ? "" : String(spec.universe.top_n),
    gross: String(Math.round(c.gross * 100)), netMin: String(Math.round(c.net_min * 100)),
    netMax: String(Math.round(c.net_max * 100)), maxWeight: String(Math.round(c.max_weight * 100)),
    gamma: String(spec.gamma),
  };
}

/** The spec to send, or the reason it cannot be sent yet. */
function fromDraft(d: Draft): EngineSpec | string {
  const num = (s: string) => (s.trim() === "" ? NaN : Number(s));
  const [gross, netMin, netMax, cap, gamma] = [d.gross, d.netMin, d.netMax, d.maxWeight, d.gamma].map(num);
  const topN = d.topN.trim() === "" ? null : Math.round(num(d.topN));
  if (d.spec.universe.mode === "sectors" && d.spec.universe.sectors.length === 0) return "Pick at least one sector.";
  if (topN != null && !(topN >= 2)) return "Top N needs a whole number of at least 2.";
  if (!(gamma > 0)) return "Risk aversion must be a positive number.";
  if (!(cap > 0 && cap <= 100)) return "Max per ticker must be between 0% and 100%.";
  if (d.spec.constraints.kind === "long_short") {
    if (!(gross > 0)) return "Gross must be a positive percentage.";
    if (!(netMin <= netMax)) return "Net min must not exceed net max.";
  }
  return {
    ...d.spec,
    universe: { ...d.spec.universe, top_n: d.spec.universe.mode === "held" ? null : topN },
    gamma,
    constraints: {
      kind: d.spec.constraints.kind, gross: gross / 100, net_min: netMin / 100, net_max: netMax / 100,
      max_weight: cap / 100,
    },
  };
}

function Chips<T extends string | number>({ values, value, label, onChange }: {
  values: T[]; value: T; label: (v: T) => string; onChange: (v: T) => void;
}) {
  return (
    <div className="chips">
      {values.map((v) => (
        <button key={String(v)} className={`chip range ${v === value ? "on" : ""}`} onClick={() => onChange(v)}>
          {label(v)}
        </button>
      ))}
    </div>
  );
}

function ModelSelect({ label, value, models, explain, onChange }: {
  label: string; value: string; models: Record<string, string>; explain: { open: boolean; id: string };
  onChange: (v: string) => void;
}) {
  return (
    <label className="opt-field">
      <span className="label">{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} title={models[value]}>
        {Object.keys(models).map((m) => <option key={m} value={m}>{m}</option>)}
      </select>
      <span className="hint" id={`${explain.id}-${label}`} hidden={!explain.open}>{models[value]}</span>
    </label>
  );
}

function PctInput({ label, value, onChange, suffix = "%", title }: {
  label: ReactNode; value: string; onChange: (v: string) => void; suffix?: string; title?: string;
}) {
  return (
    <label className="opt-num" title={title}>
      <span className="label">{label}</span>
      <span className="opt-num-box">
        <input type="text" inputMode="decimal" value={value} onChange={(e) => onChange(e.target.value)} />
        {suffix && <span className="unit">{suffix}</span>}
      </span>
    </label>
  );
}

function SpecPanel({ options, draft, setDraft, onRun, running, error }: {
  options: EngineOptions; draft: Draft; setDraft: Dispatch<SetStateAction<Draft | null>>; onRun: () => void;
  running: boolean; error: string | null;
}) {
  const s = draft.spec;
  // functional updates: several clicks before a re-render must all count
  const edit = (f: (d: Draft) => Draft) => setDraft((d) => (d ? f(d) : d));
  const setText = (key: "topN" | "gross" | "netMin" | "netMax" | "maxWeight" | "gamma") =>
    (v: string) => edit((d) => ({ ...d, [key]: v }));
  const set = (patch: (spec: EngineSpec) => Partial<EngineSpec>) =>
    edit((d) => ({ ...d, spec: { ...d.spec, ...patch(d.spec) } }));
  const setUniverse = (patch: (u: EngineSpec["universe"]) => Partial<EngineSpec["universe"]>) =>
    set((spec) => ({ universe: { ...spec.universe, ...patch(spec.universe) } }));
  const toggleSector = (sector: string) => setUniverse((u) => ({
    sectors: u.sectors.includes(sector) ? u.sectors.filter((x) => x !== sector) : [...u.sectors, sector],
  }));
  const invalid = typeof fromDraft(draft) === "string" ? (fromDraft(draft) as string) : null;
  const longShort = s.constraints.kind === "long_short";
  const models = useHelp();

  return (
    <div className="panel opt-spec">
      <h2>Proposal spec · data through {options.data_date}</h2>

      <div className="opt-row">
        <span className="opt-key">Universe</span>
        <Chips values={["held", "sectors", "all"]} value={s.universe.mode}
               label={(v) => ({ held: "Held tickers", sectors: "Sectors", all: "Whole universe" })[v]}
               onChange={(mode) => setUniverse(() => ({ mode }))} />
        {s.universe.mode !== "held" && (
          <>
            <PctInput label="Top N by liquidity" value={draft.topN} suffix="" onChange={setText("topN")} />
            <label className="vol-check">
              <input type="checkbox" checked={s.universe.include_held}
                     onChange={(e) => setUniverse(() => ({ include_held: e.target.checked }))} /> include held tickers
            </label>
          </>
        )}
      </div>
      {s.universe.mode === "sectors" && (
        <div className="opt-row opt-sectors">
          <span className="opt-key" />
          <div className="chips">
            {options.sectors.map((sec) => (
              <button key={sec} className={`chip ${s.universe.sectors.includes(sec) ? "on" : ""}`}
                      onClick={() => toggleSector(sec)}>{sec}</button>
            ))}
          </div>
        </div>
      )}

      <div className="opt-row">
        <span className="opt-key">Horizon</span>
        <Chips values={HORIZONS} value={s.horizon} label={(h) => `${h}d`} onChange={(horizon) => set(() => ({ horizon }))} />
        <span className="opt-sub">trade at the next close, hold {s.horizon} session{s.horizon === 1 ? "" : "s"}</span>
      </div>

      <div className="opt-row opt-models">
        <span className="opt-key">
          Models
          <HelpMark open={models.open} onToggle={models.toggle}
                    controls={["Volatility", "Correlation", "Expected returns"].map((l) => `${models.id}-${l}`).join(" ")} />
        </span>
        <ModelSelect label="Volatility" value={s.vol_model} models={options.models.vol} explain={models}
                     onChange={(vol_model) => set(() => ({ vol_model }))} />
        <ModelSelect label="Correlation" value={s.corr_model} models={options.models.corr} explain={models}
                     onChange={(corr_model) => set(() => ({ corr_model }))} />
        <ModelSelect label="Expected returns" value={s.return_model} models={options.models.returns} explain={models}
                     onChange={(return_model) => set(() => ({ return_model }))} />
      </div>

      <div className="opt-row">
        <span className="opt-key">Limits</span>
        <Chips values={["long_short", "long_only"]} value={s.constraints.kind}
               label={(v) => (v === "long_short" ? "Long/short" : "Long-only")}
               onChange={(kind) => set((spec) => ({ constraints: { ...spec.constraints, kind } }))} />
        {longShort && (
          <>
            <PctInput label="Gross" value={draft.gross} onChange={setText("gross")} />
            <PctInput label="Net min" value={draft.netMin} onChange={setText("netMin")} />
            <PctInput label="Net max" value={draft.netMax} onChange={setText("netMax")} />
          </>
        )}
        <PctInput label="Max per ticker" value={draft.maxWeight} onChange={setText("maxWeight")} />
        <PctInput label={<>Risk aversion <span className="greek">γ</span></>} value={draft.gamma} suffix=""
                  title="Trade-off between expected return and variance over the holding window"
                  onChange={setText("gamma")} />
      </div>

      <div className="opt-actions">
        <button className="primary" onClick={onRun} disabled={running || invalid != null}>
          {running ? "Optimizing…" : "Propose"}
        </button>
        <span className="opt-note">{invalid ?? options.note}</span>
      </div>
      {error && <div className="error opt-error">{error}</div>}
    </div>
  );
}

// ---- results --------------------------------------------------------

// Where the expected return comes from, when it is not a forecast.
const RETURN_SOURCE: Record<string, string> = {
  implied_book: "implied by your book, not a forecast",
  zero: "cash rate only: no return model",
};

function Summary({ d }: { d: EngineDecision }) {
  const s = d.summary;
  const window = `${s.horizon} session${s.horizon === 1 ? "" : "s"}`;
  const source = RETURN_SOURCE[d.spec.return_model];
  return (
    <div className="panel metrics opt-summary">
      <div className="metric">
        <div className="label">Expected return</div>
        <div className="value">{pct(s.expected_return_ann)}</div>
        <div className="sub">annualized · {signed(s.expected_return, 2) || "0.00%"} over {window}</div>
        {source && <div className="sub opt-caveat">{source}</div>}
      </div>
      <div className="metric">
        <div className="label">Risk (vol)</div>
        <div className="value">{pct(s.vol_ann)}</div>
        <div className="sub" title="Reported = the larger of the model and the check that credits every hedge only with the average correlation">
          model {pct(s.vol_ann_model)} · flat check {pct(s.vol_ann_flat)}
        </div>
      </div>
      <div className="metric">
        <div className="label">Gross</div>
        <div className="value">{pct(s.gross, 0)}</div>
        <div className="sub">now {pct(s.gross_before, 0)}</div>
      </div>
      <div className="metric">
        <div className="label">Net</div>
        <div className="value">{pct(s.net, 0)}</div>
        <div className="sub">now {pct(s.net_before, 0)}</div>
      </div>
      <div className="metric">
        <div className="label">Turnover</div>
        <div className="value">{pct(s.turnover)}</div>
        <div className="sub">cost {(s.cost * 1e4).toFixed(1)} bp of the account</div>
      </div>
      <div className="metric">
        <div className="label">Limits binding</div>
        <div className="value opt-binding">{s.binding.length ? s.binding.map(limitLabel).join(" · ") : "none"}</div>
        <div className="sub">{s.names} names · {s.status}</div>
      </div>
    </div>
  );
}

function ProposalTable({ rows }: { rows: EngineRow[] }) {
  return (
    <div className="panel opt-table">
      <h2>Proposed book · why each ticker moves</h2>
      <div className="vol-table-wrap">
        <table className="vol-table opt-rows">
          <thead>
            <tr>
              <th>Ticker</th>
              <th title="Share of the account now (negative = short)">Now</th>
              <th title="Proposed share of the account">Target</th>
              <th title="Target minus now">Trade</th>
              <th title="Share of the proposed book's modeled variance">Risk</th>
              <th title="Forecast vol over the holding window, annualized">Vol</th>
              <th className="opt-reason-h">Reason</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.symbol} className={r.frozen ? "frozen" : ""}>
                <td title={r.sector ?? ""}>{r.symbol}</td>
                <td className={r.prev < 0 ? "neg" : ""}>{pct(r.prev)}</td>
                <td className={`strong ${r.target < 0 ? "neg" : ""}`}>{pct(r.target)}</td>
                <td className={r.trade > 5e-4 ? "pos" : r.trade < -5e-4 ? "neg" : "muted"}>{signed(r.trade)}</td>
                <td className="muted">{r.risk_share == null || r.frozen ? "" : pct(r.risk_share, 0)}</td>
                <td className="muted">{pct(r.vol_ann, 0)}</td>
                <td className="opt-reason">{r.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function SectorRisk({ d }: { d: EngineDecision }) {
  const max = Math.max(...d.risk_by_sector.map((x) => Math.abs(x.share)), 0.01);
  return (
    <div className="panel opt-sectors-risk">
      <Explained head="Risk by sector">Shares of the book's variance (Euler); a negative share is a hedge.</Explained>
      {d.risk_by_sector.map((x) => (
        <div key={x.sector} className="opt-bar-row" title={`${x.sector}: ${pct(x.share)} of modeled variance`}>
          <span className="opt-bar-label">{x.sector}</span>
          <span className="opt-bar-track">
            <span className={`opt-bar ${x.share < 0 ? "hedge" : ""}`} style={{ width: `${(Math.abs(x.share) / max) * 100}%` }} />
          </span>
          <span className="opt-bar-value">{pct(x.share, 0)}</span>
        </div>
      ))}
    </div>
  );
}

function Accuracy({ d }: { d: EngineDecision }) {
  const backtest = Object.entries(d.risk_check.backtest);
  const h = d.summary.horizon;
  return (
    <div className="panel opt-accuracy">
      <Explained head="How far to trust the risk number">
        Above 1, risk was understated. Heavily hedged books run above 1, so read their vol as a floor.
      </Explained>
      <p className="opt-text">Realized ÷ reported variance, H={h} · 1 is calibrated</p>
      <table className="opt-acc">
        <thead><tr><th>Books</th><th>Backtest 2020-26</th></tr></thead>
        <tbody>
          {backtest.map(([p, b]) => (
            <tr key={p}>
              <td>{PORTFOLIO_LABEL[p] ?? p}</td>
              <td>{b.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2 className="opt-sub-h">Where the numbers come from</h2>
      <dl className="opt-prov">
        {Object.entries(d.provenance).map(([k, v]) => (
          <div key={k}><dt>{k.replace("_", " ")}</dt><dd>{v}</dd></div>
        ))}
        {Object.entries(d.dropped).map(([why, syms]) => (
          <div key={why}><dt>left out</dt><dd>{syms.join(", ")}: {why}</dd></div>
        ))}
      </dl>
    </div>
  );
}

/** The portfolio engine on the current book: pick the universe, horizon and models, get an explained proposal. */
export default function OptimizerTab() {
  const [reload, setReload] = useState(0);
  const opts = useAsync(() => api.engineOptions(), [reload]);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [result, setResult] = useState<EngineDecision | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const run = async (d: Draft) => {
    const spec = fromDraft(d);
    if (typeof spec === "string") return;
    setRunning(true);
    setError(null);
    try {
      setResult(await api.engineDecide(spec));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    if (opts.data && draft == null) {
      const d = toDraft(opts.data.default);
      setDraft(d);
      void run(d);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [opts.data]);

  const stale = useMemo(() => result != null && draft != null && canon(fromDraft(draft)) !== canon(result.spec),
                        [draft, result]);

  const refresh = async () => {
    setRefreshing(true);
    try {
      await api.engineRefresh();
    } finally {
      setRefreshing(false);
      setDraft(null);
      setResult(null);
      setReload((n) => n + 1);
    }
  };

  if (opts.loading) return <div className="panel"><div className="spinner">Loading market data from BigQuery…</div></div>;
  if (opts.error) return <div className="panel"><h2>Optimizer</h2><div className="error">{opts.error}</div></div>;
  if (!opts.data || !draft) return null;

  return (
    <div className="opt">
      <SpecPanel options={opts.data} draft={draft} setDraft={setDraft} onRun={() => run(draft)}
                 running={running} error={error} />
      {result && stale && !running && (
        <div className="callout opt-stale-note">The spec changed: press Propose to update the proposal below.</div>
      )}
      {result && (
        <div className={stale || running ? "opt-stale" : ""}>
          <Summary d={result} />
          <div className="opt-grid">
            <ProposalTable rows={result.rows} />
            <div>
              <SectorRisk d={result} />
              <Accuracy d={result} />
            </div>
          </div>
          <div className="opt-footer">
            <span>Market data loaded {new Date(result.loaded_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
            <button className="ghost" onClick={refresh} disabled={refreshing}>{refreshing ? "Reloading…" : "Reload data"}</button>
          </div>
        </div>
      )}
    </div>
  );
}
