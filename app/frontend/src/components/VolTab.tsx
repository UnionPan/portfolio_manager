import { useMemo, useState } from "react";

import { api } from "../api";
import type { VolOverview, VolRow } from "../types";
import { useAsync } from "../useAsync";
import VolDetail from "./VolDetail";
import { MODEL_LABEL, fmtVol } from "./volFormat";

type SortKey = "symbol" | "weight" | "forecast" | "ewma" | "realized_1d" | "realized_1m" | "vs_1m";

const COLUMNS: { key: SortKey; label: string; title: string }[] = [
  { key: "symbol", label: "Ticker", title: "Symbol (hover for the name)" },
  { key: "weight", label: "Pos", title: "Share of the account; negative = short" },
  { key: "forecast", label: "Fcst", title: "Champion forecast for the holding window, annualized" },
  { key: "ewma", label: "EWMA", title: "Baseline forecast for the holding window, annualized" },
  { key: "realized_1d", label: "Last", title: "Realized vol of the latest session, annualized" },
  { key: "realized_1m", label: "1M", title: "Realized vol over the past month (22 sessions), annualized" },
  { key: "vs_1m", label: "Δ 1M", title: "Forecast vs the past month: above 0 means vol is expected to rise" },
];

function pctSigned(x: number | null, digits = 1): string {
  if (x == null) return "-";
  const shown = Math.abs(x * 100).toFixed(digits);
  if (Number(shown) === 0) return `${shown}%`;  // no "−0%"
  return `${x > 0 ? "+" : "−"}${shown}%`;
}

/** The curated theme (docs/themes.md), or FactSet's sector for a row without one. */
const themeOf = (r: VolRow): string => r.theme || r.sector;

function compare(a: VolRow, b: VolRow, key: SortKey): number {
  const x = a[key];
  const y = b[key];
  if (x == null && y == null) return 0;
  if (x == null) return 1;   // missing values last, whatever the direction
  if (y == null) return -1;
  return typeof x === "string" ? x.localeCompare(y as string) : (x as number) - (y as number);
}

function defaultSymbol(data: VolOverview): string | null {
  const held = data.rows.filter((r) => r.weight != null && r.forecast != null);
  held.sort((a, b) => Math.abs(b.weight as number) - Math.abs(a.weight as number));
  if (held.length) return held[0].symbol;
  return data.rows.find((r) => r.symbol === "SPY")?.symbol ?? data.rows[0]?.symbol ?? null;
}

const ALL_HORIZONS = [1, 3, 5, 10, 21];

function HorizonPicker({ data, horizon, onChange }: {
  data: VolOverview; horizon: number; onChange: (h: number) => void;
}) {
  return (
    <div className="vol-horizons">
      <span className="label">Holding horizon</span>
      <div className="chips">
        {ALL_HORIZONS.map((h) => (
          <button key={h} className={`chip range ${h === horizon ? "on" : ""}`} onClick={() => onChange(h)}
                  title={data.horizons.includes(h) ? `${h} sessions` : `${h} sessions: no model trained yet`}
                  disabled={!data.horizons.includes(h) && h !== horizon}>
            {h}d
          </button>
        ))}
      </div>
      <span className="sub">
        trade at the next close, hold {horizon} session{horizon === 1 ? "" : "s"} (sessions t+{1 + data.lag}..t+{data.lag + horizon})
      </span>
    </div>
  );
}

function Summary({ data, onRefresh, refreshing }: { data: VolOverview; onRefresh: () => void; refreshing: boolean }) {
  const champ = data.models.find((m) => m.is_champion);
  const base = data.models.find((m) => m.is_baseline);
  const edge = champ && base ? champ.qlike_backtest / base.qlike_backtest - 1 : null;
  const loaded = new Date(data.loaded_at);
  return (
    <div className="panel metrics vol-summary">
      <div className="metric">
        <div className="label">Data through</div>
        <div className="value">{data.data_date ?? "-"}</div>
      </div>
      <div className="metric">
        <div className="label">Forecast made</div>
        <div className="value">{data.forecast_date ?? "-"}</div>
        <div className="sub">for the {data.horizon} session{data.horizon === 1 ? "" : "s"} after the next close</div>
      </div>
      <div className="metric">
        <div className="label">Champion</div>
        <div className="value">
          {data.champion ? `${data.champion.model_name} v${data.champion.model_version}` : "-"}
        </div>
        <div className="sub">
          {champ ? MODEL_LABEL(champ.name) : "no champion served"}
          {data.serving?.source === "cache" && (
            <span className="neg" title={data.serving.error ?? undefined}> · from the local cache: MLflow unreachable</span>
          )}
        </div>
      </div>
      <div className="metric">
        <div className="label">Backtest QLIKE</div>
        <div className="value">{champ ? champ.qlike_backtest.toFixed(3) : "-"}</div>
        <div className="sub">
          {base && `EWMA ${base.qlike_backtest.toFixed(3)}`}
          {edge != null && <span className={edge < 0 ? "pos" : "neg"}> · {pctSigned(edge, 0)}</span>}
        </div>
      </div>
      <div className="metric vol-refresh">
        <div className="label">Loaded {loaded.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</div>
        <button className="ghost" onClick={onRefresh} disabled={refreshing}>
          {refreshing ? "Reloading…" : "Reload data"}
        </button>
      </div>
    </div>
  );
}

function UniverseTable({ rows, selected, onSelect }: {
  rows: VolRow[]; selected: string | null; onSelect: (s: string) => void;
}) {
  const [theme, setTheme] = useState("all");
  const [query, setQuery] = useState("");
  const [heldOnly, setHeldOnly] = useState(false);
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: "forecast", desc: true });

  const themes = useMemo(() => Array.from(new Set(rows.map(themeOf))).sort(), [rows]);
  const shown = useMemo(() => {
    const q = query.trim().toUpperCase();
    const out = rows.filter((r) =>
      (theme === "all" || themeOf(r) === theme) &&
      (!heldOnly || r.weight != null) &&
      (!q || r.symbol.includes(q) || r.name.toUpperCase().includes(q)));
    out.sort((a, b) => {
      const c = compare(a, b, sort.key);
      const nullLast = a[sort.key] == null || b[sort.key] == null;
      return sort.desc && !nullLast ? -c : c;
    });
    return out;
  }, [rows, theme, query, heldOnly, sort]);

  const clickHeader = (key: SortKey) =>
    setSort((s) => (s.key === key ? { key, desc: !s.desc } : { key, desc: key !== "symbol" }));

  return (
    <div className="panel vol-universe">
      <h2>Trading universe · {shown.length} of {rows.length}</h2>
      <div className="vol-filters">
        <input type="text" placeholder="Search ticker or name" value={query}
               onChange={(e) => setQuery(e.target.value)} />
        <select value={theme} onChange={(e) => setTheme(e.target.value)}>
          <option value="all">All themes</option>
          {themes.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        <label className="vol-check">
          <input type="checkbox" checked={heldOnly} onChange={(e) => setHeldOnly(e.target.checked)} /> Held
        </label>
      </div>
      <div className="vol-table-wrap">
        <table className="vol-table">
          <thead>
            <tr>
              {COLUMNS.map((c) => (
                <th key={c.key} title={c.title} onClick={() => clickHeader(c.key)}
                    className={sort.key === c.key ? "sorted" : ""}>
                  {c.label}{sort.key === c.key ? (sort.desc ? " ▾" : " ▴") : ""}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.symbol} onClick={() => onSelect(r.symbol)}
                  className={`${r.symbol === selected ? "selected" : ""} ${r.weight != null ? "held" : ""}`}>
                <td title={`${r.name} · ${themeOf(r)}`}>{r.symbol}</td>
                <td className={r.weight != null && r.weight < 0 ? "neg" : ""}>
                  {r.weight == null ? "" : `${(r.weight * 100).toFixed(1)}%`}
                </td>
                <td className="strong">{fmtVol(r.forecast)}</td>
                <td className="muted">{fmtVol(r.ewma)}</td>
                <td>{fmtVol(r.realized_1d)}</td>
                <td>{fmtVol(r.realized_1m)}</td>
                <td className={r.vs_1m == null ? "muted" : r.vs_1m > 0.1 ? "neg" : r.vs_1m < -0.1 ? "pos" : ""}>
                  {pctSigned(r.vs_1m, 0)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Forecast vs realized volatility for the trading universe (vol pipeline on GCP). */
export default function VolTab() {
  const [reload, setReload] = useState(0);
  const [horizon, setHorizon] = useState(3);
  const [refreshing, setRefreshing] = useState(false);
  const { data, loading, error } = useAsync(() => api.volOverview(horizon), [reload, horizon]);
  const [selected, setSelected] = useState<string | null>(null);

  const refresh = async () => {
    setRefreshing(true);
    try {
      await api.volRefresh();
    } finally {
      setRefreshing(false);
      setReload((n) => n + 1);
    }
  };

  if (loading) return <div className="panel"><div className="spinner">Loading volatility data from BigQuery…</div></div>;
  if (error) return <div className="panel"><h2>Volatility</h2><div className="error">{error}</div></div>;
  if (!data) return null;

  const symbol = selected ?? defaultSymbol(data);
  return (
    <div>
      <HorizonPicker data={data} horizon={horizon} onChange={setHorizon} />
      <Summary data={data} onRefresh={refresh} refreshing={refreshing} />
      <div className="vol-grid">
        <UniverseTable rows={data.rows} selected={symbol} onSelect={setSelected} />
        {symbol && (
          <VolDetail key={`${symbol}-${reload}-${horizon}`} symbol={symbol} overview={data}
                     row={data.rows.find((r) => r.symbol === symbol) ?? null} />
        )}
      </div>
      {data.held_outside_universe.length > 0 && (
        <div className="callout">
          Held but not in the trading universe (no data collected):{" "}
          {data.held_outside_universe.join(", ")}. Add them to pipeline/universe.csv to track them.
        </div>
      )}
    </div>
  );
}
