import { useState } from "react";

import type { BookRisk, Holdings } from "../types";
import Allocation from "./Allocation";
import { usd } from "./format";

const STORAGE_KEY = "overview.positions.open";

function readOpen(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

/** Positions: a sector pie to click through, and every position in a table (collapsible). */
export default function Positions({ data, risk, riskError }: { data: Holdings; risk: BookRisk | null; riskError: string | null }) {
  const [open, setOpen] = useState<boolean>(readOpen);
  const toggle = () => {
    const next = !open;
    setOpen(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next ? "1" : "0");
    } catch {
      /* private mode */
    }
  };

  const rows = Object.entries(data.weights).filter(([t]) => t !== "CASH");
  const longs = rows.filter(([, w]) => w >= 0).sort((a, b) => b[1] - a[1]);
  const shorts = rows.filter(([, w]) => w < 0).sort((a, b) => a[1] - b[1]);
  const max = Math.max(...rows.map(([, w]) => Math.abs(w)), 0.01);
  const pnl = rows.reduce((s, [t]) => s + (data.unrealized_pnl[t] ?? 0), 0);
  const unknown = rows.filter(([t]) => data.unrealized_pnl[t] == null).map(([t]) => t);

  return (
    <div className="panel ov-positions">
      <div className="ov-positions-head">
        <h2>Positions</h2>
        <span className="ov-positions-summary">
          {longs.length} long · {shorts.length} short · unrealized P&amp;L{" "}
          <span className={pnl >= 0 ? "pos" : "neg"}>{usd(pnl)}</span>
        </span>
        <button className="ghost" onClick={toggle} aria-expanded={open} aria-controls="ov-positions-table">
          {open ? "Hide table" : "Show table"}
        </button>
      </div>
      <Allocation holdings={data} risk={risk} riskError={riskError} />
      {open && (
        <div id="ov-positions-table">
          <table className="ov-table">
            <thead>
              <tr>
                <th>Ticker</th>
                <th colSpan={2}>Share of account</th>
                <th>Today</th>
                <th>Unrealized P&amp;L</th>
              </tr>
            </thead>
            <tbody>
              {[...longs, ...shorts].map(([ticker, w], i) => {
                const p = data.unrealized_pnl[ticker];
                const d = data.day_change?.[ticker] ?? null;
                return (
                  <tr key={ticker} className={i === longs.length && i > 0 ? "ov-first-short" : ""}>
                    <td>{ticker}{w < 0 && <span className="ov-short-tag">short</span>}</td>
                    <td className="ov-bar-col">
                      <span className="ov-bar-track">
                        <span className={`ov-bar ${w < 0 ? "short" : ""}`} style={{ width: `${(Math.abs(w) / max) * 100}%` }} />
                      </span>
                    </td>
                    <td className={w < 0 ? "neg" : ""}>{(w * 100).toFixed(1).replace("-", "−")}%</td>
                    <td className={d == null ? "muted" : d >= 0 ? "pos" : "neg"}>{d == null ? "-" : usd(d)}</td>
                    <td className={p == null ? "muted" : p >= 0 ? "pos" : "neg"}>{p == null ? "-" : usd(p)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {unknown.length > 0 && (
            <p className="chart-note">
              No cost basis for {unknown.join(", ")}, so no P&amp;L; Robinhood does not report an average price for
              shorts through the export.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
