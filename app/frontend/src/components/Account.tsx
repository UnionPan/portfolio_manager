import { useState } from "react";

import { DEMO_MODE, api } from "../api";
import type { Holdings, PositionsSync } from "../types";
import { usd } from "./format";

/** "2:14 PM" today, "Oct 8, 2:14 PM" otherwise. */
function when(iso: string): string {
  const d = new Date(iso);
  const time = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
  return d.toDateString() === new Date().toDateString()
    ? time
    : `${d.toLocaleDateString("en-US", { month: "short", day: "numeric" })}, ${time}`;
}

/** Extended trading before the 9:30 open is pre-market; after the 16:00 close, after hours (New York time). */
function extendedSession(iso: string): string {
  const hm = new Date(iso).toLocaleTimeString("en-GB", { timeZone: "America/New_York", hour: "2-digit", minute: "2-digit", hour12: false });
  return hm < "09:30" ? "pre-market" : "after hours";
}

/** Which prices the account value uses, as the Robinhood app would show them. */
/** When the stocks in the account value were priced: the latest trade, or a daily close. */
function pricedAt(h: Holdings): string | null {
  if (h.price_source === "extended" && h.priced_at) return `${extendedSession(h.priced_at)}, ${when(h.priced_at)}`;
  if (h.price_source === "overnight" && h.priced_at) return `overnight, ${when(h.priced_at)}`;
  if (h.price_source === "live" && h.priced_at) return `live, ${when(h.priced_at)}`;
  return h.prices_date
    ? `at the ${new Date(`${h.prices_date}T12:00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric" })} close`
    : null;
}

function syncLine(s: PositionsSync): string {
  if (s.synced_at && !s.edited_since_sync) {
    const next = s.auto && s.next_sync ? `next about ${when(s.next_sync)}` : "automatic sync off";
    return `Synced from Robinhood ${when(s.synced_at)} · ${next}`;
  }
  const saved = s.file_modified ? `, saved ${when(s.file_modified)}` : "";
  return `From positions.csv${saved} · not synced from Robinhood`;
}

/** The account at a glance: value, cash and exposure (weights are shares of the account value). */
export default function Account({
  data,
  sync,
  onSynced,
}: {
  data: Holdings;
  sync: PositionsSync | null;
  onSynced: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const refresh = async () => {
    setBusy(true);
    setFailure(null);
    try {
      await api.syncPositions();
      onSynced();
    } catch (e) {
      setFailure((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  // exposure counts the options' deltas; the position count is of stocks (they have a P&L entry)
  const positions = Object.entries(data.weights).filter(([t]) => t !== "CASH");
  const long = positions.reduce((s, [, w]) => s + Math.max(w, 0), 0);
  const short = positions.reduce((s, [, w]) => s + Math.max(-w, 0), 0);
  const stocks = positions.filter(([t]) => t in data.unrealized_pnl);
  const nShort = stocks.filter(([, w]) => w < 0).length;
  const value = data.market_value;
  const pct = (x: number) => `${(x * 100).toFixed(0)}%`;
  const error = failure ?? sync?.error;
  const priced = pricedAt(data);
  return (
    <div className="panel ov-account">
      <div className="ov-account-head">
        <h2>Account · {data.as_of}</h2>
        <button
          className="ghost"
          onClick={refresh}
          disabled={busy || DEMO_MODE}
          title={DEMO_MODE ? "Not available in the demo" : "Pull positions and cash from Robinhood now"}
        >
          {busy ? "Refreshing…" : "Refresh"}
        </button>
      </div>
      <div className="ov-account-main">
        <div>
          <div className="label">Account value</div>
          <div className="ov-big">{usd(value)}</div>
          <div className="sub" title={data.price_note ?? undefined}>
            {data.options_value !== 0 ? "stocks + options + cash" : "positions + cash"}
            {priced && <><br />{priced}</>}
          </div>
        </div>
        <div>
          <div className="label">Cash</div>
          <div className={`ov-big ${data.cash < 0 ? "neg" : ""}`}>{usd(data.cash)}</div>
          <div className="sub">{data.cash < 0 ? "borrowed on margin" : "uninvested"}</div>
        </div>
      </div>
      <dl className="ov-exposure">
        <div><dt>Long</dt><dd>{usd(long * value)} <span>{pct(long)}</span></dd></div>
        <div><dt>Short</dt><dd>{usd(short > 0 ? -short * value : 0)} <span>{pct(short)}</span></dd></div>
        <div><dt>Gross</dt><dd>{pct(long + short)}</dd></div>
        <div><dt>Net</dt><dd>{pct(long - short)}</dd></div>
        <div><dt>Positions</dt><dd>{stocks.length - nShort} long · {nShort} short</dd></div>
        {data.options_value !== 0 && (
          <div title="Open options at their marks from the last Refresh, moved by their deltas since. Δ is the stock they move like: they count that way in Long, Short and the risk">
            <dt>Options</dt>
            <dd className={data.options_value < 0 ? "neg" : ""}>{usd(data.options_value)} <span>Δ {usd(data.options_exposure)}</span></dd>
          </div>
        )}
      </dl>
      {data.missing_prices.length > 0 && (
        <p className="error">No price for {data.missing_prices.join(", ")}: left out of the value.</p>
      )}
      {sync && <p className="ov-sync">{syncLine(sync)}</p>}
      {error && <p className="error ov-sync-error">{error}</p>}
    </div>
  );
}
