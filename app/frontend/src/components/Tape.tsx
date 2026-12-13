import { api } from "../api";
import { useAsync } from "../useAsync";
import { usd } from "./format";

const pctOf = (x: number, base: number) =>
  `${x >= 0 ? "+" : "−"}${Math.abs((x / base) * 100).toFixed(1)}%`;

function syncedAt(iso: string): string {
  const d = new Date(iso);
  const time = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
  return d.toDateString() === new Date().toDateString()
    ? time
    : `${d.toLocaleDateString("en-US", { month: "short", day: "numeric" })} ${time}`;
}

/** The masthead tape: the account right now (value, today's move, open P&L, leverage, margin, options). */
export default function Tape() {
  const h = useAsync(() => api.holdings(), []);
  const s = useAsync(() => api.positionsSync(), []);
  const d = h.data;
  if (!d) return <div className="tape" aria-label="account tape"><span className="item"><span className="k">Account</span><span className="v">{h.error ? "unavailable" : "…"}</span></span></div>;

  const positions = Object.entries(d.weights).filter(([t]) => t !== "CASH");
  const gross = positions.reduce((acc, [, w]) => acc + Math.abs(w), 0);
  const known = Object.values(d.unrealized_pnl).filter((x): x is number => x != null);
  const unrealized = known.reduce((a, b) => a + b, 0);
  const partial = known.length < Object.keys(d.unrealized_pnl).length;
  const day = d.day_pnl;
  const sync = s.data;
  const source = sync?.synced_at && !sync.edited_since_sync ? `Synced ${syncedAt(sync.synced_at)}` : "positions.csv";

  return (
    <div className="tape" aria-label="account tape">
      <span className="item"><span className="k">Value</span><span className="v">{usd(d.market_value)}</span></span>
      <span className="sep">◆</span>
      <span className="item" title={d.prices_date ? `Since the close before ${d.prices_date}` : undefined}>
        <span className="k">Today</span>
        {day == null ? <span className="v">-</span> : (
          <span className={`v ${day >= 0 ? "pos" : "neg"}`}>{usd(day)} <span className="tape-pct">{pctOf(day, d.market_value - day)}</span></span>
        )}
      </span>
      <span className="sep">◆</span>
      <span className="item" title={partial ? "Leaves out positions without a cost basis" : undefined}>
        <span className="k">Unrealized</span>
        <span className={`v ${unrealized >= 0 ? "pos" : "neg"}`}>{usd(unrealized)}{partial ? "*" : ""}</span>
      </span>
      <span className="sep">◆</span>
      <span className="item" title="Long plus short positions over the account value, options as the stock they move like">
        <span className="k">Leverage</span><span className="v">{gross.toFixed(2)}x</span>
      </span>
      <span className="sep">◆</span>
      {d.cash < 0 ? (
        <span className="item"><span className="k">Margin</span><span className="v neg">{usd(-d.cash)}</span></span>
      ) : (
        <span className="item"><span className="k">Cash</span><span className="v">{usd(d.cash)}</span></span>
      )}
      {d.options_value !== 0 && (
        <>
          <span className="sep">◆</span>
          <span className="item" title="Open options at their marks from the last Refresh, moved by their deltas since">
            <span className="k">Options</span><span className={`v ${d.options_value < 0 ? "neg" : ""}`}>{usd(d.options_value)}</span>
          </span>
        </>
      )}
      <span className="tape-source">{source}</span>
    </div>
  );
}
