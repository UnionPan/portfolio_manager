import type { BookRisk, Holdings } from "../types";
import Allocation from "./Allocation";
import { usd } from "./format";

/** Positions as a sector pie: point at a slice for its numbers, click a sector to open it. */
export default function Positions({ data, risk, riskError }: { data: Holdings; risk: BookRisk | null; riskError: string | null }) {
  // stock positions (an option's underlying alone has no P&L entry)
  const rows = Object.entries(data.weights).filter(([t]) => t !== "CASH" && t in data.unrealized_pnl);
  const longs = rows.filter(([, w]) => w >= 0).length;
  const pnl = rows.reduce((s, [t]) => s + (data.unrealized_pnl[t] ?? 0), 0);

  return (
    <div className="panel ov-positions">
      <div className="ov-positions-head">
        <h2>Positions</h2>
        <span className="ov-positions-summary">
          {longs} long · {rows.length - longs} short · unrealized P&amp;L{" "}
          <span className={pnl >= 0 ? "pos" : "neg"}>{usd(pnl)}</span>
        </span>
      </div>
      <Allocation holdings={data} risk={risk} riskError={riskError} />
    </div>
  );
}
