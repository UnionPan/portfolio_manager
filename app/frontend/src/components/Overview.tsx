import { useState } from "react";

import { api } from "../api";
import { useAsync } from "../useAsync";
import Account from "./Account";
import { CardBoundary } from "./ErrorBoundary";
import Frontier from "./Frontier";
import Positions from "./Positions";
import Risk from "./Risk";

/** The account at a glance: frontier left, account and risk right, positions below. */
export default function Overview({ version, onSynced }: { version: number; onSynced: () => void }) {
  // `version` changes after a sync from Robinhood: every card reloads from the new positions.csv
  const holdings = useAsync(() => api.holdings(), [version]);
  const sync = useAsync(() => api.positionsSync(), [version]);
  const [horizon, setHorizon] = useState(3);
  const risk = useAsync(() => api.bookRisk(horizon), [version, horizon]);
  return (
    <div className="panel-grid">
      <div><CardBoundary title="Efficient frontier"><Frontier key={version} /></CardBoundary></div>
      <div>
        {holdings.loading && <div className="panel"><div className="spinner">Loading the account…</div></div>}
        {holdings.error && <div className="panel"><h2>Account</h2><div className="error">{holdings.error}</div></div>}
        {holdings.data && (
          <CardBoundary title="Account"><Account data={holdings.data} sync={sync.data} onSynced={onSynced} /></CardBoundary>
        )}
        <CardBoundary title="Risk">
          <Risk data={risk.data} error={risk.error} loading={risk.loading} value={holdings.data?.market_value ?? null}
                horizon={horizon} onHorizon={setHorizon} />
        </CardBoundary>
      </div>
      {holdings.data && (
        <div className="span-2">
          <CardBoundary title="Positions"><Positions data={holdings.data} risk={risk.data} riskError={risk.error} /></CardBoundary>
        </div>
      )}
    </div>
  );
}
