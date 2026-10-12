import { api } from "../api";
import { useAsync } from "../useAsync";
import Account from "./Account";
import Frontier from "./Frontier";
import Positions from "./Positions";
import Risk from "./Risk";

/** The account at a glance: frontier left, account and risk right, positions below. */
export default function Overview({ version, onSynced }: { version: number; onSynced: () => void }) {
  // `version` changes after a sync from Robinhood: every card reloads from the new positions.csv
  const holdings = useAsync(() => api.holdings(), [version]);
  const sync = useAsync(() => api.positionsSync(), [version]);
  return (
    <div className="panel-grid">
      <div><Frontier key={version} /></div>
      <div>
        {holdings.loading && <div className="panel"><div className="spinner">Loading the account…</div></div>}
        {holdings.error && <div className="panel"><h2>Account</h2><div className="error">{holdings.error}</div></div>}
        {holdings.data && (
          <Account data={holdings.data} sync={sync.data} onSynced={onSynced} />
        )}
        <Risk key={version} />
      </div>
      {holdings.data && <div className="span-2"><Positions data={holdings.data} /></div>}
    </div>
  );
}
