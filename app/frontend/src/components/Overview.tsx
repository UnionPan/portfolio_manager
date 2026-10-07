import { api } from "../api";
import { useAsync } from "../useAsync";
import Account from "./Account";
import Frontier from "./Frontier";
import Positions from "./Positions";
import Risk from "./Risk";

/** The account at a glance: frontier left, account and risk right, positions below. */
export default function Overview() {
  const holdings = useAsync(() => api.holdings(), []);
  return (
    <div className="panel-grid">
      <div><Frontier /></div>
      <div>
        {holdings.loading && <div className="panel"><div className="spinner">Loading the account…</div></div>}
        {holdings.error && <div className="panel"><h2>Account</h2><div className="error">{holdings.error}</div></div>}
        {holdings.data && <Account data={holdings.data} />}
        <Risk />
      </div>
      {holdings.data && <div className="span-2"><Positions data={holdings.data} /></div>}
    </div>
  );
}
