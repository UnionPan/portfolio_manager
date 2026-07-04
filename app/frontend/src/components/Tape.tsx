import { api } from "../api";
import { useAsync } from "../useAsync";

const usd0 = (x: number) =>
  x.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const sgn = (x: number | null, suffix = "") =>
  x == null ? "—" : `${x > 0 ? "+" : ""}${x.toFixed(2)}${suffix}`;

/** The masthead live tape: market value + headline risk in monospace. */
export default function Tape() {
  const h = useAsync(() => api.holdings(), []);
  const r = useAsync(() => api.risk(365), []);

  const mv = h.data?.market_value ?? null;
  const ret = r.data?.annualized_return_pct ?? null;
  const vol = r.data?.annualized_vol_pct ?? null;
  const sharpe = r.data?.sharpe ?? null;
  const beta = r.data?.beta_to_spy ?? null;
  const dd = r.data?.max_drawdown_pct ?? null;

  return (
    <div className="tape" aria-label="portfolio tape">
      <span className="item"><span className="k">MV</span><span className="v">{mv == null ? "—" : usd0(mv)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Ret</span><span className={`v ${ret != null && ret >= 0 ? "pos" : "neg"}`}>{sgn(ret, "%")}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Vol</span><span className="v">{vol == null ? "—" : `${vol.toFixed(2)}%`}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Sharpe</span><span className="v">{sharpe == null ? "—" : sharpe.toFixed(2)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">β SPY</span><span className="v">{beta == null ? "—" : beta.toFixed(2)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">MaxDD</span><span className={`v ${dd != null && dd < 0 ? "neg" : ""}`}>{sgn(dd, "%")}</span></span>
    </div>
  );
}
