import { api } from "../api";
import { useAsync } from "../useAsync";
import { num, pct, usd } from "./format";

const signed = (x: number | null) => (x == null ? "-" : `${x > 0 ? "+" : ""}${pct(x)}`);

/** The masthead live tape: account value + headline risk (same numbers as the Overview's cards). */
export default function Tape() {
  const h = useAsync(() => api.holdings(), []);
  const r = useAsync(() => api.risk(365), []);

  const value = h.data?.market_value ?? null;
  const ret = r.data?.annualized_return_pct ?? null;
  const dd = r.data?.max_drawdown_pct ?? null;

  return (
    <div className="tape" aria-label="portfolio tape">
      <span className="item"><span className="k">Value</span><span className="v">{value == null ? "-" : usd(value)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Ret / yr</span><span className={`v ${ret != null && ret >= 0 ? "pos" : "neg"}`}>{signed(ret)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Vol / yr</span><span className="v">{pct(r.data?.annualized_vol_pct ?? null)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Sharpe</span><span className="v">{num(r.data?.sharpe ?? null)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Beta</span><span className="v">{num(r.data?.beta_to_spy ?? null)}</span></span>
      <span className="sep">◆</span>
      <span className="item"><span className="k">Max DD</span><span className={`v ${dd != null && dd < 0 ? "neg" : ""}`}>{pct(dd)}</span></span>
    </div>
  );
}
