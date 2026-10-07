import type { Holdings } from "../types";
import { usd } from "./format";

/** The account at a glance: value, cash and exposure (weights are shares of the account value). */
export default function Account({ data }: { data: Holdings }) {
  const positions = Object.entries(data.weights).filter(([t]) => t !== "CASH");
  const long = positions.reduce((s, [, w]) => s + Math.max(w, 0), 0);
  const short = positions.reduce((s, [, w]) => s + Math.max(-w, 0), 0);
  const nShort = positions.filter(([, w]) => w < 0).length;
  const value = data.market_value;
  const pct = (x: number) => `${(x * 100).toFixed(0)}%`;
  return (
    <div className="panel ov-account">
      <h2>Account · {data.as_of}</h2>
      <div className="ov-account-main">
        <div>
          <div className="label">Account value</div>
          <div className="ov-big">{usd(value)}</div>
          <div className="sub">positions + cash</div>
        </div>
        <div>
          <div className="label">Cash</div>
          <div className={`ov-big ${data.cash < 0 ? "neg" : ""}`}>{usd(data.cash)}</div>
          <div className="sub">{data.cash < 0 ? "borrowed on margin" : "uninvested"}</div>
        </div>
      </div>
      <dl className="ov-exposure">
        <div><dt>Long</dt><dd>{usd(long * value)} <span>{pct(long)}</span></dd></div>
        <div><dt>Short</dt><dd>{usd(-short * value)} <span>{pct(short)}</span></dd></div>
        <div><dt>Gross</dt><dd>{pct(long + short)}</dd></div>
        <div><dt>Net</dt><dd>{pct(long - short)}</dd></div>
        <div><dt>Positions</dt><dd>{positions.length - nShort} long · {nShort} short</dd></div>
      </dl>
      {data.missing_prices.length > 0 && (
        <p className="error">No price for {data.missing_prices.join(", ")}: left out of the value.</p>
      )}
    </div>
  );
}
