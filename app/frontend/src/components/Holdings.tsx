import { api } from "../api";
import { useAsync } from "../useAsync";

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const usd = (x: number) =>
  x.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

export default function Holdings() {
  const { data, loading, error } = useAsync(() => api.holdings(), []);

  if (loading) return <div className="spinner">Loading holdings…</div>;
  if (error) return <div className="error">{error}</div>;
  if (!data) return null;

  const rows = Object.entries(data.weights).sort((a, b) => b[1] - a[1]);

  return (
    <div>
      <div className="panel metrics">
        <div className="metric">
          <div className="label">Market value</div>
          <div className="value">{usd(data.market_value)}</div>
        </div>
        <div className="metric">
          <div className="label">Cash</div>
          <div className="value">{usd(data.cash)}</div>
        </div>
        <div className="metric">
          <div className="label">Positions</div>
          <div className="value">{data.n_positions}</div>
        </div>
        <div className="metric">
          <div className="label">As of</div>
          <div className="value">{data.as_of}</div>
        </div>
      </div>

      <div className="panel">
        <h2>Weights & unrealized P&L</h2>
        <table>
          <thead>
            <tr>
              <th>Ticker</th>
              <th>Weight</th>
              <th>Unrealized P&L</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([ticker, w]) => {
              const pnl = data.unrealized_pnl[ticker];
              return (
                <tr key={ticker}>
                  <td>{ticker}</td>
                  <td>{pct(w)}</td>
                  <td className={pnl == null ? "muted" : pnl >= 0 ? "pos" : "neg"}>
                    {ticker === "CASH" || pnl == null ? "—" : usd(pnl)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {data.missing_prices.length > 0 && (
          <p className="error">Missing prices: {data.missing_prices.join(", ")}</p>
        )}
      </div>
    </div>
  );
}
