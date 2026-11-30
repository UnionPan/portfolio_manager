import type { BookRisk } from "../types";
import { usd } from "./format";
import { HelpMark, HelpText, useHelp } from "./Help";

const HORIZONS = [1, 3, 5, 10, 21];
const BAD_CASE_Z = 1.645;   // a 1-in-20 move for a normal distribution

const pct = (x: number, digits = 1) => `${x < 0 ? "−" : ""}${Math.abs(x * 100).toFixed(digits)}%`;

const day = (iso: string) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric" });

function timing(t: string | null): string {
  return t === "am" ? "before the open" : t === "pm" ? "after the close" : "time unconfirmed";
}

/** The book's risk over the next few sessions, from the engine's forecasts (HAR vols x QIS correlations). */
export default function Risk({ data, error, loading, value, horizon, onHorizon }: {
  data: BookRisk | null; error: string | null; loading: boolean; value: number | null;
  horizon: number; onHorizon: (h: number) => void;
}) {
  const help = useHelp();
  const head = (
    <div className="ov-risk-head">
      <h2>Risk · next {horizon} {horizon === 1 ? "session" : "sessions"}<HelpMark open={help.open} onToggle={help.toggle} controls={help.id} /></h2>
      <div className="chips">
        {HORIZONS.map((h) => (
          <button key={h} className={`chip range ${h === horizon ? "on" : ""}`} onClick={() => onHorizon(h)}>{h}d</button>
        ))}
      </div>
    </div>
  );
  const explained = (
    <HelpText id={help.id} open={help.open}>
      {data && <>The {horizon} {horizon === 1 ? "session" : "sessions"} after the close of {day(data.as_of)}, the newest bar in the data. </>}
      Forecast volatilities (HAR) and correlations (QIS); "risk" is each ticker's share of the book's variance, "held" its
      share of the account.
    </HelpText>
  );
  if (error) return <div className="panel ov-risk">{head}{explained}<div className="error">{error}</div></div>;
  if (!data || value == null || data.sigma == null)
    return <div className="panel ov-risk">{head}{explained}<div className="spinner">{loading ? "Forecasting the book's risk…" : "-"}</div></div>;

  const sigma = data.sigma;
  const drivers = Object.entries(data.names)
    .filter(([, n]) => n.risk_share != null)
    .sort((a, b) => (b[1].risk_share ?? 0) - (a[1].risk_share ?? 0))
    .slice(0, 5);
  const top = Math.max(...drivers.map(([, n]) => Math.abs(n.risk_share ?? 0)), 0.01);
  const sectors = Object.entries(data.by_sector).sort((a, b) => b[1].risk_share - a[1].risk_share).slice(0, 4);
  const beta = data.beta_adjusted_net;
  const missing = Object.keys(data.not_modeled);

  return (
    <div className={`panel ov-risk ${loading ? "fr-busy" : ""}`}>
      {head}
      {explained}
      <dl className="ov-risk-moves">
        <div title="One standard deviation of the account's forecast return: about two windows in three stay inside it">
          <dt>Typical move</dt><dd>±{usd(sigma * value)} <span>±{pct(sigma)}</span></dd>
        </div>
        <div title="A 1-in-20 loss if returns were normal; fat tails make the real one worse">
          <dt>Bad case (1 in 20)</dt><dd className="neg">{usd(-BAD_CASE_Z * sigma * value)} <span>{pct(-BAD_CASE_Z * sigma)}</span></dd>
        </div>
        <div title="Positions weighted by their beta to SPY (1 year of daily returns): the S&P 500 exposure this book behaves like">
          <dt>Market exposure</dt>
          <dd>{beta == null ? "-" : <>{usd(beta * value)} <span>{beta.toFixed(2)}x the account</span></>}</dd>
        </div>
      </dl>

      <table className="ov-risk-drivers">
        <thead>
          <tr><th colSpan={2}>Driving the risk</th><th>risk</th><th>held</th></tr>
        </thead>
        <tbody>
          {drivers.map(([s, n]) => (
            <tr key={s}>
              <td>{s}</td>
              <td className="ov-bar-col"><span className="ov-bar-track"><span className="ov-bar" style={{ width: `${(Math.abs(n.risk_share ?? 0) / top) * 100}%` }} /></span></td>
              <td>{pct(n.risk_share ?? 0, 0)}</td>
              <td className="muted">{pct(n.weight, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="ov-risk-line"><span className="k">By sector</span>{sectors.map(([s, v]) => `${s} ${pct(v.risk_share, 0)}`).join(" · ")}</p>
      <p className="ov-risk-line">
        <span className="k">Earnings</span>
        {data.earnings.length === 0 ? "none of your tickers report in this window"
          : data.earnings.map((e) => `${e.symbol} ${day(e.date)}, ${timing(e.timing)}`).join(" · ")}
      </p>
      {missing.length > 0 && <p className="chart-note">Not modeled, under 3 months of history: {missing.join(", ")}.</p>}
    </div>
  );
}
