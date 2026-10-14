import { useMemo, useState } from "react";
import { Cell, Pie, PieChart } from "recharts";

import type { BookRisk, Holdings } from "../types";
import { usd } from "./format";

// Warm editorial palette, one hue per sector (largest sector first).
const PALETTE = ["#b5532d", "#c98a2e", "#5f8a4b", "#3d7486", "#7a5c99", "#a3434f",
                 "#8a7a3d", "#4e6e5d", "#9c6b3f", "#5b6f9e", "#b07aa1", "#7d7466",
                 "#2f6b62", "#c4a35a", "#6d3b52", "#93a8b8"];
const HATCH = "#f3ecdc";

interface Name {
  ticker: string;
  sector: string;
  industry: string | null;     // FactSet industry, shown in the ticker's detail card
  weight: number;              // share of the account, negative for a short
  value: number;               // $
  pnl: number | null;
  today: number | null;
  vol: number | null;
  risk: number | null;
}

interface Sector {
  sector: string;
  gross: number;               // sum of |weight|: the slice size
  net: number;
  risk: number | null;
  names: Name[];
  color: string;
}

function pctText(x: number | null, digits = 1): string {
  if (x == null) return "-";
  const shown = Math.abs(x * 100).toFixed(digits);
  return `${x < 0 && Number(shown) !== 0 ? "−" : ""}${shown}%`;   // no "−0%"
}
const signedUsd = (x: number | null) => (x == null ? "-" : `${x > 0 ? "+" : ""}${usd(x)}`);
const tone = (x: number | null) => (x == null ? "muted" : x >= 0 ? "pos" : "neg");

function buildSectors(h: Holdings, risk: BookRisk | null): Sector[] {
  const groups = new Map<string, Name[]>();
  for (const [ticker, weight] of Object.entries(h.weights)) {
    if (ticker === "CASH") continue;
    const r = risk?.names[ticker];
    const sector = h.sectors?.[ticker] ?? r?.sector ?? "Unclassified";
    const name: Name = {
      ticker, sector, industry: h.industries?.[ticker] ?? null, weight, value: weight * h.market_value,
      pnl: h.unrealized_pnl[ticker] ?? null, today: h.day_change?.[ticker] ?? null,
      vol: r?.vol_ann ?? null, risk: r?.risk_share ?? null,
    };
    groups.set(sector, [...(groups.get(sector) ?? []), name]);
  }
  return [...groups.entries()]
    .map(([sector, names]) => ({
      sector,
      names: names.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)),
      gross: names.reduce((s, n) => s + Math.abs(n.weight), 0),
      net: names.reduce((s, n) => s + n.weight, 0),
      risk: risk ? names.reduce((s, n) => s + (n.risk ?? 0), 0) : null,
      color: "",
    }))
    .sort((a, b) => b.gross - a.gross)
    .map((s, i) => ({ ...s, color: PALETTE[i % PALETTE.length] }));
}

// Names inside a sector get their own distinct hues (shades of one color blur together).
const NAME_PALETTE = ["#3d7486", "#c98a2e", "#a3434f", "#5f8a4b", "#7a5c99", "#b5532d",
                      "#5b6f9e", "#8a7a3d", "#b07aa1", "#4e6e5d", "#9c6b3f", "#7d7466"];
const nameColor = (i: number) => NAME_PALETTE[i % NAME_PALETTE.length];

function Hatches({ ids }: { ids: [string, string][] }) {
  return (
    <defs>
      {ids.map(([id, color]) => (
        <pattern key={id} id={id} patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={color} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={HATCH} strokeWidth="2.2" />
        </pattern>
      ))}
    </defs>
  );
}

function Detail({ sector, name, nameFill, total }: { sector: Sector | null; name: Name | null; nameFill: string | null; total: number }) {
  if (name) {
    return (
      <div className="alloc-detail">
        <div className="alloc-detail-head">
          {nameFill && <span className="alloc-swatch" style={{ background: nameFill }} />}
          <span className="alloc-ticker">{name.ticker}</span>
          {name.weight < 0 && <span className="ov-short-tag">short</span>}
          <span className="muted">{name.industry ?? name.sector}</span>
        </div>
        <dl>
          <div><dt>Share of account</dt><dd className={name.weight < 0 ? "neg" : ""}>{pctText(name.weight)}</dd></div>
          <div><dt>Value</dt><dd>{usd(name.value)}</dd></div>
          <div><dt>Today</dt><dd className={tone(name.today)}>{signedUsd(name.today)}</dd></div>
          <div><dt>Unrealized P&amp;L</dt><dd className={tone(name.pnl)}>{signedUsd(name.pnl)}</dd></div>
          <div title="Annualized, from the engine's 3-session forecast (HAR)"><dt>Forecast vol</dt><dd>{pctText(name.vol, 0)}</dd></div>
          <div title="Its share of the book's forecast variance (can be negative for a hedge)"><dt>Share of risk</dt><dd>{pctText(name.risk, 0)}</dd></div>
        </dl>
      </div>
    );
  }
  if (sector) {
    const today = sector.names.every((n) => n.today == null) ? null : sector.names.reduce((s, n) => s + (n.today ?? 0), 0);
    const pnl = sector.names.reduce((s, n) => s + (n.pnl ?? 0), 0);
    return (
      <div className="alloc-detail">
        <div className="alloc-detail-head">
          <span className="alloc-swatch" style={{ background: sector.color }} />
          <span className="alloc-ticker">{sector.sector}</span>
          <span className="muted">{sector.names.length} {sector.names.length === 1 ? "ticker" : "tickers"}</span>
        </div>
        <dl>
          <div><dt>Share of account</dt><dd>{pctText(sector.net)}{sector.gross - Math.abs(sector.net) > 1e-6 && <span className="muted"> net · {pctText(sector.gross)} gross</span>}</dd></div>
          <div><dt>Value</dt><dd>{usd(sector.net * total)}</dd></div>
          <div><dt>Today</dt><dd className={tone(today)}>{signedUsd(today)}</dd></div>
          <div><dt>Unrealized P&amp;L</dt><dd className={tone(pnl)}>{signedUsd(pnl)}</dd></div>
          <div title="Its share of the book's forecast variance"><dt>Share of risk</dt><dd>{pctText(sector.risk, 0)}</dd></div>
        </dl>
        <p className="chart-note">Point at a slice for one ticker; click a sector to open it.</p>
      </div>
    );
  }
  return null;
}

/** Positions as a sector pie: click a sector for a small pie of its tickers, a ticker for its details. */
export default function Allocation({ holdings, risk, riskError }: { holdings: Holdings; risk: BookRisk | null; riskError: string | null }) {
  const sectors = useMemo(() => buildSectors(holdings, risk), [holdings, risk]);
  const [picked, setPicked] = useState<string | null>(null);
  const [nameId, setNameId] = useState<string | null>(null);          // clicked: stays shown
  const [hoverSector, setHoverSector] = useState<string | null>(null);
  const [hoverName, setHoverName] = useState<string | null>(null);
  const sector = sectors.find((s) => s.sector === picked) ?? sectors[0] ?? null;
  const pick = (s: string) => { setPicked(s); setNameId(null); setHoverName(null); };
  // the detail card follows the pointer, and falls back to what was clicked
  const shownName = sector?.names.find((n) => n.ticker === (hoverName ?? (hoverSector ? null : nameId))) ?? null;
  const shownSector = sectors.find((s) => s.sector === hoverSector) ?? sector;

  const sectorHatches: [string, string][] = sectors.filter((s) => s.net < 0).map((s) => [`hs-${s.color.slice(1)}`, s.color]);
  const nameFills = (sector?.names ?? []).map((_, i) => nameColor(i));
  const nameHatches: [string, string][] = (sector?.names ?? [])
    .map((_, i) => [`hn-${i}`, nameFills[i]] as [string, string])
    .filter((_, i) => sector!.names[i].weight < 0);

  const notes: string[] = [];
  if (riskError) notes.push(`Sectors, forecast vol and risk shares are unavailable (${riskError}).`);
  else if (risk && Object.keys(risk.not_modeled).length)
    notes.push(`No forecast vol or risk share for ${Object.keys(risk.not_modeled).join(", ")}: under 3 months of history.`);
  if (sectors.some((s) => s.names.some((n) => n.weight < 0))) notes.push("Hatched slices are shorts, sized by their absolute value.");
  const noCost = sectors.flatMap((s) => s.names).filter((n) => n.pnl == null).map((n) => n.ticker);
  if (noCost.length) notes.push(`No cost basis for ${noCost.join(", ")}, so no unrealized P&L.`);

  if (!sectors.length) return <p className="muted">No positions.</p>;
  return (
    <div className="alloc">
      <figure className="alloc-pie">
        <PieChart width={240} height={240}>
          <Hatches ids={sectorHatches} />
          <Pie data={sectors} dataKey="gross" nameKey="sector" cx="50%" cy="50%" outerRadius={112} innerRadius={46}
               paddingAngle={1} stroke="var(--panel)" strokeWidth={1.5} isAnimationActive={false}
               onClick={(d: { sector: string }) => pick(d.sector)}
               onMouseEnter={(d: { sector: string }) => setHoverSector(d.sector)} onMouseLeave={() => setHoverSector(null)}>
            {sectors.map((s) => (
              <Cell key={s.sector} cursor="pointer" fill={s.net < 0 ? `url(#hs-${s.color.slice(1)})` : s.color}
                    stroke={sector && s.sector === sector.sector ? "var(--ink)" : "var(--panel)"}
                    strokeWidth={sector && s.sector === sector.sector ? 2.5 : 1.5} />
            ))}
          </Pie>
        </PieChart>
        <figcaption>Sectors · share of the account (gross)</figcaption>
      </figure>

      <ol className="alloc-legend" aria-label="sectors">
        {sectors.map((s) => (
          <li key={s.sector} className={sector?.sector === s.sector ? "on" : ""}>
            <button onClick={() => pick(s.sector)} onMouseEnter={() => setHoverSector(s.sector)} onMouseLeave={() => setHoverSector(null)}>
              <span className="alloc-swatch" style={{ background: s.color }} />
              <span className="alloc-legend-name">{s.sector}</span>
              <span className="alloc-legend-num">{pctText(s.gross, 0)}</span>
              <span className="alloc-legend-num muted" title="share of risk">{s.risk == null ? "" : pctText(s.risk, 0)}</span>
            </button>
          </li>
        ))}
        <li className="alloc-legend-key"><span /><span /><span>account</span><span>risk</span></li>
      </ol>

      {sector && (
        <figure className="alloc-pie small">
          <PieChart width={180} height={180}>
            <Hatches ids={nameHatches} />
            <Pie data={sector.names} dataKey={(n: Name) => Math.abs(n.weight)} nameKey="ticker" cx="50%" cy="50%"
                 outerRadius={82} innerRadius={30} paddingAngle={1} stroke="var(--panel)" strokeWidth={1.5}
                 isAnimationActive={false} onClick={(d: { ticker: string }) => setNameId(d.ticker)}
                 onMouseEnter={(d: { ticker: string }) => setHoverName(d.ticker)} onMouseLeave={() => setHoverName(null)}>
              {sector.names.map((n, i) => (
                <Cell key={n.ticker} cursor="pointer" fill={n.weight < 0 ? `url(#hn-${i})` : nameFills[i]}
                      stroke={n.ticker === shownName?.ticker ? "var(--ink)" : "var(--panel)"}
                      strokeWidth={n.ticker === shownName?.ticker ? 2 : 1.5} />
              ))}
            </Pie>
          </PieChart>
          <figcaption>
            {sector.sector}
            {nameId && <button className="link" onClick={() => setNameId(null)}>sector totals</button>}
          </figcaption>
        </figure>
      )}

      <Detail sector={shownSector} name={shownName} total={holdings.market_value}
              nameFill={shownName && sector ? nameFills[sector.names.indexOf(shownName)] : null} />

      {notes.length > 0 && <p className="chart-note alloc-note">{notes.join(" ")}</p>}
    </div>
  );
}
