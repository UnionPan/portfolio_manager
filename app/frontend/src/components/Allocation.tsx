import { useMemo, useState } from "react";
import { Cell, Pie, PieChart } from "recharts";

import type { BookRisk, Holdings } from "../types";
import { usd } from "./format";

// Warm editorial palette, one hue per theme (largest theme first).
const PALETTE = ["#b5532d", "#c98a2e", "#5f8a4b", "#3d7486", "#7a5c99", "#a3434f",
                 "#8a7a3d", "#4e6e5d", "#9c6b3f", "#5b6f9e", "#b07aa1", "#7d7466",
                 "#2f6b62", "#c4a35a", "#6d3b52", "#93a8b8"];
const HATCH = "#f3ecdc";

interface Name {
  ticker: string;
  theme: string;
  industry: string | null;     // FactSet industry, shown in the ticker's detail card
  weight: number;              // share of the account, negative for a short
  value: number;               // $
  pnl: number | null;
  today: number | null;
  vol: number | null;
  risk: number | null;
}

interface Theme {
  theme: string;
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

function buildThemes(h: Holdings, risk: BookRisk | null): Theme[] {
  const groups = new Map<string, Name[]>();
  for (const [ticker, weight] of Object.entries(h.weights)) {
    if (ticker === "CASH") continue;
    const r = risk?.names[ticker];
    const theme = h.themes?.[ticker] ?? h.sectors?.[ticker] ?? r?.sector ?? "Unclassified";
    const name: Name = {
      ticker, theme, industry: h.industries?.[ticker] ?? null, weight, value: weight * h.market_value,
      pnl: h.unrealized_pnl[ticker] ?? null, today: h.day_change?.[ticker] ?? null,
      vol: r?.vol_ann ?? null, risk: r?.risk_share ?? null,
    };
    groups.set(theme, [...(groups.get(theme) ?? []), name]);
  }
  return [...groups.entries()]
    .map(([theme, names]) => ({
      theme,
      names: names.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)),
      gross: names.reduce((s, n) => s + Math.abs(n.weight), 0),
      net: names.reduce((s, n) => s + n.weight, 0),
      risk: risk ? names.reduce((s, n) => s + (n.risk ?? 0), 0) : null,
      color: "",
    }))
    .sort((a, b) => b.gross - a.gross)
    .map((s, i) => ({ ...s, color: PALETTE[i % PALETTE.length] }));
}

// Names inside a theme get their own distinct hues (shades of one color blur together).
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

function Detail({ theme, name, nameFill, total }: { theme: Theme | null; name: Name | null; nameFill: string | null; total: number }) {
  if (name) {
    return (
      <div className="alloc-detail">
        <div className="alloc-detail-head">
          {nameFill && <span className="alloc-swatch" style={{ background: nameFill }} />}
          <span className="alloc-ticker">{name.ticker}</span>
          {name.weight < 0 && <span className="ov-short-tag">short</span>}
          <span className="muted">{name.industry ?? name.theme}</span>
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
  if (theme) {
    const today = theme.names.every((n) => n.today == null) ? null : theme.names.reduce((s, n) => s + (n.today ?? 0), 0);
    const pnl = theme.names.reduce((s, n) => s + (n.pnl ?? 0), 0);
    return (
      <div className="alloc-detail">
        <div className="alloc-detail-head">
          <span className="alloc-swatch" style={{ background: theme.color }} />
          <span className="alloc-ticker">{theme.theme}</span>
          <span className="muted">{theme.names.length} {theme.names.length === 1 ? "ticker" : "tickers"}</span>
        </div>
        <dl>
          <div><dt>Share of account</dt><dd>{pctText(theme.net)}{theme.gross - Math.abs(theme.net) > 1e-6 && <span className="muted"> net · {pctText(theme.gross)} gross</span>}</dd></div>
          <div><dt>Value</dt><dd>{usd(theme.net * total)}</dd></div>
          <div><dt>Today</dt><dd className={tone(today)}>{signedUsd(today)}</dd></div>
          <div><dt>Unrealized P&amp;L</dt><dd className={tone(pnl)}>{signedUsd(pnl)}</dd></div>
          <div title="Its share of the book's forecast variance"><dt>Share of risk</dt><dd>{pctText(theme.risk, 0)}</dd></div>
        </dl>
        <p className="chart-note">Point at a slice for one ticker; click a theme to open it.</p>
      </div>
    );
  }
  return null;
}

/** Positions as a theme pie: click a theme for a small pie of its tickers, a ticker for its details. */
export default function Allocation({ holdings, risk, riskError }: { holdings: Holdings; risk: BookRisk | null; riskError: string | null }) {
  const themes = useMemo(() => buildThemes(holdings, risk), [holdings, risk]);
  const [picked, setPicked] = useState<string | null>(null);
  const [nameId, setNameId] = useState<string | null>(null);          // clicked: stays shown
  const [hoverTheme, setHoverTheme] = useState<string | null>(null);
  const [hoverName, setHoverName] = useState<string | null>(null);
  const theme = themes.find((s) => s.theme === picked) ?? themes[0] ?? null;
  const pick = (s: string) => { setPicked(s); setNameId(null); setHoverName(null); };
  // the detail card follows the pointer, and falls back to what was clicked
  const shownName = theme?.names.find((n) => n.ticker === (hoverName ?? (hoverTheme ? null : nameId))) ?? null;
  const shownTheme = themes.find((s) => s.theme === hoverTheme) ?? theme;

  const themeHatches: [string, string][] = themes.filter((s) => s.net < 0).map((s) => [`hs-${s.color.slice(1)}`, s.color]);
  const nameFills = (theme?.names ?? []).map((_, i) => nameColor(i));
  const nameHatches: [string, string][] = (theme?.names ?? [])
    .map((_, i) => [`hn-${i}`, nameFills[i]] as [string, string])
    .filter((_, i) => theme!.names[i].weight < 0);

  const notes: string[] = [];
  if (riskError) notes.push(`Forecast vol and risk shares are unavailable (${riskError}).`);
  else if (risk && Object.keys(risk.not_modeled).length)
    notes.push(`No forecast vol or risk share for ${Object.keys(risk.not_modeled).join(", ")}: under 3 months of history.`);
  if (themes.some((s) => s.names.some((n) => n.weight < 0))) notes.push("Hatched slices are shorts, sized by their absolute value.");
  if (holdings.options_exposure) notes.push("Options count as the stock they move like (their delta).");
  const noCost = themes.flatMap((s) => s.names).filter((n) => n.pnl == null && n.ticker in holdings.unrealized_pnl)
    .map((n) => n.ticker);
  if (noCost.length) notes.push(`No cost basis for ${noCost.join(", ")}, so no unrealized P&L.`);

  if (!themes.length) return <p className="muted">No positions.</p>;
  return (
    <div className="alloc">
      <figure className="alloc-pie">
        <PieChart width={240} height={240}>
          <Hatches ids={themeHatches} />
          <Pie data={themes} dataKey="gross" nameKey="theme" cx="50%" cy="50%" outerRadius={112} innerRadius={46}
               paddingAngle={1} stroke="var(--panel)" strokeWidth={1.5} isAnimationActive={false}
               onClick={(d: { theme: string }) => pick(d.theme)}
               onMouseEnter={(d: { theme: string }) => setHoverTheme(d.theme)} onMouseLeave={() => setHoverTheme(null)}>
            {themes.map((s) => (
              <Cell key={s.theme} cursor="pointer" fill={s.net < 0 ? `url(#hs-${s.color.slice(1)})` : s.color}
                    stroke={theme && s.theme === theme.theme ? "var(--ink)" : "var(--panel)"}
                    strokeWidth={theme && s.theme === theme.theme ? 2.5 : 1.5} />
            ))}
          </Pie>
        </PieChart>
        <figcaption>Themes · share of the account (gross)</figcaption>
      </figure>

      <ol className="alloc-legend" aria-label="themes">
        {themes.map((s) => (
          <li key={s.theme} className={theme?.theme === s.theme ? "on" : ""}>
            <button onClick={() => pick(s.theme)} onMouseEnter={() => setHoverTheme(s.theme)} onMouseLeave={() => setHoverTheme(null)}>
              <span className="alloc-swatch" style={{ background: s.color }} />
              <span className="alloc-legend-name">{s.theme}</span>
              <span className="alloc-legend-num">{pctText(s.gross, 0)}</span>
              <span className="alloc-legend-num muted" title="share of risk">{s.risk == null ? "" : pctText(s.risk, 0)}</span>
            </button>
          </li>
        ))}
        <li className="alloc-legend-key"><span /><span /><span>account</span><span>risk</span></li>
      </ol>

      {theme && (
        <figure className="alloc-pie small">
          <PieChart width={180} height={180}>
            <Hatches ids={nameHatches} />
            <Pie data={theme.names} dataKey={(n: Name) => Math.abs(n.weight)} nameKey="ticker" cx="50%" cy="50%"
                 outerRadius={82} innerRadius={30} paddingAngle={1} stroke="var(--panel)" strokeWidth={1.5}
                 isAnimationActive={false} onClick={(d: { ticker: string }) => setNameId(d.ticker)}
                 onMouseEnter={(d: { ticker: string }) => setHoverName(d.ticker)} onMouseLeave={() => setHoverName(null)}>
              {theme.names.map((n, i) => (
                <Cell key={n.ticker} cursor="pointer" fill={n.weight < 0 ? `url(#hn-${i})` : nameFills[i]}
                      stroke={n.ticker === shownName?.ticker ? "var(--ink)" : "var(--panel)"}
                      strokeWidth={n.ticker === shownName?.ticker ? 2 : 1.5} />
              ))}
            </Pie>
          </PieChart>
          <figcaption>
            {theme.theme}
            {nameId && <button className="link" onClick={() => setNameId(null)}>theme totals</button>}
          </figcaption>
        </figure>
      )}

      <Detail theme={shownTheme} name={shownName} total={holdings.market_value}
              nameFill={shownName && theme ? nameFills[theme.names.indexOf(shownName)] : null} />

      {notes.length > 0 && <p className="chart-note alloc-note">{notes.join(" ")}</p>}
    </div>
  );
}
