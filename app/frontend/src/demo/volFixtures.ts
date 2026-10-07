// Synthetic Volatility-tab data for the static demo build (VITE_DEMO=1).
// Generated deterministically; none of these numbers come from real markets.
import type { VolOverview, VolPoint, VolRow, VolTicker } from "../types";

const UNIVERSE: [string, string, string, number][] = [
  // symbol, name, sector, long-run vol (%)
  ["AAPL", "Apple Inc.", "Mega-cap Tech", 26],
  ["MSFT", "Microsoft Corp.", "Mega-cap Tech", 24],
  ["NVDA", "NVIDIA Corp.", "Semiconductors", 48],
  ["AMD", "Advanced Micro Devices", "Semiconductors", 52],
  ["JPM", "JPMorgan Chase & Co.", "Financials & Fintech", 22],
  ["AMZN", "Amazon.com Inc.", "Mega-cap Tech", 31],
  ["GOOGL", "Alphabet Inc.", "Mega-cap Tech", 29],
  ["XOM", "Exxon Mobil Corp.", "Energy", 25],
  ["TSLA", "Tesla Inc.", "Autos & Mobility", 58],
  ["SPY", "SPDR S&P 500 ETF", "Benchmark ETF", 15],
];
const WEIGHTS: Record<string, number> = {
  AAPL: 0.182, MSFT: 0.164, NVDA: 0.148, JPM: 0.121, AMZN: 0.117, GOOGL: 0.109, XOM: 0.109,
};
const MODELS = ["ewma", "har_stock", "har_shrunk", "har_sector"];
const SESSIONS = 520;
const PUBLISHED = 6;

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(r: () => number): number {
  return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
}

function sessions(n: number): string[] {
  const out: string[] = [];
  const d = new Date(Date.UTC(2026, 9, 2));
  while (out.length < n) {
    const wd = d.getUTCDay();
    if (wd !== 0 && wd !== 6) out.unshift(d.toISOString().slice(0, 10));
    d.setUTCDate(d.getUTCDate() - 1);
  }
  return out;
}

const r2 = (x: number) => Math.round(x * 100) / 100;

function series(symbol: string): VolPoint[] {
  const idx = UNIVERSE.findIndex((u) => u[0] === symbol);
  const base = UNIVERSE[idx][3];
  const r = rng(17 + idx);
  const dates = sessions(SESSIONS);
  const lv: number[] = [Math.log(base)];
  for (let i = 1; i < dates.length; i++) {
    lv.push(Math.log(base) + 0.96 * (lv[i - 1] - Math.log(base)) + 0.14 * gauss(r));
  }
  const daily = lv.map((x) => Math.exp(x) * Math.exp(0.35 * gauss(r)));
  return dates.map((date, i) => {
    const next = i + 3 < dates.length ? Math.sqrt((daily[i + 1] ** 2 + daily[i + 2] ** 2 + daily[i + 3] ** 2) / 3) : null;
    const level = Math.exp(lv[i]);
    const p: VolPoint = { date, realized_1d: r2(daily[i]), realized_next: next == null ? null : r2(next) };
    const backtested = i < dates.length - PUBLISHED - 3;
    MODELS.forEach((m, k) => {
      const noise = m === "ewma" ? 0.16 : 0.08 + 0.02 * k;
      const lag = m === "ewma" ? Math.exp(lv[Math.max(0, i - 8)]) : level;
      p[`backtest:${m}`] = backtested ? r2(lag * Math.exp(noise * gauss(r)) * 1.05) : null;
    });
    const published = i >= dates.length - PUBLISHED;
    p["published:har_shrunk"] = published ? r2(level * 1.05) : null;
    p["published:ewma"] = published ? r2(Math.exp(lv[Math.max(0, i - 8)]) * 1.05) : null;
    return p;
  });
}

export function demoVolTicker(symbol: string, horizon = 3): VolTicker {
  const u = UNIVERSE.find((x) => x[0] === symbol) ?? UNIVERSE[0];
  return {
    symbol: u[0], name: u[1], sector: u[2], horizon, lag: 1, champion: "har_shrunk",
    qlike: { ewma: 0.41, har_stock: 0.37, har_shrunk: 0.35, har_sector: 0.36 },
    points: series(u[0]),
  };
}

export function demoVolOverview(horizon = 3): VolOverview {
  const rows: VolRow[] = UNIVERSE.map(([symbol, name, sector]) => {
    const pts = series(symbol);
    const last = pts[pts.length - 1];
    const month = pts.slice(-22).map((p) => p.realized_1d as number);
    const week = pts.slice(-5).map((p) => p.realized_1d as number);
    const rms = (xs: number[]) => r2(Math.sqrt(xs.reduce((a, x) => a + x * x, 0) / xs.length));
    const forecast = last["published:har_shrunk"] as number;
    const m = rms(month);
    return {
      symbol, name, sector, weight: WEIGHTS[symbol] ?? null, forecast,
      ewma: last["published:ewma"] as number, as_of: last.date, realized_date: last.date,
      realized_1d: last.realized_1d, realized_1w: rms(week), realized_1m: m,
      vs_1m: Math.round((forecast / m - 1) * 10000) / 10000, qlike: 0.35, qlike_ewma: 0.41,
    };
  });
  return {
    horizon, lag: 1, horizons: [1, 3, 5, 10, 21], data_date: "2026-10-02", forecast_date: "2026-10-02",
    loaded_at: "2026-10-03T13:05:00+00:00",
    champion: { variant: "har_shrunk", model_name: "vol-har", model_version: "3" },
    models: [
      { name: "ewma", is_champion: false, is_baseline: true, qlike_backtest: 0.399,
        live: { qlike: 0.42, n: 30, sessions: 3, qlike_window: 0.42, sessions_window: 3 } },
      { name: "har_sector", is_champion: false, is_baseline: false, qlike_backtest: 0.3512, live: null },
      { name: "har_shrunk", is_champion: true, is_baseline: false, qlike_backtest: 0.3512,
        live: { qlike: 0.37, n: 30, sessions: 3, qlike_window: 0.37, sessions_window: 3 } },
      { name: "har_stock", is_champion: false, is_baseline: false, qlike_backtest: 0.3562, live: null },
    ],
    backtest: { run_id: "demo", start: "2020-01-02", end: "2026-09-28" },
    rows,
    held_outside_universe: [],
    live_daily: [
      { as_of: "2026-09-25", har_shrunk: 0.33, ewma: 0.39 },
      { as_of: "2026-09-28", har_shrunk: 0.41, ewma: 0.47 },
      { as_of: "2026-09-29", har_shrunk: 0.37, ewma: 0.40 },
    ],
    live_window: 20,
  };
}
