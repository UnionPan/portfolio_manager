// Shared labels and number formats for the Options tab.

/** Dollars with a true minus sign; "unlimited" for null (undefined risk or reward). */
export function dollars(x: number | null | undefined, digits = 0): string {
  if (x == null) return "unlimited";
  const s = Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return `${x < 0 ? "−" : ""}$${s}`;
}

/** A fraction as a percentage; "-" when missing. */
export function pctOf(x: number | null | undefined, digits = 0): string {
  if (x == null) return "-";
  const shown = (x * 100).toFixed(digits);
  return `${Number(shown) === 0 ? (0).toFixed(digits) : shown.replace("-", "−")}%`;
}

export function signed(x: number | null | undefined, digits = 2): string {
  if (x == null) return "-";
  const shown = Math.abs(x).toFixed(digits);
  if (Number(shown) === 0) return shown;
  return `${x > 0 ? "+" : "−"}${shown}`;
}

export function fixed(x: number | null | undefined, digits = 2): string {
  return x == null ? "-" : x.toFixed(digits).replace("-", "−");
}

export const MODEL_NAME: Record<string, string> = {
  har_iv: "HAR + implied vol",
  har: "HAR",
  champion: "vol pipeline champion",
};

export const FAMILY_ORDER = ["short vol", "directional", "long vol", "hedge"];

/** A price at a precision that fits its size: 1009.7 -> "1010", 304.25 -> "304.3", 41.37 -> "41.37". */
export const price = (x: number): string => fixed(x, x >= 1000 ? 0 : x >= 100 ? 1 : 2);

/** Round axis ticks, steps of 1, 2, 2.5 or 5 times a power of ten: inside [lo, hi], or with
 *  `cover` from the last tick at or below lo to the first at or above hi (a value axis's domain). */
export function niceTicks(lo: number, hi: number, count = 6, cover = false): number[] {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const first = (cover ? Math.floor(lo / step) : Math.ceil(lo / step)) * step;
  const last = cover ? Math.ceil(hi / step) * step : hi;
  const out: number[] = [];
  for (let t = first; t <= last + step * 1e-9; t += step) out.push(Number(t.toPrecision(12)));
  return out;
}

/** A strike without trailing zeros: 600, 487.5, 116.88. */
export const strike = (k: number): string => (Number.isInteger(k) ? String(k) : k.toFixed(2).replace(/0$/, ""));

// Terminal palette, as in the Volatility tab (volFormat.ts)
export const COL_PNL = "#e6b329";        // amber: the position's P&L at expiry
export const COL_PROB = "#5fa8a2";       // teal: the forecast's distribution
export const COL_QUOTE = "#efe3c4";      // parchment: market quotes
export const COL_GATED = "#74b35a";      // green: with the shock gate
export const COL_LOSS = "#d9603a";
