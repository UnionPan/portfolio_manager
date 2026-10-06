// Shared labels, colors and number formats for the Volatility tab.

const LABELS: Record<string, string> = {
  ewma: "EWMA baseline",
  har_stock: "HAR · per stock",
  har_shrunk: "HAR · shrunk to sector",
  har_sector: "HAR · per sector",
};

export const MODEL_LABEL = (name: string): string => LABELS[name] ?? name;

// Terminal palette (warm on espresso), one fixed color per model.
export const MODEL_COLOR: Record<string, string> = {
  har_shrunk: "#e6b329",   // amber
  ewma: "#5fa8a2",         // teal
  har_stock: "#d9603a",    // burnt orange
  har_sector: "#74b35a",   // green
};
export const COL_REALIZED = "#efe3c4";   // parchment: what actually happened
export const COL_DAILY = "#7d6c4f";      // dim: single-day realized
export const COL_GRID = "#3a3024";
export const COL_AXIS = "#c9b78f";

export const colorOf = (model: string): string => MODEL_COLOR[model] ?? "#b39ddb";

export const fmtVol = (x: number | null | undefined, digits = 1): string =>
  x == null ? "—" : `${x.toFixed(digits)}%`;
