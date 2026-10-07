// Number formats shared by the Overview components.

export const usd = (x: number): string =>
  x.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).replace("-", "−");

/** A percentage with a true minus sign; "-" when missing. */
export function pct(x: number | null | undefined, digits = 1): string {
  if (x == null) return "-";
  const shown = x.toFixed(digits);
  return `${Number(shown) === 0 ? (0).toFixed(digits) : shown.replace("-", "−")}%`;
}

export function num(x: number | null | undefined, digits = 2): string {
  if (x == null) return "-";
  return x.toFixed(digits).replace("-", "−");
}
