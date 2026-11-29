// Synthetic Options-tab data for the static demo build (VITE_DEMO=1). The JSON is written by
// scripts/options_demo_fixtures.py, which runs the real core.options code on a simulated market;
// none of these numbers come from real markets or a real account.
import type { OptionsPositions, OptionsResearch, OptionsScreen, OptionsSymbols } from "../types";
import fixtures from "./optionsFixtures.json";

const data = fixtures as unknown as {
  symbols: OptionsSymbols;
  screens: Record<string, OptionsScreen>;      // "SPY 2026-12-24": a few expiries per underlying
  defaults: Record<string, string>;            // the expiry nearest a month out, per underlying
  positions: OptionsPositions;
  research: OptionsResearch;
};

export const demoOptionsSymbols: OptionsSymbols = data.symbols;
export const demoOptionsPositions: OptionsPositions = data.positions;
export const demoOptionsResearch: OptionsResearch = data.research;

/** The screen for a demo underlying at an expiry; the demo simulates only a few of each. */
export function demoOptionsScreen(symbol: string, expiration?: string | null): OptionsScreen {
  const screen = data.screens[`${symbol} ${expiration ?? data.defaults[symbol]}`];
  if (!screen) {
    throw new Error(`The demo simulates ${data.symbols.symbols.join(" and ")} at a few expiries only; `
                    + `${symbol}${expiration ? ` on ${expiration}` : ""} needs the live app.`);
  }
  return screen;
}
