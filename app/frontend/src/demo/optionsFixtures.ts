// Synthetic Options-tab data for the static demo build (VITE_DEMO=1). The JSON is written by
// scripts/options_demo_fixtures.py, which runs the real core.options code on a simulated market;
// none of these numbers come from real markets or a real account.
import type { OptionsPositions, OptionsResearch, OptionsScreen, OptionsSymbols } from "../types";
import fixtures from "./optionsFixtures.json";

const data = fixtures as unknown as {
  symbols: OptionsSymbols;
  screens: Record<string, OptionsScreen>;
  positions: OptionsPositions;
  research: OptionsResearch;
};

export const demoOptionsSymbols: OptionsSymbols = data.symbols;
export const demoOptionsPositions: OptionsPositions = data.positions;
export const demoOptionsResearch: OptionsResearch = data.research;

/** The screen for a demo underlying; any other symbol shows SPY's. */
export const demoOptionsScreen = (symbol: string): OptionsScreen => data.screens[symbol] ?? data.screens.SPY;
