// Thin typed client over the dashboard API. Vite proxies /api → FastAPI in dev.
// With VITE_DEMO=1 (static demo build) every call resolves to bundled fixtures.

import type {
  AgentResult,
  EngineDecision,
  EngineOptions,
  EngineSpec,
  FileContent,
  FileMeta,
  Frontier,
  Holdings,
  PositionsSync,
  RiskSummary,
  VolOverview,
  VolTicker,
} from "./types";
import {
  demoFrontier,
  demoHoldings,
  demoMemo,
  demoMemos,
  demoPositionsSync,
  demoProposal,
  demoProposals,
  demoRebalanceResult,
  demoResearchResult,
  demoRisk,
} from "./demo/fixtures";
import { demoEngineDecision, demoEngineOptions } from "./demo/engineFixtures";
import { demoVolOverview, demoVolTicker } from "./demo/volFixtures";

export const DEMO_MODE = import.meta.env.VITE_DEMO === "1";

/** Resolve fixture data with a short delay so loading states still render. */
function demo<T>(data: T): Promise<T> {
  return new Promise((resolve) => setTimeout(() => resolve(data), 150));
}

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error((detail as { detail?: string }).detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error((detail as { detail?: string }).detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  holdings: () => (DEMO_MODE ? demo(demoHoldings) : getJSON<Holdings>("/api/holdings")),
  positionsSync: () => (DEMO_MODE ? demo(demoPositionsSync) : getJSON<PositionsSync>("/api/positions/sync")),
  syncPositions: () =>
    DEMO_MODE ? demo(demoPositionsSync) : postJSON<PositionsSync>("/api/positions/sync", {}),
  risk: (lookbackDays = 365) =>
    DEMO_MODE ? demo(demoRisk) : getJSON<RiskSummary>(`/api/risk?lookback_days=${lookbackDays}`),
  frontier: (nPoints = 20) =>
    DEMO_MODE ? demo(demoFrontier) : getJSON<Frontier>(`/api/frontier?n_points=${nPoints}`),
  memos: () => (DEMO_MODE ? demo(demoMemos) : getJSON<FileMeta[]>("/api/memos")),
  memo: (name: string) =>
    DEMO_MODE ? demo(demoMemo(name)) : getJSON<FileContent>(`/api/memos/${encodeURIComponent(name)}`),
  proposals: () => (DEMO_MODE ? demo(demoProposals) : getJSON<FileMeta[]>("/api/proposals")),
  proposal: (name: string) =>
    DEMO_MODE
      ? demo(demoProposal(name))
      : getJSON<FileContent>(`/api/proposals/${encodeURIComponent(name)}`),
  research: (query: string) =>
    DEMO_MODE ? demo(demoResearchResult) : postJSON<AgentResult>("/api/research", { query }),
  rebalance: (query: string) =>
    DEMO_MODE ? demo(demoRebalanceResult) : postJSON<AgentResult>("/api/rebalance", { query }),
  volOverview: (horizon = 3) =>
    DEMO_MODE ? demo(demoVolOverview(horizon)) : getJSON<VolOverview>(`/api/vol/overview?horizon=${horizon}`),
  volTicker: (symbol: string, horizon = 3) =>
    DEMO_MODE
      ? demo(demoVolTicker(symbol, horizon))
      : getJSON<VolTicker>(`/api/vol/ticker/${encodeURIComponent(symbol)}?horizon=${horizon}`),
  volRefresh: () => (DEMO_MODE ? demo({ ok: true }) : postJSON<{ ok: boolean }>("/api/vol/refresh", {})),
  engineOptions: () =>
    DEMO_MODE ? demo(demoEngineOptions) : getJSON<EngineOptions>("/api/engine/options"),
  engineDecide: (spec: EngineSpec) =>
    DEMO_MODE ? demo(demoEngineDecision(spec)) : postJSON<EngineDecision>("/api/engine/decide", spec),
  engineRefresh: () =>
    DEMO_MODE ? demo({ ok: true }) : postJSON<{ ok: boolean }>("/api/engine/refresh", {}),
};
