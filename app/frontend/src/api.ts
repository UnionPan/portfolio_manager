// Thin typed client over the dashboard API. Vite proxies /api → FastAPI in dev.

import type {
  AgentResult,
  FileContent,
  FileMeta,
  Frontier,
  Holdings,
  RiskSummary,
} from "./types";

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
  holdings: () => getJSON<Holdings>("/api/holdings"),
  risk: (lookbackDays = 365) => getJSON<RiskSummary>(`/api/risk?lookback_days=${lookbackDays}`),
  frontier: (nPoints = 20) => getJSON<Frontier>(`/api/frontier?n_points=${nPoints}`),
  memos: () => getJSON<FileMeta[]>("/api/memos"),
  memo: (name: string) => getJSON<FileContent>(`/api/memos/${encodeURIComponent(name)}`),
  proposals: () => getJSON<FileMeta[]>("/api/proposals"),
  proposal: (name: string) => getJSON<FileContent>(`/api/proposals/${encodeURIComponent(name)}`),
  research: (query: string) => postJSON<AgentResult>("/api/research", { query }),
  rebalance: (query: string) => postJSON<AgentResult>("/api/rebalance", { query }),
};
