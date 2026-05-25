import { lazy, Suspense, useState } from "react";

import { api } from "./api";
import AgentTab from "./components/AgentTab";
import ErrorBoundary from "./components/ErrorBoundary";
import Frontier from "./components/Frontier";
import Holdings from "./components/Holdings";
import Risk from "./components/Risk";

const NotebookTab = lazy(() => import("./components/NotebookTab"));

type Tab = "holdings" | "risk" | "frontier" | "research" | "rebalance" | "notebook";

const TABS: { id: Tab; label: string }[] = [
  { id: "holdings", label: "Holdings" },
  { id: "risk", label: "Risk" },
  { id: "frontier", label: "Frontier" },
  { id: "research", label: "Research" },
  { id: "rebalance", label: "Rebalance" },
  { id: "notebook", label: "Notebook" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("holdings");

  return (
    <div className="app">
      <header className="app-header">
        <h1>Portfolio Manager</h1>
        <span className="sub">analysis &amp; rebalance proposals — never trades</span>
      </header>

      <nav className="tabs">
        {TABS.map((t) => (
          <button
            key={t.id}
            className={tab === t.id ? "active" : ""}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "holdings" && <Holdings />}
      {tab === "risk" && <Risk />}
      {tab === "frontier" && <Frontier />}
      {tab === "research" && (
        <AgentTab
          title="Research agent"
          placeholder="e.g. What's going on with NVDA this week?"
          emptyHint="No memos yet — run a research query above."
          list={api.memos}
          read={api.memo}
          run={api.research}
        />
      )}
      {tab === "rebalance" && (
        <AgentTab
          title="Portfolio agent"
          placeholder="e.g. Rebalance me to max Sharpe, long-only, cap any name at 25%."
          emptyHint="No proposals yet — ask for a rebalance above."
          list={api.proposals}
          read={api.proposal}
          run={api.rebalance}
        />
      )}
      {tab === "notebook" && (
        <ErrorBoundary
          fallback={(msg) => (
            <div className="panel">
              <p className="error">Notebook failed to load: {msg}</p>
              <p className="muted">
                Make sure the Jupyter backend is running with{" "}
                <code>python scripts/run_jupyter_server.py</code>.
              </p>
            </div>
          )}
        >
          <Suspense fallback={<div className="spinner">Loading notebook…</div>}>
            <NotebookTab />
          </Suspense>
        </ErrorBoundary>
      )}
    </div>
  );
}
