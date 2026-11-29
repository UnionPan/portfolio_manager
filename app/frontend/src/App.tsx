import { useState } from "react";

import { api, DEMO_MODE } from "./api";
import AgentTab from "./components/AgentTab";
import ConsoleDrawer from "./components/ConsoleDrawer";
import OptimizerTab from "./components/OptimizerTab";
import OptionsTab from "./components/OptionsTab";
import ErrorBoundary, { CardBoundary } from "./components/ErrorBoundary";
import Overview from "./components/Overview";
import Tape from "./components/Tape";
import VolTab from "./components/VolTab";

type Section = "overview" | "volatility" | "options" | "optimizer" | "research" | "rebalance";

const SECTIONS: { id: Section; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "volatility", label: "Volatility" },
  { id: "options", label: "Options" },
  { id: "optimizer", label: "Optimizer" },
  { id: "research", label: "Research" },
  { id: "rebalance", label: "Rebalance" },
];

const LAB_URL = import.meta.env.VITE_LAB_URL ?? "http://127.0.0.1:8889/lab";

function readConsoleOpen(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem("console.open") === "1";
  } catch {
    return false;
  }
}

export default function App() {
  const [section, setSection] = useState<Section>("overview");
  // bumped after a sync from Robinhood, so the tape and the Overview reload the new positions
  const [positionsVersion, setPositionsVersion] = useState(0);
  const [consoleOpen, setConsoleOpen] = useState<boolean>(readConsoleOpen);
  // Keep the NotebookTab mounted once it's been opened so its kernel persists
  // across toggle off/on. Hidden via CSS when collapsed.
  const [consoleMounted, setConsoleMounted] = useState<boolean>(consoleOpen);

  const toggleConsole = () => {
    const next = !consoleOpen;
    setConsoleOpen(next);
    if (next) setConsoleMounted(true);
    try {
      window.localStorage.setItem("console.open", next ? "1" : "0");
    } catch {
      /* private mode */
    }
  };

  return (
    <div className="app">
      <header className="app-header">
        <div className="masthead-top">
          <div>
            <h1>
              Portfolio Manager
              {DEMO_MODE && <span className="demo-badge">STATIC DEMO · SYNTHETIC DATA</span>}
            </h1>
            <div className="sub">an analytical broadsheet · research &amp; rebalance proposals</div>
          </div>
        </div>
        <hr className="masthead-rule" />
        <ErrorBoundary fallback={(msg) => <div className="tape"><span className="error">Tape failed: {msg}</span></div>}>
          <Tape key={positionsVersion} />
        </ErrorBoundary>
      </header>

      <nav className="tabs">
        {SECTIONS.map((s) => (
          <button
            key={s.id}
            className={section === s.id ? "active" : ""}
            onClick={() => setSection(s.id)}
          >
            {s.label}
          </button>
        ))}
        <div className="spacer" />
        {!DEMO_MODE && (
          <>
            <a className="external" href={LAB_URL} target="_blank" rel="noreferrer">
              Open Lab
            </a>
            <button
              className={`console-toggle ${consoleOpen ? "on" : ""}`}
              onClick={toggleConsole}
              title="Toggle the Python console (live kernel in your venv)"
            >
              {consoleOpen ? "▼ Console" : "▲ Console"}
            </button>
          </>
        )}
      </nav>

      {section === "overview" && (
        <Overview version={positionsVersion} onSynced={() => setPositionsVersion((v) => v + 1)} />
      )}
      {section === "volatility" && <CardBoundary title="Volatility"><VolTab /></CardBoundary>}
      {section === "options" && <CardBoundary title="Options"><OptionsTab /></CardBoundary>}
      {section === "optimizer" && <CardBoundary title="Optimizer"><OptimizerTab /></CardBoundary>}
      {section === "research" && (
        <AgentTab
          title="Research agent"
          placeholder="e.g. What's going on with NVDA this week?"
          emptyHint="No memos yet: run a research query above."
          list={api.memos}
          read={api.memo}
          run={api.research}
        />
      )}
      {section === "rebalance" && (
        <AgentTab
          title="Portfolio agent"
          placeholder="e.g. Rebalance me to max Sharpe, long-only, cap any name at 25%."
          emptyHint="No proposals yet: ask for a rebalance above."
          list={api.proposals}
          read={api.proposal}
          run={api.rebalance}
        />
      )}

      <ConsoleDrawer open={consoleOpen} mounted={consoleMounted} onClose={toggleConsole} />
      {/* Keep content scrollable behind the fixed drawer when it's open. */}
      <div style={{ height: consoleOpen ? "62vh" : 0 }} aria-hidden />
    </div>
  );
}
