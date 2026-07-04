import { lazy, Suspense } from "react";

import ErrorBoundary from "./ErrorBoundary";

// jupyter-react is heavy; only load when the user opens the console.
const NotebookTab = lazy(() => import("./NotebookTab"));

interface Props {
  open: boolean;
  mounted: boolean;        // true once the console has ever been opened; keeps the kernel alive across toggles
  onClose: () => void;
}

/** Bottom-docked Python console: a Jupyter cell against the project venv,
 *  shown alongside the charts so you can poke at `core` while watching them. */
export default function ConsoleDrawer({ open, mounted, onClose }: Props) {
  if (!mounted) return null;
  return (
    <div className="console-drawer" style={{ display: open ? "flex" : "none" }}>
      <div className="console-bar">
        <span>
          <span className="dot">●</span> PYTHON · kernel: project venv · scratch.ipynb
        </span>
        <button onClick={onClose}>Close ▼</button>
      </div>
      <div className="console-body">
        <ErrorBoundary
          fallback={(msg) => (
            <p className="error">
              Console failed to load: {msg}. Is <code>python scripts/run_jupyter_server.py</code>{" "}
              running and <code>@datalayer/jupyter-react</code> installed?
            </p>
          )}
        >
          <Suspense fallback={<div className="spinner">Loading kernel UI…</div>}>
            <NotebookTab />
          </Suspense>
        </ErrorBoundary>
      </div>
    </div>
  );
}
