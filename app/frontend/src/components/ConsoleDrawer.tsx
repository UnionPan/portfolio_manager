import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";

import ErrorBoundary from "./ErrorBoundary";

// Embeds the local JupyterLab in an iframe; loaded only when first opened.
const NotebookTab = lazy(() => import("./NotebookTab"));

const HEIGHT_KEY = "console.height";
const MIN_HEIGHT = 220;
const DEFAULT_HEIGHT = 460;

function clampHeight(h: number): number {
  const max = typeof window !== "undefined" ? Math.round(window.innerHeight * 0.9) : 900;
  return Math.max(MIN_HEIGHT, Math.min(h, max));
}

function loadHeight(): number {
  if (typeof window === "undefined") return DEFAULT_HEIGHT;
  const raw = window.localStorage.getItem(HEIGHT_KEY);
  const n = raw ? Number.parseInt(raw, 10) : Number.NaN;
  return clampHeight(Number.isFinite(n) ? n : DEFAULT_HEIGHT);
}

interface Props {
  open: boolean;
  mounted: boolean; // true once opened; keeps the iframe alive across toggles
  onClose: () => void;
}

/** Bottom-docked workspace drawer: the full local JupyterLab embedded beside the
 *  charts. Drag the top edge to resize; the height is remembered across sessions. */
export default function ConsoleDrawer({ open, mounted, onClose }: Props) {
  const [height, setHeight] = useState<number>(loadHeight);
  const heightRef = useRef(height);
  heightRef.current = height;
  const draggingRef = useRef(false);

  const onResizeStart = useCallback((e: React.PointerEvent) => {
    e.preventDefault();
    draggingRef.current = true;
  }, []);

  useEffect(() => {
    function onMove(e: PointerEvent) {
      if (!draggingRef.current) return;
      // Bottom-docked: height is the distance from the pointer to the viewport bottom.
      setHeight(clampHeight(window.innerHeight - e.clientY));
    }
    function onUp() {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      window.localStorage.setItem(HEIGHT_KEY, String(heightRef.current));
    }
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, []);

  if (!mounted) return null;
  return (
    <div className="console-drawer" style={{ display: open ? "flex" : "none", height }}>
      <div
        className="console-resize"
        onPointerDown={onResizeStart}
        role="separator"
        aria-orientation="horizontal"
        aria-label="Resize console"
      />
      <div className="console-bar">
        <span>
          <span className="dot">●</span> PYTHON · JupyterLab · project venv
        </span>
        <button onClick={onClose}>Close ▼</button>
      </div>
      <div className="console-body">
        <ErrorBoundary
          fallback={(msg) => (
            <p className="error">
              Console failed to load: {msg}. Is JupyterLab running
              (<code>python scripts/run_lab.py</code> on :8889)?
            </p>
          )}
        >
          <Suspense fallback={<div className="spinner">Loading workspace…</div>}>
            <NotebookTab />
          </Suspense>
        </ErrorBoundary>
      </div>
    </div>
  );
}
