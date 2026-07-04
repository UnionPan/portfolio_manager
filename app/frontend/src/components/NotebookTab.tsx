// The console embeds the full local JupyterLab (served by scripts/run_lab.py on
// :8889, scoped to the workspace root) in an iframe. That gives a real local
// workspace — file browser, runnable notebooks, editors, terminals, and file
// management — instead of a single scratch notebook. The same URL backs the
// header's "Open Lab" pop-out button.
// No token by default: the local Lab runs with auth disabled (see run_lab.py)
// because a cross-origin iframe can't carry Lab's auth cookie over http.
const LAB_URL = import.meta.env.VITE_LAB_URL ?? "http://127.0.0.1:8889/lab";

export default function NotebookTab() {
  return (
    <iframe
      className="console-lab"
      title="JupyterLab workspace"
      src={LAB_URL}
      allow="clipboard-read; clipboard-write"
    />
  );
}
