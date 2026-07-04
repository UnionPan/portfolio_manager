import { useEffect, useState } from "react";

import { DEMO_MODE } from "../api";
import type { AgentResult, FileContent, FileMeta } from "../types";
import MarkdownViewer from "./MarkdownViewer";

interface Props {
  title: string;
  placeholder: string;
  emptyHint: string;
  list: () => Promise<FileMeta[]>;
  read: (name: string) => Promise<FileContent>;
  run: (query: string) => Promise<AgentResult>;
}

export default function AgentTab({ title, placeholder, emptyHint, list, read, run }: Props) {
  const [files, setFiles] = useState<FileMeta[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [content, setContent] = useState<string>("");
  const [query, setQuery] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = async (selectName?: string) => {
    const f = await list();
    setFiles(f);
    const pick = selectName ?? f[0]?.name ?? null;
    if (pick) await open(pick);
  };

  const open = async (name: string) => {
    setSelected(name);
    const fc = await read(name);
    setContent(fc.content);
  };

  useEffect(() => {
    refresh().catch((e: Error) => setError(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const submit = async () => {
    if (!query.trim()) return;
    setRunning(true);
    setError(null);
    try {
      const res = await run(query);
      await refresh(res.file ?? undefined);
      setQuery("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div>
      <div className="panel">
        <h2>{title}</h2>
        <textarea
          rows={3}
          placeholder={placeholder}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="row" style={{ marginTop: 10, alignItems: "center" }}>
          <button
            className="primary"
            onClick={submit}
            disabled={DEMO_MODE || running || !query.trim()}
          >
            {running ? "Running…" : "Run agent"}
          </button>
          <span className="muted">
            {DEMO_MODE
              ? "Demo mode: agents run locally against live data — the sample below shows what a run produces."
              : "Generates a file below. The agent never trades."}
          </span>
        </div>
        {error && <p className="error">{error}</p>}
      </div>

      <div className="row" style={{ alignItems: "flex-start" }}>
        <div className="panel" style={{ flex: "0 0 260px" }}>
          <h2>Saved</h2>
          {files.length === 0 ? (
            <p className="muted">{emptyHint}</p>
          ) : (
            <ul className="file-list">
              {files.map((f) => (
                <li
                  key={f.name}
                  className={f.name === selected ? "active" : ""}
                  onClick={() => open(f.name).catch((e: Error) => setError(e.message))}
                >
                  {f.name}
                </li>
              ))}
            </ul>
          )}
        </div>
        <div className="panel" style={{ flex: 1, minWidth: 320 }}>
          {content ? <MarkdownViewer content={content} /> : <p className="muted">Select a file.</p>}
        </div>
      </div>
    </div>
  );
}
