import type { ElementType, ReactNode } from "react";
import { useId, useState } from "react";

// The dashboard's rule for words: a card shows its numbers and at most a short line, and any
// longer explanation (how to read it, how it was made, its caveats) waits behind a "?".

/** The "?" that shows or hides an explanation; `controls` is the id of the element it opens. */
export function HelpMark({ open, onToggle, controls }: { open: boolean; onToggle: () => void; controls: string }) {
  const label = open ? "Hide the explanation" : "Explain";
  return (
    <button type="button" className={`help-mark ${open ? "on" : ""}`} aria-expanded={open} aria-controls={controls}
            aria-label={label} title={label}
            onClick={(e) => { e.stopPropagation(); onToggle(); }}>?</button>
  );
}

/** The explanation a HelpMark opens. */
export function HelpText({ id, open, children }: { id: string; open: boolean; children: ReactNode }) {
  return <div id={id} className="help-text" hidden={!open}>{children}</div>;
}

/** Open state and ids for a "?" whose text sits somewhere other than right under it. */
export function useHelp(): { open: boolean; toggle: () => void; id: string } {
  const [open, setOpen] = useState(false);
  return { open, toggle: () => setOpen((o) => !o), id: useId() };
}

/** A line that always shows (a card's title, a verdict) with a "?" at its end. The explanation opens
 *  under the line, or `inside` the element (for a callout, so the text stays in its box). */
export function Explained({ as: Tag = "h2", className, head, inside = false, children }: {
  as?: ElementType; className?: string; head: ReactNode; inside?: boolean; children: ReactNode;
}) {
  const { open, toggle, id } = useHelp();
  const mark = <HelpMark open={open} onToggle={toggle} controls={id} />;
  // a text head keeps its last word with the mark, so a wrapping title never leaves the "?" alone on a line
  const cut = typeof head === "string" ? head.lastIndexOf(" ") + 1 : -1;
  const line = cut > 0 && typeof head === "string"
    ? <>{head.slice(0, cut)}<span className="help-keep">{head.slice(cut)}{mark}</span></>
    : <>{head}{mark}</>;
  const text = <HelpText id={id} open={open}>{children}</HelpText>;
  if (inside) return <Tag className={className}>{line}{text}</Tag>;
  return (
    <>
      <Tag className={className}>{line}</Tag>
      {text}
    </>
  );
}
