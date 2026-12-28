import type { ReactNode } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import type { Message } from "../lib/api";

/** One place for "loading" and "failed", so every query on every page says
 *  the same thing in the same way -- and a failure always says why. */
export function QueryState<T>({
  q,
  children,
  loading = "Loading…",
}: {
  q: UseQueryResult<T>;
  children: (data: T) => ReactNode;
  loading?: string;
}) {
  // Paused = offline (lib/reach.ts) with nothing saved for this query: say
  // so, rather than a skeleton that never resolves.
  if (q.isPending && q.fetchStatus === "paused")
    return <Notice kind="warning" text="Offline, and this section has no saved copy yet. It loads once the app is reachable." />;
  if (q.isPending) return <Skeleton label={loading} />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  return <>{children(q.data)}</>;
}

export function Skeleton({ label }: { label: string }) {
  return (
    <div className="animate-pulse rounded-lg border border-border/60 bg-panel/40 px-4 py-6 text-sm text-dim">
      {label}
    </div>
  );
}

const NOTICE: Record<string, string> = {
  info: "border-[#1c83e1]/40 bg-[#1c83e1]/10 text-[#9ecbf5]",
  success: "border-accent/40 bg-accent/10 text-accent-alt",
  warning: "border-warn/40 bg-warn/10 text-warn",
  caption: "border-transparent bg-transparent px-0 text-muted",
};

export function Notice({ kind, text }: Message) {
  return (
    <div className={`rounded-md border px-3 py-2 text-sm ${NOTICE[kind] ?? NOTICE.info}`}>
      <Md text={text} />
    </div>
  );
}

/** The inline Markdown the services and captions use: **bold**, *italic*
 *  and `code`. Nothing else -- these strings are ours, not user content. */
export function Md({ text }: { text: string }) {
  const parts = text.split(/(\*\*.+?\*\*|\*[^*\s][^*]*?\*|`[^`]+`)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("**") && p.endsWith("**") && p.length > 4 ? (
          <strong key={i}>{p.slice(2, -2)}</strong>
        ) : p.startsWith("*") && p.endsWith("*") && p.length > 2 ? (
          <em key={i}>{p.slice(1, -1)}</em>
        ) : p.startsWith("`") && p.endsWith("`") && p.length > 2 ? (
          <code key={i} className="rounded bg-panel px-1 text-[0.9em]">{p.slice(1, -1)}</code>
        ) : (
          p
        ),
      )}
    </>
  );
}

export function Caption({ children }: { children: ReactNode }) {
  return <p className="mt-2 text-xs leading-relaxed text-muted">{children}</p>;
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
}: {
  options: readonly T[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex max-w-full overflow-x-auto rounded-lg border border-border bg-panel p-0.5 text-sm [scrollbar-width:none]">
      {options.map((o) => (
        <button
          key={o}
          onClick={() => onChange(o)}
          className={`shrink-0 whitespace-nowrap rounded-md px-3 py-1 max-md:py-1.5 ${o === value ? "bg-panel-2 text-accent" : "text-muted hover:text-text"}`}
        >
          {o}
        </button>
      ))}
    </div>
  );
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return <h3 className="mb-2 mt-1 text-base font-semibold">{children}</h3>;
}
