/**
 * Shared pieces of the decision pages (Classic Transfers, Draft Waiver Wire,
 * Draft Trades): one status strip in place of stat tiles and a stack of
 * notices, one move card (out -> in, gain in points), a verdict panel that
 * answers "what should I do this week?", and underline tabs.
 *
 * Nothing here computes: every number and every rank arrives from a service.
 */
import { useState, type ReactNode } from "react";
import { Caption, Md, Notice } from "./ui";

export type NoteKind = "info" | "warning" | "success" | "caption";
export interface Note { kind: NoteKind | string; text: string }

/** A pill. Tones are the app's: gain (green), plan (blue), warn (amber),
 *  bad (red), muted, and solid for a chip's own colour. */
const TONE: Record<string, string> = {
  gain: "bg-[#1d3b2e] text-[#6ff0b4]",
  plan: "bg-[#1a2a44] text-[#9cc0ff]",
  warn: "bg-[#2b2412] text-[#ffcc66]",
  bad: "bg-[#3a1a1f] text-[#ff9aa4]",
  muted: "bg-[#1a2333] text-[#c9d0dc]",
  dim: "bg-[#1a2333] text-muted",
  later: "border border-dashed border-[#4b5563] text-muted",
};
export type Tone = keyof typeof TONE;

export function Chip({ tone = "muted", children, title, style }: { tone?: Tone; children: ReactNode; title?: string; style?: React.CSSProperties }) {
  return (
    <span title={title} style={style}
      className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-0.5 text-xs font-semibold ${TONE[tone] ?? TONE.muted}`}>
      {children}
    </span>
  );
}

/** "+2.9" / "−0.4", green or red. */
export function Gain({ value, digits = 1, className = "" }: { value: number | null | undefined; digits?: number; className?: string }) {
  if (value == null || Number.isNaN(value)) return <span className={`text-dim ${className}`}>—</span>;
  const pos = value >= 0;
  return <span className={`font-semibold ${pos ? "text-accent" : "text-out"} ${className}`}>{pos ? "+" : "−"}{Math.abs(value).toFixed(digits)}</span>;
}

/** Page header: a context line over a display-font title, actions to the right. */
export function PageHeader({ context, title, children }: { context: ReactNode; title: string; children?: ReactNode }) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-3">
      <div>
        <div className="text-[13px] text-muted">{context}</div>
        <h1 className="mt-1 font-display text-[34px] font-bold leading-none text-[#f4f6fa]">{title}</h1>
      </div>
      {children && <div className="flex flex-wrap items-end gap-2">{children}</div>}
    </header>
  );
}

export interface StripCell { label: string; value: ReactNode; color?: string; title?: string }

/** One bordered row of label/value cells, plus a "N notes" button that opens
 *  every notice the page would otherwise stack above its content. A warning
 *  among them turns the button amber, so a problem is never folded silently. */
export function StatusStrip({ cells, notes = [], extra }: { cells: StripCell[]; notes?: (Note | null | undefined)[]; extra?: ReactNode }) {
  const list = notes.filter((n): n is Note => !!n && !!n.text);
  const warn = list.some((n) => n.kind === "warning");
  const [open, setOpen] = useState(warn);
  const bare = !cells.length && !extra;
  if (bare && !list.length) return null;
  return (
    <div className="space-y-2">
      <div className={bare ? "flex justify-end" : "flex flex-wrap items-stretch overflow-hidden rounded-xl border border-border bg-strip text-sm"}>
        {cells.map((c) => (
          <div key={c.label} title={c.title} className="flex items-center gap-2 border-r border-border px-4 py-3">
            <span className="text-muted">{c.label}</span>
            <b style={c.color ? { color: c.color } : undefined}>{c.value}</b>
          </div>
        ))}
        {extra}
        {list.length > 0 && (
          <button onClick={() => setOpen(!open)} aria-expanded={open}
            className={`my-2 ml-auto mr-2 min-h-9 rounded-full px-3.5 text-[13px] font-semibold ${warn ? "bg-[#2b2412] text-[#ffcc66]" : "bg-[#1a2333] text-[#c9d0dc]"}`}>
            {list.length} note{list.length !== 1 ? "s" : ""}{open ? " ▴" : " ▾"}
          </button>
        )}
      </div>
      {open && list.map((n, i) => n.kind === "caption"
        ? <Caption key={i}><Md text={n.text} /></Caption>
        : <Notice key={i} kind={n.kind as "info"} text={n.text} />)}
    </div>
  );
}

const POS: Record<string, string> = { G: "GK", D: "DEF", M: "MID", F: "FWD" };
/** "D" -> "DEF"; labels already spelled out pass through. */
export const posLabel = (p: string) => POS[p] ?? p;

/** Out -> In, with the out player in red and the in player in green. */
export function MoveLine({ position, out, outSub, into, intoSub, dim = false }: {
  position?: string; out: ReactNode; outSub?: ReactNode; into: ReactNode; intoSub?: ReactNode; dim?: boolean;
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
      {position && <Chip tone="muted">{posLabel(position)}</Chip>}
      <b className={dim ? "text-[#c9d0dc]" : "text-out"}>{out}</b>
      {outSub && <span className="text-sm text-muted">{outSub}</span>}
      <svg width="22" height="14" viewBox="0 0 22 14" aria-hidden="true" className="shrink-0">
        <path d="M1 7h18M14 2l5 5-5 5" stroke={dim ? "#6b7a90" : "#8fdcb7"} strokeWidth="2" fill="none" />
      </svg>
      <b className={dim ? "text-[#c9d0dc]" : "text-accent"}>{into}</b>
      {intoSub && <span className="text-sm text-muted">{intoSub}</span>}
    </div>
  );
}

/** One move: chips on top, the move, figures, an optional reason line.
 *  ``variant`` "rent" is the blue one-week lane; "pencilled" is dashed. */
export function MoveCard({ chips, right, move, figures, reason, notes, variant = "default", onClick, selected }: {
  chips?: ReactNode; right?: ReactNode; move: ReactNode; figures?: ReactNode; reason?: ReactNode;
  notes?: ReactNode; variant?: "default" | "rent" | "pencilled"; onClick?: () => void; selected?: boolean;
}) {
  const skin = variant === "rent" ? "border-[#2a3c66] bg-[#131b2c]"
    : variant === "pencilled" ? "border-dashed border-[#2f6b52] bg-transparent"
    : selected ? "border-gain-line bg-gain-bg" : "border-border bg-strip";
  const body = (
    <>
      {(chips || right) && <div className="flex flex-wrap items-center justify-between gap-2">{<div className="flex flex-wrap gap-1.5">{chips}</div>}{right}</div>}
      <div className="text-base">{move}</div>
      {figures && <div className="flex flex-wrap gap-x-4 gap-y-1 text-[13px] text-muted">{figures}</div>}
      {reason && <div className="text-sm leading-relaxed text-[#c9d0dc]">{reason}</div>}
      {notes}
    </>
  );
  const cls = `flex w-full flex-col gap-2 rounded-xl border px-4 py-3.5 text-left ${skin}`;
  return onClick
    ? <button type="button" onClick={onClick} className={`${cls} hover:border-gain-line`}>{body}</button>
    : <div className={cls}>{body}</div>;
}

/** The big answer at the top of a decision page: a green panel when there is
 *  something to do, amber when the answer is "could not check". */
export function VerdictPanel({ eyebrow, headline, tone = "gain", children, side }: {
  eyebrow: string; headline: ReactNode; tone?: "gain" | "warn" | "neutral"; children?: ReactNode; side?: ReactNode;
}) {
  const skin = tone === "warn" ? "border-[#5c4a1f] bg-[#221d10]" : tone === "neutral" ? "border-border bg-strip" : "border-gain-line bg-gain-bg";
  const sideSkin = tone === "warn" ? "border-[#5c4a1f] bg-[#1a160c]" : tone === "neutral" ? "border-border bg-[#10141d]" : "border-gain-line bg-gain-deep";
  const label = tone === "warn" ? "text-[#ffcc66]" : "text-gain-text";
  return (
    <section className={`grid overflow-hidden rounded-2xl border ${skin} ${side ? "lg:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)]" : ""}`}>
      <div className="flex min-w-0 flex-col gap-5 p-6 lg:p-7">
        <div>
          <div className={`text-sm font-semibold ${label}`}>{eyebrow}</div>
          <h2 className="mt-1.5 font-display text-[clamp(26px,3vw,38px)] font-bold leading-[1.08] text-[#f4f6fa]">{headline}</h2>
        </div>
        {children}
      </div>
      {side && <div className={`flex min-w-0 flex-col gap-4 border-t p-6 lg:border-l lg:border-t-0 lg:p-7 ${sideSkin}`}>{side}</div>}
    </section>
  );
}

/** A large figure with its caption, e.g. "+4.6 / points better than rolling". */
export function BigFigure({ value, caption, color }: { value: ReactNode; caption: ReactNode; color?: string }) {
  return (
    <div>
      <div className="font-display text-[clamp(40px,4.5vw,56px)] font-bold leading-none" style={{ color: color ?? "var(--color-accent)" }}>{value}</div>
      <div className="mt-1.5 text-sm text-[#c9d0dc]">{caption}</div>
    </div>
  );
}

export function StatPair({ label, value, color }: { label: string; value: ReactNode; color?: string }) {
  return (
    <div>
      <div className="text-xs text-muted">{label}</div>
      <b className="text-[15px]" style={color ? { color } : undefined}>{value}</b>
    </div>
  );
}

export function Tabs<T extends string>({ tabs, value, onChange, counts = {} }: {
  tabs: readonly T[]; value: T; onChange: (t: T) => void; counts?: Partial<Record<T, number>>;
}) {
  return (
    <div role="tablist" className="flex flex-wrap gap-1 border-b border-border text-[15px]">
      {tabs.map((t) => (
        <button key={t} role="tab" aria-selected={t === value} onClick={() => onChange(t)}
          className={`-mb-px border-b-2 px-4 py-3 ${t === value ? "border-accent font-semibold text-[#f4f6fa]" : "border-transparent text-muted hover:text-text"}`}>
          {t}{counts[t] != null && <span className="ml-1.5 font-normal text-muted">{counts[t]}</span>}
        </button>
      ))}
    </div>
  );
}

/** A segmented choice styled for the verdict panel. */
export function Choice<T extends string | number>({ options, value, onChange }: {
  options: { value: T; label: string; title?: string }[]; value: T | null; onChange: (v: T) => void;
}) {
  return (
    <div className="flex overflow-hidden rounded-lg border border-[#2f6b52] text-sm">
      {options.map((o) => (
        <button key={String(o.value)} title={o.title} onClick={() => onChange(o.value)}
          className={`min-h-11 flex-1 px-2 ${o.value === value ? "bg-gain-line font-semibold text-[#f4f6fa]" : "text-[#c9d0dc] hover:bg-[#123425]"}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Stepper({ value, min, max, onChange, label }: { value: number; min: number; max: number; onChange: (v: number) => void; label: string }) {
  const btn = "h-9 w-9 rounded-lg border border-[#2f6b52] text-text disabled:opacity-40";
  return (
    <div className="flex items-center justify-between gap-3 text-sm text-[#c9d0dc]">
      <span>{label}</span>
      <span className="flex items-center gap-1">
        <button aria-label="Fewer" className={btn} disabled={value <= min} onClick={() => onChange(value - 1)}>−</button>
        <b className="w-6 text-center">{value}</b>
        <button aria-label="More" className={btn} disabled={value >= max} onClick={() => onChange(value + 1)}>+</button>
      </span>
    </div>
  );
}

/** Copy text, reporting whether the browser allowed it. */
export function CopyButton({ text, label, className }: { text: string; label: string; className?: string }) {
  const [state, setState] = useState<"idle" | "done" | "failed">("idle");
  return (
    <button className={className} onClick={() => {
      navigator.clipboard?.writeText(text).then(() => setState("done"), () => setState("failed"));
      setTimeout(() => setState("idle"), 2000);
    }}>
      {state === "done" ? "Copied" : state === "failed" ? "Copy failed" : label}
    </button>
  );
}

export const PRIMARY_BTN = "min-h-11 rounded-lg bg-accent px-4 text-sm font-semibold text-[#062a19] disabled:opacity-50";
export const GHOST_BTN = "min-h-11 rounded-lg border border-[#2f6b52] px-4 text-sm font-semibold text-text hover:bg-[#123425]";
export const QUIET_BTN = "min-h-10 rounded-lg border border-border px-3 text-sm text-[#c9d0dc] hover:bg-panel";
