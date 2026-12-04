/** Fixture difficulty in FPL's own colours -- the palette
 *  fantasy.premierleague.com uses, so a 2 here looks like a 2 there. One
 *  fixed 1-5 scale everywhere: a level is filled with its colour, and a
 *  fractional value (a window's average, a double's mean) is blended between
 *  its two neighbours, so 2.7 reads the same on every horizon. The number is
 *  always printed too, so nothing depends on colour alone. */
import type { ReactNode } from "react";
import type { Cell } from "../lib/api";

const LEVELS: Record<number, { bg: [number, number, number]; fg: string }> = {
  1: { bg: [37, 125, 90], fg: "#ffffff" },
  2: { bg: [0, 255, 134], fg: "#37003c" },
  3: { bg: [235, 235, 228], fg: "#37003c" },
  4: { bg: [255, 0, 90], fg: "#ffffff" },
  5: { bg: [134, 29, 70], fg: "#ffffff" },
};

/** Background and text colour for a difficulty from 1 to 5. */
export function fdrColours(value: number): { background: string; color: string } {
  const v = Math.max(1, Math.min(5, value));
  const lo = Math.floor(v), hi = Math.min(5, lo + 1), t = v - lo;
  const low = LEVELS[lo]!, high = LEVELS[hi]!;
  const rgb = low.bg.map((c, i) => Math.round(c + (high.bg[i]! - c) * t));
  return { background: `rgb(${rgb.join(",")})`, color: (t < 0.5 ? low : high).fg };
}

/** A filled box holding ``label`` (or the difficulty itself). */
export function FdrBadge({ value, label, className = "" }: { value: number | null | undefined; label?: ReactNode; className?: string }) {
  if (value == null || !Number.isFinite(value)) {
    return <span className={`inline-block rounded bg-[#2a2a3e] px-2 py-0.5 text-muted ${className}`}>{label ?? "—"}</span>;
  }
  return (
    <span className={`inline-block rounded px-2 py-0.5 font-semibold ${className}`} style={fdrColours(value)}>
      {label ?? (Number.isInteger(value) ? value : value.toFixed(1))}
    </span>
  );
}

export function FdrCell({ v, digits = 0 }: { v: Cell; digits?: number }) {
  if (typeof v !== "number") return <span className="text-muted">—</span>;
  return <FdrBadge value={v} label={v.toFixed(digits)} className="min-w-8" />;
}

/** `StyledTable` cell renderers for every gameweek column of an FDR grid. */
export function fdrCells(columns: string[], averaged: string[] = []): Record<string, (v: Cell) => ReactNode> {
  const out: Record<string, (v: Cell) => ReactNode> = {};
  for (const c of columns) {
    if (c === "Team") continue;
    out[c] = (v) => <FdrCell v={v} digits={averaged.includes(c) ? 1 : 0} />;
  }
  return out;
}
