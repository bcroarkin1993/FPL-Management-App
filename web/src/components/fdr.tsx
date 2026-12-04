/** Fixture difficulty as the legacy optimizer pages paint it: one of five
 *  fixed colours, 1 (easiest) to 5, with the number printed so it reads
 *  without colour. Shared by the Wildcard and Initial Squad pages. */
import type { ReactNode } from "react";
import type { Cell } from "../lib/api";

const FDR_BG: Record<number, string> = { 1: "#00c853", 2: "#86efac", 3: "#ffc107", 4: "#ff9800", 5: "#dc3545" };

export function FdrCell({ v, digits = 0 }: { v: Cell; digits?: number }) {
  if (typeof v !== "number") return <span className="text-muted">—</span>;
  const level = Math.max(1, Math.min(5, Math.round(v)));
  return (
    <span className="inline-block min-w-8 rounded px-2 py-0.5 font-semibold"
      style={{ background: FDR_BG[level], color: level >= 5 ? "#fff" : "#111" }}>{v.toFixed(digits)}</span>
  );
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
