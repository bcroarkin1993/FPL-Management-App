/**
 * Chip Strategy -- what each chip is worth in expected points for every
 * gameweek the projections reach, how long you have left to play it, and (in
 * a head-to-head league) the win probability it buys against who you play.
 * From classic/chip_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, SectionTitle } from "../../components/ui";

type Msg = { kind: "info" | "warning" | "success"; text: string };
interface Pill { chip: string; label: string; color: string; state: "available" | "later" | "used"; opens?: number; played?: string }
interface Page {
  status: "ok" | "no_squad" | "empty_squad"; gameweek: number; reason?: string;
  clock: { headline: Msg; pills: Pill[]; cancel_note: string };
  stale_note?: string | null; horizon_warning?: string | null; gameweeks?: number[];
  grid?: { table: Table; span: [number, number] | null; caption: string } | null;
  solve_caption?: string;
  solved?: { message: string | null; budget_caption: string | null; lines: string[] } | null;
  h2h?: { empty: string } | { table: Table; chip_cols: string[]; best: string | null; disagree: string | null; caption: string } | null;
  verdicts?: string[];
  schedule?: { caption?: string; lines?: string[] };
}

function PillRow({ pills }: { pills: Pill[] }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {pills.map((p) =>
        p.state === "available" ? (
          <span key={p.chip} className="rounded-full px-3 py-1 text-xs font-bold text-white" style={{ background: p.color }}>{p.label}</span>
        ) : p.state === "later" ? (
          <span key={p.chip} className="rounded-full border border-dashed border-[#4b5563] bg-[#2d2d2d] px-3 py-1 text-xs text-[#9ca3af]">{p.label} · GW{p.opens}</span>
        ) : (
          <span key={p.chip} className="rounded-full bg-[#2d2d2d] px-3 py-1 text-xs text-[#666]">{p.label} ({p.played})</span>
        ))}
    </div>
  );
}

const pct = (v: number) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`;
const signed = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;

export default function ChipStrategy() {
  const [solve, setSolve] = useState(false);
  const q = useQuery({
    queryKey: ["chips", solve],
    queryFn: () => get<Page>(`/api/classic/chips/page?solve=${solve}`),
    placeholderData: keepPreviousData,
  });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">🃏 Chip Strategy</h1>
        <p className="text-sm text-muted">What each chip is worth in expected points, for every gameweek the projections reach — plus how long you have left to play it.</p>
      </div>
      <QueryState q={q} loading="Valuing your chips…">{(p) => <Body p={p} solve={solve} solving={q.isFetching && solve} onSolve={() => setSolve(true)} />}</QueryState>
    </div>
  );
}

function Body({ p, solve, solving, onSolve }: { p: Page; solve: boolean; solving: boolean; onSolve: () => void }) {
  const gwCols = (p.gameweeks ?? []).map((g) => `GW${g}`);
  const fmt: Record<string, (v: number) => string> = {};
  const range: Record<string, [number, number]> = {};
  for (const c of gwCols) {
    fmt[c] = (v) => v.toFixed(1);
    if (p.grid?.span) range[c] = p.grid.span;
  }
  return (
    <>
      <Notice kind={p.clock.headline.kind} text={p.clock.headline.text} />
      <PillRow pills={p.clock.pills} />
      <Caption>{p.clock.cancel_note}</Caption>
      {p.status !== "ok" ? (
        <>
          {p.stale_note && <Caption>{p.stale_note}</Caption>}
          <Notice kind="warning" text={p.reason ?? ""} />
        </>
      ) : (
        <>
          {p.stale_note && <Caption>{p.stale_note}</Caption>}
          {p.horizon_warning && <Notice kind="warning" text={p.horizon_warning} />}

          {p.grid ? (
            <>
              <SectionTitle>Expected points each chip would add</SectionTitle>
              <StyledTable table={p.grid.table} opts={{ format: fmt, positive: gwCols, range, left: ["Chip"] }} />
              <Caption>{p.grid.caption}</Caption>
            </>
          ) : <Notice kind="info" text="No chip could be valued for this window — see the data notes below." />}

          <SectionTitle>Free Hit and Wildcard</SectionTitle>
          <Caption>{p.solve_caption}</Caption>
          {!solve ? (
            <button onClick={onSolve} className="rounded-md bg-[#ff4757] px-4 py-2 font-semibold text-white">Value Free Hit and Wildcard</button>
          ) : solving ? <Caption>Solving squads…</Caption>
            : p.solved?.message ? <Notice kind="info" text={p.solved.message} />
            : p.solved ? (
              <div className="space-y-1 text-sm">
                {p.solved.budget_caption && <Caption>{p.solved.budget_caption}</Caption>}
                {p.solved.lines.map((l, i) => <p key={i}><Md text={l} /></p>)}
              </div>
            ) : null}

          {p.h2h && (
            <>
              <SectionTitle>Against who you actually play</SectionTitle>
              {"empty" in p.h2h ? <Caption>{p.h2h.empty}</Caption> : (
                <>
                  <StyledTable table={p.h2h.table} opts={{
                    positive: p.h2h.chip_cols,
                    format: {
                      ...Object.fromEntries(p.h2h.chip_cols.map((c) => [c, pct])),
                      "P(win)": (v: number) => `${(v * 100).toFixed(0)}%`, You: (v: number) => v.toFixed(1),
                      Them: (v: number) => v.toFixed(1), Margin: signed,
                    },
                  }} />
                  {p.h2h.best && <p className="text-sm"><Md text={p.h2h.best} /></p>}
                  {p.h2h.disagree && <Notice kind="info" text={p.h2h.disagree} />}
                  <Caption><Md text={p.h2h.caption} /></Caption>
                </>
              )}
            </>
          )}

          <SectionTitle>What to do</SectionTitle>
          <div className="space-y-1 text-sm">{(p.verdicts ?? []).map((l, i) => <p key={i}><Md text={l} /></p>)}</div>

          <SectionTitle>Blank and double gameweeks</SectionTitle>
          {p.schedule?.caption && <Caption>{p.schedule.caption}</Caption>}
          {p.schedule?.lines && p.schedule.lines.length > 0 && (
            <ul className="list-disc space-y-1 pl-5 text-sm">{p.schedule.lines.map((l, i) => <li key={i}><Md text={l} /></li>)}</ul>
          )}
        </>
      )}
    </>
  );
}
