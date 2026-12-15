/**
 * Gameweek Review -- a finished gameweek in hindsight: who scored league-wide,
 * then each of your teams (Classic and Draft side by side): what you scored,
 * your captain against the best pick, and the XI you should have played.
 * From fpl/gameweek_review_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Notice, QueryState, SectionTitle, Segmented } from "../../components/ui";
import Decisions from "./Decisions";

interface Meta { gameweeks: number[]; default: number | null; classic: boolean; draft: boolean }
interface Performer { name: string; team: string; pos: string; pts: number; selected_by: number }
interface SquadRow { Player: string; Team: string; Pos: string; Pts: number }
interface Review {
  available: boolean;
  summary?: Record<string, unknown>;
  squad?: { xi: SquadRow[]; bench: SquadRow[]; chip: string | null; bench_boost: boolean };
  captain?: { captain: string; captain_pts: number; best: string; best_pts: number; mult: number; triple: boolean; optimal: boolean; diff: number } | null;
  optimal?: { skip: string | null; actual?: number; optimal?: number; lost?: number;
    captain_swap?: { in: string; in_pts: number; out: string; out_pts: number; mult: number } | null;
    swaps?: { in: string; in_pts: number; out: string; out_pts: number }[] };
}
interface Gw { gw: number; finished: boolean; performers: { top: Performer[]; blankers: Performer[] } | null; classic: Review | null; draft: Review | null }

const GREEN = "#00ff87";
const RED = "#ff4757";
const POS_COLOUR: Record<string, string> = { GK: "#f0c040", DEF: "#4caf50", MID: "#2196f3", FWD: "#e91e63" };

function Stat({ label, value, colour = "#e0e0e0" }: { label: string; value: string | number; colour?: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel px-3 py-2.5 text-center">
      <div className="text-[11px] uppercase tracking-wide text-muted">{label}</div>
      <div className="text-xl font-bold" style={{ color: colour }}>{value}</div>
    </div>
  );
}

function PerformerList({ title, rows, low }: { title: string; rows: Performer[]; low?: boolean }) {
  return (
    <div className="rounded-lg border border-border bg-panel">
      <div className="border-b border-border px-3 py-2 text-sm font-semibold">{title}</div>
      {rows.length === 0 ? <div className="px-3 py-3 text-sm text-muted">No widely-owned player blanked this gameweek.</div>
        : rows.map((p, i) => (
          <div key={i} className="flex items-center gap-2 border-b border-border/60 px-3 py-1.5 text-sm last:border-0">
            <span className="w-5 font-bold text-accent">{i + 1}</span>
            <span className="w-10 rounded px-1 text-center text-[10px] font-bold text-[#111]" style={{ background: POS_COLOUR[p.pos] }}>{p.pos}</span>
            <b className="min-w-0 flex-1 truncate">{p.name}</b>
            <span className="text-xs text-muted">{p.team}{low ? ` · ${Math.round(p.selected_by)}% own` : ""}</span>
            <span className="w-9 rounded-full px-2 text-center text-xs font-bold" style={low ? { background: "#5f2121", color: "#fca5a5" } : { background: GREEN, color: "#1a1a2e" }}>{p.pts}</span>
          </div>
        ))}
    </div>
  );
}

function TeamReview({ title, r, classic }: { title: string; r: Review; classic: boolean }) {
  if (!r.available) return (
    <div className="space-y-2"><SectionTitle>{title}</SectionTitle><Notice kind="info" text="No picks for this gameweek — it may not have started yet." /></div>
  );
  const s = r.summary ?? {};
  const o = r.optimal!;
  const c = r.captain;
  const mv = s.rank_movement as number | null;
  return (
    <div className="space-y-3">
      <SectionTitle>{title}</SectionTitle>
      {classic ? (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <Stat label="GW points" value={String(s.gw_points)} colour={GREEN} />
          <Stat label="GW rank" value={s.gw_rank ? Number(s.gw_rank).toLocaleString() : "—"} />
          <Stat label="Overall rank" value={s.overall_rank ? Number(s.overall_rank).toLocaleString() : "—"} />
          <Stat label="Rank movement" value={mv == null ? "—" : mv > 0 ? `▲ ${mv.toLocaleString()}` : mv < 0 ? `▼ ${Math.abs(mv).toLocaleString()}` : "0"} colour={mv == null || mv === 0 ? "#9ca3af" : mv > 0 ? GREEN : RED} />
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-2">
          <Stat label="GW points" value={String(s.points)} colour={GREEN} />
          <Stat label="Bench points" value={String(s.bench_points)} />
          <Stat label="Top scorer" value={s.top ? `${(s.top as { name: string }).name} (${(s.top as { pts: number }).pts})` : "—"} />
        </div>
      )}

      <div>
        <div className="mb-1 text-sm font-semibold">Starting XI{r.squad?.chip ? <span className="ml-2 rounded bg-[#37003c] px-1.5 text-xs text-accent">{r.squad.chip}</span> : null}</div>
        <StyledTable table={{ columns: ["Player", "Team", "Pos", "Pts"], rows: r.squad!.xi as never }} opts={{ positive: ["Pts"], sortable: false }} />
        {r.squad!.bench_boost ? <Caption>Bench Boost active — all 15 players scored.</Caption> : r.squad!.bench.length > 0 && (
          <div className="mt-2">
            <div className="mb-1 text-sm font-semibold text-muted">Bench</div>
            <StyledTable table={{ columns: ["Player", "Team", "Pos", "Pts"], rows: r.squad!.bench as never }} opts={{ sortable: false }} />
          </div>
        )}
      </div>

      {classic && c && (
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-lg border border-border bg-panel p-3 text-center">
            <div className="text-[11px] uppercase text-muted">Your captain{c.triple ? " (TC)" : ""}</div>
            <div className="font-bold">{c.captain}</div>
            <div className="text-xs text-muted">{c.captain_pts} × {c.mult}</div>
            <div className="text-xl font-extrabold" style={{ color: GREEN }}>{c.captain_pts * c.mult} pts</div>
          </div>
          <div className="rounded-lg border border-border bg-panel p-3 text-center">
            <div className="text-[11px] uppercase text-muted">Best captain option</div>
            <div className="font-bold">{c.best}</div>
            <div className="text-xs text-muted">{c.best_pts} × {c.mult}</div>
            <div className="text-xl font-extrabold" style={{ color: c.optimal ? GREEN : RED }}>{c.best_pts * c.mult} pts</div>
            <div className="text-xs" style={{ color: c.optimal ? GREEN : RED }}>{c.optimal ? "You picked the best." : `${c.diff} pts on the armband`}</div>
          </div>
        </div>
      )}

      <div className="space-y-2">
        <div className="text-sm font-semibold">Best XI in hindsight</div>
        {o.skip ? <Caption>{o.skip}</Caption> : (
          <>
            <div className="grid grid-cols-3 gap-2">
              <Stat label="You scored" value={o.actual!} />
              <Stat label="Best possible" value={o.optimal!} />
              <Stat label="Left behind" value={o.lost!} colour={o.lost! > 0 ? RED : GREEN} />
            </div>
            {o.lost === 0 ? <Notice kind="success" text="Your lineup was optimal: no points were left on the bench." /> : (
              <div className="space-y-1">
                {o.captain_swap && (
                  <div className="flex items-center gap-2 rounded border-l-[3px] border-accent bg-panel px-3 py-1.5 text-sm">
                    <span className="flex-1 font-semibold" style={{ color: GREEN }}>👑 {o.captain_swap.in} ({o.captain_swap.in_pts} × {o.captain_swap.mult})</span>
                    <span className="text-muted">instead of</span>
                    <span className="flex-1 text-right font-semibold" style={{ color: RED }}>👑 {o.captain_swap.out} ({o.captain_swap.out_pts} × {o.captain_swap.mult})</span>
                  </div>
                )}
                {o.swaps!.map((w, i) => (
                  <div key={i} className="flex items-center gap-2 rounded bg-panel px-3 py-1.5 text-sm">
                    <span className="flex-1 font-semibold" style={{ color: GREEN }}>▲ Start {w.in} ({w.in_pts})</span>
                    <span className="text-muted">over</span>
                    <span className="flex-1 text-right font-semibold" style={{ color: RED }}>▼ {w.out} ({w.out_pts})</span>
                  </div>
                ))}
                <Caption>The best legal XI from your fifteen{classic ? ", with the armband on its top outfield scorer" : ""}, against what you played.</Caption>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function GwBody({ gw }: { gw: number }) {
  const q = useQuery({ queryKey: ["review", "gw", gw], queryFn: () => get<Gw>(`/api/fpl/review/gw/${gw}`) });
  return (
    <QueryState q={q} loading={`Loading gameweek ${gw}…`}>{(d) => (
      <div className="space-y-6">
        {!d.finished && <Notice kind="warning" text={`Gameweek ${gw} has not finished yet, so results may be incomplete.`} />}
        <div className="space-y-2">
          <SectionTitle>🔥 GW{gw} league-wide</SectionTitle>
          {!d.performers ? <Caption>No live points for this gameweek.</Caption> : (
            <div className="grid gap-4 lg:grid-cols-2">
              <PerformerList title="Top scorers" rows={d.performers.top} />
              <PerformerList title="Notable blankers (10%+ owned, played, 0–1 pts)" rows={d.performers.blankers} low />
            </div>
          )}
        </div>
        {(d.classic || d.draft) ? (
          <div className={`grid gap-6 ${d.classic && d.draft ? "xl:grid-cols-2" : ""}`}>
            {d.classic && <TeamReview title="🏆 Your Classic team" r={d.classic} classic />}
            {d.draft && <TeamReview title="📋 Your Draft team" r={d.draft} classic={false} />}
          </div>
        ) : <Notice kind="info" text="Set your Classic or Draft team on League Setup to see your own review." />}
      </div>
    )}</QueryState>
  );
}

export default function GameweekReview() {
  const meta = useQuery({ queryKey: ["review", "meta"], queryFn: () => get<Meta>("/api/fpl/review/meta") });
  const [gw, setGw] = useState<number | null>(null);
  const [view, setView] = useState<"Gameweek" | "Season decisions">("Gameweek");
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">📋 Gameweek Review</h1>
        <p className="text-sm text-muted">A gameweek in hindsight: who scored, what you scored, and the team you should have picked.</p>
      </div>
      <Segmented options={["Gameweek", "Season decisions"] as const} value={view} onChange={setView} />
      {view === "Season decisions" ? <Decisions /> : (
      <QueryState q={meta} loading="Loading gameweeks…">{(m) => {
        if (m.default == null) return <Notice kind="info" text="No completed gameweeks yet. Check back after the first one finishes." />;
        const current = gw ?? m.default;
        return (
          <>
            <div className="flex flex-wrap gap-1">
              {m.gameweeks.map((g) => (
                <button key={g} onClick={() => setGw(g)}
                  className={`min-w-9 rounded border px-2 py-1 text-sm ${g === current ? "border-accent bg-accent/15 font-bold text-accent" : "border-border text-muted hover:text-text"}`}>
                  {g}
                </button>
              ))}
            </div>
            <GwBody gw={current} />
          </>
        );
      }}</QueryState>
      )}
    </div>
  );
}
