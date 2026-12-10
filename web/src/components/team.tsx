/**
 * The sections both Team Analysis pages share: season highlights (Best XI,
 * MVP, best clubs), points by position, and the bench analysis. Shared so the
 * Draft and Classic pages cannot drift apart.
 */
import type { ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../lib/api";
import StyledTable from "./StyledTable";
import Chart from "./Chart";
import { Caption, Notice, SectionTitle, Skeleton } from "./ui";

export const POS_COLOUR: Record<string, string> = { GK: "#f39c12", DEF: "#3498db", MID: "#2ecc71", FWD: "#e74c3c" };
const POSITIONS = ["GK", "DEF", "MID", "FWD"];

export function Stat({ label, value, colour = "#00ff87", sub }: { label: string; value: ReactNode; colour?: string; sub?: ReactNode }) {
  return (
    <div className="rounded-lg border border-border bg-panel px-3 py-2.5 text-center">
      <div className="text-[11px] uppercase tracking-wide text-muted">{label}</div>
      <div className="text-xl font-bold" style={{ color: colour }}>{value}</div>
      {sub && <div className="text-xs text-muted">{sub}</div>}
    </div>
  );
}

export interface Highlights {
  best_11: { formation: string; total_points: number; players: { position: string; player: string; team: string; total_points: number }[] };
  mvp: { player: string; team: string; position: string; total_points: number; goals: number; assists: number; starts: number; times_captained?: number } | null;
  mvp_stats: { label: string; value: number; colour: string; sub: string | null }[];
  clubs: { Rank: number; Club: string; Players: string; Points: number }[];
}

const MEDAL: Record<number, [string, string]> = { 1: ["🥇", "#ffd700"], 2: ["🥈", "#c0c0c0"], 3: ["🥉", "#cd7f32"] };

export function SeasonHighlights({ h }: { h: Highlights | null; classic?: boolean }) {
  if (!h) return <Caption>Season highlights appear once you have gameweek data.</Caption>;
  const b = h.best_11;
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div className="flex flex-col rounded-lg border border-border bg-panel p-4">
        <div className="mb-3 flex items-center justify-between border-b border-border pb-2">
          <div className="flex items-center gap-2 text-lg font-bold">⭐ Season Best XI
            <span className="rounded-full border border-accent/50 px-2 py-0.5 text-xs font-semibold text-accent">{b.formation}</span>
          </div>
          <div className="text-right"><div className="text-[11px] uppercase tracking-wide text-muted">Total</div>
            <div className="text-xl font-extrabold leading-none text-[#ffd700]">{b.total_points}</div></div>
        </div>
        {/* The rows share the box's height: the card is stretched to match the
            MVP and clubs column beside it, and fixed-height rows left a band of
            empty space under the XI. A gap between position groups shows the
            formation's shape. */}
        {b.players.length === 0 ? <Caption>Not enough player data to form a Best XI.</Caption> : <div className="flex flex-1 flex-col">{b.players.map((p, i) => {
          const newGroup = i > 0 && b.players[i - 1]!.position !== p.position;
          return (
            <div key={i} className={`flex flex-1 items-center gap-3 border-b border-border/40 py-1 text-base last:border-0 ${newGroup ? "mt-1.5 border-t border-t-border" : ""}`}>
              <span className="w-12 rounded px-1 py-0.5 text-center text-xs font-bold text-white" style={{ background: POS_COLOUR[p.position] }}>{p.position}</span>
              <span className="flex-1 truncate font-medium">{p.player}</span>
              <span className="w-12 text-sm text-muted">{p.team}</span>
              <b className="w-10 text-right text-lg text-accent">{p.total_points}</b>
            </div>
          );
        })}</div>}
      </div>
      <div className="space-y-4">
        <div className="rounded-lg border-2 border-[#ffd700]/70 bg-panel p-4 text-center">
          <div className="text-[11px] uppercase text-muted">👑 Team MVP</div>
          {!h.mvp ? <Caption>No MVP data yet.</Caption> : (
            <>
              <div className="text-xl font-bold text-[#ffd700]">{h.mvp.player}</div>
              <div className="mb-2 text-xs text-muted">{h.mvp.team} · {h.mvp.position}</div>
              {/* Points on its own, large; the rest three to a row beside it. */}
              <div className="flex items-center gap-4">
                {h.mvp_stats[0] && (
                  <div className="min-w-24 border-r border-border pr-4">
                    <div className="text-5xl font-extrabold leading-none" style={{ color: h.mvp_stats[0].colour }}>{h.mvp_stats[0].value}</div>
                    <div className="mt-1 text-xs text-muted">{h.mvp_stats[0].label}</div>
                  </div>
                )}
                <div className="grid flex-1 grid-cols-3 gap-y-2 text-center">
                  {h.mvp_stats.slice(1).map((x) => (
                    <div key={x.label}><div className="text-xl font-bold" style={{ color: x.colour }}>{x.value}</div>
                      <div className="text-[11px] text-muted">{x.label}{x.sub && <span className="text-muted/70"> · {x.sub}</span>}</div></div>
                  ))}
                </div>
              </div>
              <div className="mt-2 text-[11px] italic text-muted">Points are scored while on your team; the rest are his season totals. A DC return is a match where his defensive contribution reached the threshold for 2 points (10 for a defender, 12 for a midfielder).</div>
            </>
          )}
        </div>
        <div className="rounded-lg border border-border bg-panel p-3">
          <div className="mb-2 text-sm font-semibold">🏆 Best clubs</div>
          {h.clubs.length === 0 ? <Caption>No club data yet.</Caption> : h.clubs.map((c) => (
            <div key={c.Club} className="mb-1.5 flex items-center gap-3 rounded border-l-4 bg-panel-2 px-3 py-2" style={{ borderColor: MEDAL[c.Rank]?.[1] ?? "#666" }}>
              <span className="text-2xl">{MEDAL[c.Rank]?.[0]}</span>
              <div className="min-w-0 flex-1"><div className="font-semibold">{c.Club}</div><div className="truncate text-xs text-muted">{c.Players}</div></div>
              <b className="text-lg" style={{ color: MEDAL[c.Rank]?.[1] }}>{c.Points}</b>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export interface Positions { positions: Record<string, number>; total: number; players: Table | null }

export function PointsByPosition({ p }: { p: Positions | null }) {
  if (!p) return <Caption>No position data yet (the season may not have started).</Caption>;
  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <div className="space-y-2">
        <Chart height={260} modebar={false} data={[{ type: "pie", labels: POSITIONS, values: POSITIONS.map((x) => p.positions[x] ?? 0),
          marker: { colors: POSITIONS.map((x) => POS_COLOUR[x] ?? "#888") }, textinfo: "label+percent", hole: 0.45, sort: false,
          hovertemplate: "%{label}: %{value} pts (%{percent})<extra></extra>" }]}
          layout={{ showlegend: false, margin: { t: 10, b: 10, l: 10, r: 10 } }} />
        <div className="grid grid-cols-4 gap-2">
          {POSITIONS.map((x) => <Stat key={x} label={x} value={p.positions[x] ?? 0} colour={POS_COLOUR[x]} sub={p.total ? `${(((p.positions[x] ?? 0) / p.total) * 100).toFixed(0)}%` : ""} />)}
        </div>
      </div>
      <div>
        <div className="mb-1 text-sm font-semibold">Player breakdown</div>
        {p.players ? <StyledTable table={p.players} opts={{ positive: ["Total Points"], maxHeight: 420 }} /> : <Caption>No player data.</Caption>}
        <Caption>Points each player scored while on your team this season.</Caption>
      </div>
    </div>
  );
}

export interface Bench { total_bench_pts: number; avg_bench_pts: number; total_points_lost: number; worst: { gw: number; points_lost: number } | null;
  chart: { gw: number; points_lost: number; bench_boost: boolean }[]; rows: Record<string, unknown>[] }

/** Fetched separately: it replays every gameweek, so the rest of the page
 *  shows while it computes. */
export function BenchAnalysis({ url, queryKey }: { url: string; queryKey: unknown[] }) {
  const q = useQuery({ queryKey, queryFn: () => get<{ bench: Bench | null }>(url) });
  if (q.isPending) return <Skeleton label="Replaying every gameweek's bench…" />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  return <BenchView b={q.data.bench} />;
}

/** The bench analysis itself, from bench_analysis.bench_view's shape. */
export function BenchView({ b }: { b: Bench | null }) {
  if (!b) return <Caption>Not enough data for bench analysis.</Caption>;
  const max = Math.max(1, ...b.chart.map((c) => c.points_lost));
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="Bench points" value={b.total_bench_pts} />
        <Stat label="Avg bench pts / GW" value={b.avg_bench_pts.toFixed(1)} />
        <Stat label="Points left behind" value={b.total_points_lost} colour="#f87171" />
        <Stat label="Worst week" value={b.worst ? `GW${b.worst.gw}: ${b.worst.points_lost}` : "—"} colour="#f87171" />
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Chart height={300} modebar={false} data={[{ type: "bar", x: b.chart.map((c) => c.gw), y: b.chart.map((c) => c.points_lost),
          marker: { color: b.chart.map((c) => c.bench_boost ? "rgba(100,100,100,0.5)" : `rgb(${Math.round(60 + 160 * c.points_lost / max)},${Math.round(200 - 140 * c.points_lost / max)},60)`) },
          hovertemplate: "GW %{x}: %{y} pts left on the bench<extra></extra>" }]}
          layout={{ title: { text: "Points left on the bench, by gameweek" }, margin: { t: 40, b: 40, l: 45, r: 10 }, xaxis: { title: { text: "Gameweek" }, dtick: 1 }, yaxis: { title: { text: "Points" } } }} />
        <StyledTable table={{ columns: ["GW", "Actual", "Bench Pts", "Optimal", "Pts Lost", "Top Bench Player"], rows: b.rows as never }} opts={{ negative: ["Pts Lost"], maxHeight: 300, sortable: false }} />
      </div>
      <Caption>Each week's best legal XI from your fifteen against the one you played. Bench Boost weeks (grey) and Free Hits are left out of the averages.</Caption>
    </div>
  );
}

export { SectionTitle };
