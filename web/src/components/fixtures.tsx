/**
 * The parts Draft and Classic Fixture Projections share: the overview table,
 * the win bar, score cards, lineup and bench cards, key differentials and the
 * head-to-head record. One implementation, so the two pages cannot drift --
 * the same reason the two Home pages share `home.tsx`.
 */
import type { Table } from "../lib/api";
import StyledTable from "./StyledTable";
import { Caption, SectionTitle } from "./ui";

export type Status = "played" | "dnp" | "live" | "upcoming" | null;
export interface FxCard {
  name: string; team: string | null; matchup: string | null; proj: number;
  live: number | null; status: Status; captain?: boolean; xiOut?: string[];
}
export interface FxBench { label: string; name: string; meta: string; proj: number; live: number | null; status: Status }
export interface FxGroup { position: string; name: string; color: string; players: FxCard[] }
export interface FxRow {
  team1: string; team2: string; blended1: number; blended2: number; live1: number | null; live2: number | null;
  orig1: number; orig2: number; pct1: number; pct2: number; colour1: string; colour2: string;
}
export interface Diff { player: string; epl_team: string; position: string; points: number; matchup: string }
export interface H2HRecord { wins: number; draws: number; losses: number; t1_pct: number; t2_pct: number; matches: Table | null }
export interface CaptainInfo {
  team1_captain: string; team1_captain_pts: number; team1_multiplier: number;
  team2_captain: string; team2_captain_pts: number; team2_multiplier: number; is_predicted: boolean;
}

const POS_COLOURS: Record<string, string> = { G: "#f59e0b", D: "#3b82f6", M: "#10b981", F: "#ef4444" };
/** "+1.2" / "-0.4" / "0.0" -- rounded before signing, so a difference of
 *  -0.02 reads "0.0" rather than "-0.0". */
export const signed = (v: number, d = 1) => {
  const r = Number(v.toFixed(d));
  return r === 0 ? (0).toFixed(d) : (r > 0 ? "+" : "") + r.toFixed(d);
};

export function OverviewTable({ rows, live }: { rows: FxRow[]; live: boolean }) {
  const score = (r: FxRow, side: 1 | 2) => {
    const blended = side === 1 ? r.blended1 : r.blended2;
    if (!live) return <span className="text-[#ccc]">{blended.toFixed(1)}</span>;
    const liveV = (side === 1 ? r.live1 : r.live2) ?? 0;
    const orig = side === 1 ? r.orig1 : r.orig2;
    const diff = blended - orig;
    return (
      <div>
        <div className="text-xl font-bold text-[#e74c3c]">{liveV.toFixed(0)}</div>
        <div className="text-xs text-[#bbb]">→ {blended.toFixed(1)} proj</div>
        <div className="text-[10px] text-dim">orig: {orig.toFixed(1)}{" "}
          <span className={diff > 0 ? "text-accent-alt" : diff < 0 ? "text-bad" : ""}>({signed(diff)})</span></div>
      </div>
    );
  };
  const pct = (v: number, colour: string) => (
    <span className="inline-block min-w-14 rounded-md px-2 py-1 text-sm font-bold text-white" style={{ background: colour }}>{v.toFixed(0)}%</span>
  );
  return (
    <>
    {/* Phone: one card per match. Seven columns cannot fit 390px. */}
    <div className="space-y-2 md:hidden" data-testid="fixtures-cards">
      {rows.map((r, i) => (
        <div key={i} className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-2 rounded-xl border border-border bg-panel px-3 py-2.5 text-center">
          <div className="min-w-0"><div className="truncate text-sm font-semibold">{r.team1}</div>{score(r, 1)}</div>
          <div className="flex flex-col items-center gap-1">{pct(r.pct1, r.colour1)}<span className="text-[10px] text-dim">vs</span>{pct(r.pct2, r.colour2)}</div>
          <div className="min-w-0"><div className="truncate text-sm font-semibold">{r.team2}</div>{score(r, 2)}</div>
        </div>
      ))}
    </div>
    <div className="hidden overflow-hidden rounded-xl border border-border md:block">
      <table className="w-full text-sm">
        <thead className="bg-gradient-to-br from-[#37003c] to-[#5a0050] text-xs uppercase tracking-wide text-white">
          <tr>{["Team", live ? "Live / Proj" : "Proj", "Win %", "", "Win %", live ? "Live / Proj" : "Proj", "Team"].map((h, i) => <th key={i} className="px-2 py-3">{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-t border-border text-center hover:bg-panel/60">
              <td className="px-3 py-3 text-right font-semibold">{r.team1}</td>
              <td>{score(r, 1)}</td>
              <td>{pct(r.pct1, r.colour1)}</td>
              <td className="text-xs text-dim">vs</td>
              <td>{pct(r.pct2, r.colour2)}</td>
              <td>{score(r, 2)}</td>
              <td className="px-3 py-3 text-left font-semibold">{r.team2}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    </>
  );
}

export function WinBar({ name1, name2, p }: { name1: string; name2: string; p: number }) {
  const p1 = Math.max(0, Math.min(100, Math.round(p * 1000) / 10));
  const p2 = Math.round((100 - p1) * 10) / 10;
  return (
    <div>
      {/* Labels at either end, not at the bar's proportions: at 0/100 a
          proportional column has no width and the losing side's name vanished. */}
      <div className="mb-1 flex justify-between gap-4 text-sm font-semibold">
        <div className="truncate"><span className="text-[#60a5fa]">{p1}%</span> {name1}</div>
        <div className="truncate text-right">{name2} <span className="text-[#f87171]">{p2}%</span></div>
      </div>
      <div className="grid h-9 overflow-hidden rounded-full" style={{ gridTemplateColumns: `${p1}% ${p2}%` }}>
        <div className="bg-[#2563eb]" /><div className="bg-[#dc2626]" />
      </div>
    </div>
  );
}

export function ScoreCard({ title, isLive, live, score, preMatch, label }: {
  title: string; isLive: boolean; live: number | null; score: number; preMatch: number; label: string;
}) {
  const diff = score - preMatch;
  return (
    <div className="rounded-xl bg-gradient-to-br from-[#37003c] to-[#5a0050] p-4">
      <div className="text-sm text-white">{title}</div>
      {isLive && live != null ? (
        <>
          <div className="flex items-baseline gap-3">
            <span className="text-3xl font-bold text-accent">{live.toFixed(0)}</span>
            <span className="text-white/70">→ {score.toFixed(1)} proj</span>
          </div>
          <div className="text-xs text-white/60">Pre-match: {preMatch.toFixed(1)}{" "}
            <span style={{ color: diff > 0 ? "#00ff87" : diff < 0 ? "#ff6b6b" : undefined }}>({signed(diff)})</span></div>
        </>
      ) : (
        <>
          <div className="text-3xl font-bold text-accent">{score.toFixed(1)}</div>
          <div className="text-xs text-white/60">{label}</div>
        </>
      )}
    </div>
  );
}

const BADGE: Record<string, [string, string]> = {
  played: ["Played", "bg-[#1a472a] text-[#7ee2a8]"], dnp: ["Did not play", "bg-[#4a2424] text-[#f0a0a0]"],
  live: ["In play", "bg-[#4a3d10] text-[#ffd666]"], upcoming: ["Upcoming", "bg-[#2a2a40] text-muted"],
};

function PlayerCard({ p }: { p: FxCard }) {
  const done = p.status === "played" || p.status === "dnp";
  const pts = p.status === "dnp" ? 0 : p.live ?? 0;
  const diff = pts - p.proj;
  const badge = p.status ? BADGE[p.status] : undefined;
  return (
    <div className={`mb-1 flex items-center justify-between rounded-md border-l-[3px] bg-[#15152a] px-3 py-2 ${p.status === "played" ? "border-accent-alt" : "border-[#555]"} ${p.status === "dnp" ? "opacity-60" : ""}`}>
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-sm font-semibold"><span className="min-w-0 truncate">{p.name}</span>
          {p.captain && <span className="rounded bg-[#4a3d10] px-1.5 py-0.5 text-[9px] font-semibold text-[#ffd666]">C</span>}
          {badge && <span className={`rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${badge[1]}`}>{badge[0]}</span>}
          {p.xiOut && p.xiOut.length > 0 && (
            <span className="rounded-lg bg-[#4a3d10] px-1.5 text-[10px] font-bold text-[#ffd666]"
              title={`${p.xiOut.join(" and ")} ${p.xiOut.length > 1 ? "leave" : "leaves"} him out of the XI; another source names him, so the projection defers to FFP's start probability.`}>XI?</span>
          )}
        </div>
        <div className="text-[10px] uppercase text-dim">{p.team}</div>
        {p.matchup && <div className="text-[10px] text-muted">{p.matchup}</div>}
      </div>
      <div className="min-w-16 text-right">
        {done ? (
          <>
            <div className="text-lg font-bold text-accent-alt">{pts.toFixed(0)}</div>
            <div className={`text-[10px] ${diff > 0 ? "text-accent-alt" : diff < 0 ? "text-bad" : "text-dim"}`}>proj: {p.proj.toFixed(1)} ({signed(diff)})</div>
          </>
        ) : (
          <>
            <div className="text-base font-semibold text-[#ccc]">{p.proj.toFixed(1)}</div>
            {p.status && <div className="text-[10px] text-dim">projected</div>}
          </>
        )}
      </div>
    </div>
  );
}

export function Lineup({ groups, bench }: { groups: FxGroup[]; bench: FxBench[] }) {
  return (
    <>
      {groups.map((g) => (
        <div key={g.position}>
          <div className="mb-1 rounded px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wide text-white" style={{ background: g.color }}>{g.name}</div>
          {g.players.map((p, i) => <PlayerCard key={`${p.name}${i}`} p={p} />)}
        </div>
      ))}
      {bench.length > 0 && (
        <div>
          <div className="mb-1 rounded bg-[#2a2a40] px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted">Bench</div>
          {bench.map((b, i) => (
            <div key={`${b.name}${i}`} className={`mb-1 flex items-center justify-between rounded-md border-l-[3px] border-dashed bg-[#15152a] px-3 py-1.5 ${b.status === "played" ? "border-accent-alt" : "border-[#555]"} ${b.status === "dnp" ? "opacity-60" : ""}`}>
              <div className="w-14 text-[9px] font-bold uppercase text-dim">{b.label}</div>
              <div className="min-w-0 flex-1"><div className="truncate text-sm">{b.name}</div><div className="text-[10px] uppercase text-dim">{b.meta}</div></div>
              <div className="text-right">
                {b.status === "played" ? (<><div className="font-bold text-accent-alt">{(b.live ?? 0).toFixed(0)}</div><div className="text-[10px] text-dim">proj: {b.proj.toFixed(1)}</div></>)
                  : b.status === "dnp" ? (<><div className="font-bold text-accent-alt">0</div><div className="text-[10px] text-dim">did not play</div></>)
                  : (<><div className="text-muted">{b.proj.toFixed(1)}</div>{b.status && <div className="text-[10px] text-dim">projected</div>}</>)}
              </div>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

export function Differentials({ names, diffs, captain, caption }: {
  names: [string, string]; diffs: [Diff[], Diff[]]; captain?: CaptainInfo | null; caption?: string;
}) {
  if (!diffs[0].length && !diffs[1].length && !captain) return null;
  return (
    <>
      <SectionTitle>Key Differentials</SectionTitle>
      {captain && (
        <div className="card text-center">
          <div className="mb-3 text-sm font-semibold text-accent">Captain Comparison{captain.is_predicted ? " (Predicted)" : ""}</div>
          <div className="flex items-center justify-between">
            {[[names[0], captain.team1_captain, captain.team1_captain_pts, captain.team1_multiplier],
              [names[1], captain.team2_captain, captain.team2_captain_pts, captain.team2_multiplier]].map(([n, c, pts, m], i) => (
              <div key={i} className="flex-1">
                <div className="text-sm text-white/70">{n}</div>
                <div className="font-bold text-white">{c}</div>
                <div className="text-2xl font-bold text-accent">{(Number(pts) * Number(m)).toFixed(1)}</div>
                <div className="text-[11px] text-white/50">{Number(pts).toFixed(1)} × {m}x</div>
              </div>
            ))}
          </div>
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {([[names[0], diffs[0]], [names[1], diffs[1]]] as const).map(([name, list]) => (
          <div key={name} className="card">
            <div className="mb-2 font-semibold text-accent">{name}</div>
            {list.length ? list.map((p, i) => (
              <div key={`${p.player}${i}`} className="flex items-center justify-between border-b border-border/50 py-1.5 text-sm">
                <span><span className="mr-2 rounded px-1.5 text-xs font-bold text-white" style={{ background: POS_COLOURS[p.position] ?? "#666" }}>{p.position}</span>
                  {p.player} <span className="text-xs text-dim">{p.epl_team} · {p.matchup}</span></span>
                <span className="font-semibold">{p.points.toFixed(1)}</span>
              </div>
            )) : <div className="text-sm text-dim">No unique players</div>}
          </div>
        ))}
      </div>
      {caption && <Caption>{caption}</Caption>}
    </>
  );
}

export function HeadToHead({ h2h, names }: { h2h: H2HRecord; names: [string, string] }) {
  return (
    <>
      <SectionTitle>Head-to-Head History</SectionTitle>
      <div className="card">
        <div className="mb-3 grid grid-cols-3 text-center">
          {([[h2h.wins, `${names[0]} Wins`, "#28a745"], [h2h.draws, "Draws", "#6c757d"], [h2h.losses, `${names[1]} Wins`, "#dc3545"]] as const).map(([n, label, c]) => (
            <div key={label}><div className="text-4xl font-bold" style={{ color: c }}>{n}</div>
              <div className="text-xs uppercase text-muted">{label}</div></div>
          ))}
        </div>
        <div className="flex h-2 overflow-hidden rounded bg-[#e9ecef]">
          <div style={{ width: `${h2h.t1_pct}%`, background: "#28a745" }} />
          <div style={{ width: `${100 - h2h.t1_pct - h2h.t2_pct}%`, background: "#6c757d" }} />
          <div style={{ width: `${h2h.t2_pct}%`, background: "#dc3545" }} />
        </div>
      </div>
      {h2h.matches && (
        <details className="rounded-lg border border-border px-3 py-2 text-sm">
          <summary className="cursor-pointer">View Past Matchups</summary>
          <StyledTable table={h2h.matches} />
        </details>
      )}
    </>
  );
}
