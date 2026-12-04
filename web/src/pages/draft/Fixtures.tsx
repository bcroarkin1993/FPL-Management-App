/**
 * Draft Fixture Projections -- every fixture's projected (or live) score and
 * win probability, then one fixture in detail. All of it comes from
 * fixture_service, the module the legacy page renders from, so the overview
 * and the detail come from one analysis and cannot disagree about a score.
 */
import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

type Status = "played" | "dnp" | "live" | "upcoming" | null;
interface Card { name: string; team: string | null; matchup: string | null; display_pts: number; status: Status; live_pts: number | null }
interface BenchCard { label: string; name: string; meta: string; display_pts: number; status: Status; live_pts: number | null }
interface Group { position: string; name: string; color: string; players: Card[] }
interface Side { display_name: string; score: number; live: number | null; pre_match: number; lineup: Group[]; bench: BenchCard[] }
interface Diff { player: string; epl_team: string; position: string; points: number; matchup: string }
interface Detail {
  fixture: string; is_live: boolean; p_team1: number; use_blended: boolean; subs: string[];
  teams: [Side, Side]; diffs: [Diff[], Diff[]];
  h2h: { wins: number; draws: number; losses: number; t1_pct: number; t2_pct: number; matches: Table | null } | null;
}
interface Row {
  team1: string; team2: string; blended1: number; blended2: number; live1: number | null; live2: number | null;
  orig1: number; orig2: number; pct1: number; pct2: number; colour1: string; colour2: string;
}
interface Overview {
  status: "ok" | "no_fixtures" | "no_projections"; gameweek: number; is_live: boolean; fixtures: string[];
  ffp: { kind: "info" | "warning"; text: string } | null; rows?: Row[]; caption?: string;
}

const POS_COLOURS: Record<string, string> = { G: "#f59e0b", D: "#3b82f6", M: "#10b981", F: "#ef4444" };
const signed = (v: number, d = 1) => (v > 0 ? "+" : "") + v.toFixed(d);

export default function Fixtures() {
  const qc = useQueryClient();
  const [auto, setAuto] = useState(false);
  const q = useQuery({
    queryKey: ["draftFixtures", "overview"],
    queryFn: () => get<Overview>("/api/draft/fixtures/overview"),
    refetchInterval: auto ? 60_000 : false,
  });
  const live = q.data?.is_live ?? false;
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <h1 className="text-3xl font-bold">Upcoming Fixtures &amp; Projections</h1>
      <div className="flex items-center justify-between">
        <h2 className="text-xl font-semibold">
          {q.data ? (live ? `🔴 LIVE - Gameweek ${q.data.gameweek}` : `Gameweek ${q.data.gameweek} Fixtures Overview`) : ""}
        </h2>
        <div className="flex items-center gap-3 text-sm">
          {live && (
            <label className="flex items-center gap-1" title="Auto-refresh every 60s">
              <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Auto
            </label>
          )}
          <button title="Refresh live data" onClick={() => qc.invalidateQueries({ queryKey: ["draftFixtures"] })}
            className="rounded-md border border-border px-2 py-1 hover:bg-panel">🔄</button>
        </div>
      </div>
      <QueryState q={q} loading={live ? "Calculating live scores…" : "Calculating projections for all fixtures…"}>
        {(o) => <Body o={o} auto={auto} />}
      </QueryState>
    </div>
  );
}

function Body({ o, auto }: { o: Overview; auto: boolean }) {
  const [index, setIndex] = useState(0);
  if (o.status === "no_fixtures") return <Notice kind="warning" text="No fixtures found for the current gameweek." />;
  return (
    <>
      {o.ffp && <Notice kind={o.ffp.kind} text={o.ffp.text} />}
      {o.status === "no_projections" ? (
        <>
          <Notice kind="warning" text="Rotowire projections unavailable." />
          {o.fixtures.map((f) => <div key={f} className="text-sm">{f}</div>)}
        </>
      ) : (
        <>
          <OverviewTable rows={o.rows ?? []} live={o.is_live} />
          {o.caption && <Caption><Md text={o.caption} /></Caption>}
          <hr className="border-border" />
          <SectionTitle>Detailed Match Analysis</SectionTitle>
          <label className="flex flex-col gap-1 text-sm">
            <span className="text-xs text-muted">Select a fixture to analyze:</span>
            <select value={index} onChange={(e) => setIndex(Number(e.target.value))}
              className="max-w-xl rounded-md border border-border bg-panel px-2 py-1.5">
              {o.fixtures.map((f, i) => <option key={f} value={i}>{f}</option>)}
            </select>
          </label>
          <DetailView index={index} auto={auto} />
        </>
      )}
    </>
  );
}

function OverviewTable({ rows, live }: { rows: Row[]; live: boolean }) {
  if (!rows.length) return <Notice kind="warning" text="Could not calculate projections for fixtures." />;
  const score = (r: Row, side: 1 | 2) => {
    const blended = side === 1 ? r.blended1 : r.blended2;
    if (!live) return <span className="text-[#ccc]">{blended.toFixed(1)}</span>;
    const liveV = (side === 1 ? r.live1 : r.live2) ?? 0;
    const diff = blended - (side === 1 ? r.orig1 : r.orig2);
    return (
      <div>
        <div className="text-xl font-bold text-[#e74c3c]">{liveV.toFixed(0)}</div>
        <div className="text-xs text-[#bbb]">→ {blended.toFixed(1)} proj</div>
        <div className="text-[10px] text-dim">orig: {(side === 1 ? r.orig1 : r.orig2).toFixed(1)}{" "}
          <span className={diff > 0 ? "text-accent-alt" : diff < 0 ? "text-bad" : ""}>({signed(diff)})</span></div>
      </div>
    );
  };
  const pct = (v: number, colour: string) => (
    <span className="inline-block min-w-14 rounded-md px-2 py-1 text-sm font-bold text-white" style={{ background: colour }}>{v.toFixed(0)}%</span>
  );
  return (
    <div className="overflow-hidden rounded-xl border border-border">
      <table className="w-full text-sm">
        <thead className="bg-gradient-to-br from-[#37003c] to-[#5a0050] text-xs uppercase tracking-wide text-white">
          <tr>{["Team", live ? "Live / Proj" : "Proj", "Win %", "", "Win %", live ? "Live / Proj" : "Proj", "Team"].map((h, i) => <th key={i} className="px-2 py-3">{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.team1} className="border-t border-border text-center hover:bg-panel/60">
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
  );
}

function DetailView({ index, auto }: { index: number; auto: boolean }) {
  const q = useQuery({
    queryKey: ["draftFixtures", "detail", index],
    queryFn: () => get<Detail>(`/api/draft/fixtures/detail/${index}`),
    refetchInterval: auto ? 60_000 : false,
  });
  if (q.isPending) return <Skeleton label="Analysing the fixture…" />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  const d = q.data;
  const [t1, t2] = d.teams;
  const p1 = Math.max(0, Math.min(100, Math.round(d.p_team1 * 1000) / 10));
  const p2 = Math.round((100 - p1) * 10) / 10;
  return (
    <div className="space-y-4">
      <SectionTitle>Win Probability</SectionTitle>
      <div>
        <div className="grid text-sm font-semibold" style={{ gridTemplateColumns: `${p1}% ${p2}%` }}>
          <div className="truncate text-center">{t1.display_name} {p1}%</div>
          <div className="truncate text-center">{p2}% {t2.display_name}</div>
        </div>
        <div className="grid h-9 overflow-hidden rounded-full" style={{ gridTemplateColumns: `${p1}% ${p2}%` }}>
          <div className="bg-[#2563eb]" /><div className="bg-[#dc2626]" />
        </div>
      </div>
      {d.subs.length > 0 && <Notice kind="info" text={"**Auto-subs:** " + d.subs.join(" | ")} />}

      <SectionTitle>Team Lineups</SectionTitle>
      <div className="grid grid-cols-2 gap-5">
        {[t1, t2].map((t) => <TeamColumn key={t.display_name} t={t} live={d.is_live} blended={d.use_blended} />)}
      </div>

      {(d.diffs[0].length > 0 || d.diffs[1].length > 0) && (
        <>
          <SectionTitle>Key Differentials</SectionTitle>
          <div className="grid grid-cols-2 gap-4">
            {([[t1, d.diffs[0]], [t2, d.diffs[1]]] as const).map(([side, diffs]) => (
              <div key={side.display_name} className="card">
                <div className="mb-2 font-semibold text-accent">{side.display_name}</div>
                {diffs.length ? diffs.map((p) => (
                  <div key={p.player} className="flex items-center justify-between border-b border-border/50 py-1.5 text-sm">
                    <span><span className="mr-2 rounded px-1.5 text-xs font-bold text-white" style={{ background: POS_COLOURS[p.position] ?? "#666" }}>{p.position}</span>
                      {p.player} <span className="text-xs text-dim">{p.epl_team} · {p.matchup}</span></span>
                    <span className="font-semibold">{p.points.toFixed(1)}</span>
                  </div>
                )) : <div className="text-sm text-dim">No unique players</div>}
              </div>
            ))}
          </div>
          <Caption>In Draft leagues all players are unique to one team. Showing top 5 differentials per side by projected points.</Caption>
        </>
      )}

      {d.h2h && (
        <>
          <SectionTitle>Head-to-Head History</SectionTitle>
          <div className="card">
            <div className="mb-3 grid grid-cols-3 text-center">
              {[[d.h2h.wins, `${t1.display_name} Wins`, "#28a745"], [d.h2h.draws, "Draws", "#6c757d"], [d.h2h.losses, `${t2.display_name} Wins`, "#dc3545"]].map(([n, label, c]) => (
                <div key={String(label)}><div className="text-4xl font-bold" style={{ color: String(c) }}>{n}</div>
                  <div className="text-xs uppercase text-muted">{label}</div></div>
              ))}
            </div>
            <div className="flex h-2 overflow-hidden rounded bg-[#e9ecef]">
              <div style={{ width: `${d.h2h.t1_pct}%`, background: "#28a745" }} />
              <div style={{ width: `${100 - d.h2h.t1_pct - d.h2h.t2_pct}%`, background: "#6c757d" }} />
              <div style={{ width: `${d.h2h.t2_pct}%`, background: "#dc3545" }} />
            </div>
          </div>
          {d.h2h.matches && (
            <details className="rounded-lg border border-border px-3 py-2 text-sm">
              <summary className="cursor-pointer">View Past Matchups</summary>
              <StyledTable table={d.h2h.matches} />
            </details>
          )}
        </>
      )}
    </div>
  );
}

function TeamColumn({ t, live, blended }: { t: Side; live: boolean; blended: boolean }) {
  const diff = t.score - t.pre_match;
  return (
    <div className="space-y-3">
      <div className="rounded-xl bg-gradient-to-br from-[#37003c] to-[#5a0050] p-4">
        <div className="text-sm text-white">{t.display_name}</div>
        {live && t.live != null ? (
          <>
            <div className="flex items-baseline gap-3">
              <span className="text-3xl font-bold text-accent">{t.live.toFixed(0)}</span>
              <span className="text-white/70">→ {t.score.toFixed(1)} proj</span>
            </div>
            <div className="text-xs text-white/60">Pre-match: {t.pre_match.toFixed(1)}{" "}
              <span style={{ color: diff > 0 ? "#00ff87" : diff < 0 ? "#ff6b6b" : undefined }}>({signed(diff)})</span></div>
          </>
        ) : (
          <>
            <div className="text-3xl font-bold text-accent">{t.score.toFixed(1)}</div>
            <div className="text-xs text-white/60">{blended ? "Projected Points (Rotowire + FFP)" : "Projected Points (Rotowire)"}</div>
          </>
        )}
      </div>
      {t.lineup.map((g) => (
        <div key={g.position}>
          <div className="mb-1 rounded px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wide text-white" style={{ background: g.color }}>{g.name}</div>
          {g.players.map((p) => <PlayerCard key={p.name} p={p} />)}
        </div>
      ))}
      {t.bench.length > 0 && (
        <div>
          <div className="mb-1 rounded bg-[#2a2a40] px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted">Bench</div>
          {t.bench.map((b) => (
            <div key={b.name} className={`mb-1 flex items-center justify-between rounded-md border-l-[3px] border-dashed bg-[#15152a] px-3 py-1.5 ${b.status === "played" ? "border-accent-alt" : "border-[#555]"} ${b.status === "dnp" ? "opacity-60" : ""}`}>
              <div className="w-14 text-[9px] font-bold uppercase text-dim">{b.label}</div>
              <div className="min-w-0 flex-1"><div className="truncate text-sm">{b.name}</div><div className="text-[10px] uppercase text-dim">{b.meta}</div></div>
              <div className="text-right">
                {b.status === "played" ? (<><div className="font-bold text-accent-alt">{(b.live_pts ?? 0).toFixed(0)}</div><div className="text-[10px] text-dim">proj: {b.display_pts.toFixed(1)}</div></>)
                  : b.status === "dnp" ? (<><div className="font-bold text-accent-alt">0</div><div className="text-[10px] text-dim">did not play</div></>)
                  : (<><div className="text-muted">{b.display_pts.toFixed(1)}</div>{b.status && <div className="text-[10px] text-dim">projected</div>}</>)}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

const BADGE: Record<string, [string, string]> = {
  played: ["Played", "bg-[#1a472a] text-[#7ee2a8]"], dnp: ["Did not play", "bg-[#4a2424] text-[#f0a0a0]"],
  live: ["In play", "bg-[#4a3d10] text-[#ffd666]"], upcoming: ["Upcoming", "bg-[#2a2a40] text-muted"],
};

function PlayerCard({ p }: { p: Card }) {
  const done = p.status === "played" || p.status === "dnp";
  const pts = p.status === "dnp" ? 0 : p.live_pts ?? 0;
  const diff = pts - p.display_pts;
  const badge = p.status ? BADGE[p.status] : undefined;
  return (
    <div className={`mb-1 flex items-center justify-between rounded-md border-l-[3px] bg-[#15152a] px-3 py-2 ${p.status === "played" ? "border-accent-alt" : "border-[#555]"} ${p.status === "dnp" ? "opacity-60" : ""}`}>
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm font-semibold">{p.name}
          {badge && <span className={`ml-2 rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${badge[1]}`}>{badge[0]}</span>}</div>
        <div className="text-[10px] uppercase text-dim">{p.team}</div>
        <div className="text-[10px] text-muted">{p.matchup}</div>
      </div>
      <div className="min-w-16 text-right">
        {done ? (
          <>
            <div className="text-lg font-bold text-accent-alt">{pts.toFixed(0)}</div>
            <div className={`text-[10px] ${diff > 0 ? "text-accent-alt" : diff < 0 ? "text-bad" : "text-dim"}`}>proj: {p.display_pts.toFixed(1)} ({signed(diff)})</div>
          </>
        ) : (
          <>
            <div className="text-base font-semibold text-[#ccc]">{p.display_pts.toFixed(1)}</div>
            {p.status && <div className="text-[10px] text-dim">projected</div>}
          </>
        )}
      </div>
    </div>
  );
}
