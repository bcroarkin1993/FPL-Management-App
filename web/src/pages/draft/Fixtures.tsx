/**
 * Draft Fixture Projections -- every fixture's projected (or live) score and
 * win probability, then one fixture in detail. All of it comes from
 * fixture_service, the module the legacy page renders from, so the overview
 * and the detail come from one analysis and cannot disagree about a score.
 */
import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { get } from "../../lib/api";
import {
  Differentials, HeadToHead, Lineup, OverviewTable, ScoreCard, WinBar,
  type Diff, type FxBench, type FxGroup, type FxRow, type H2HRecord, type Status,
} from "../../components/fixtures";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

interface Card { name: string; team: string | null; matchup: string | null; display_pts: number; status: Status; live_pts: number | null }
interface BenchCard { label: string; name: string; meta: string; display_pts: number; status: Status; live_pts: number | null }
interface Side {
  display_name: string; score: number; live: number | null; pre_match: number;
  lineup: { position: string; name: string; color: string; players: Card[] }[]; bench: BenchCard[];
}
interface Detail {
  fixture: string; is_live: boolean; p_team1: number; use_blended: boolean; subs: string[];
  teams: [Side, Side]; diffs: [Diff[], Diff[]]; h2h: H2HRecord | null;
}
interface Overview {
  status: "ok" | "no_fixtures" | "no_projections"; gameweek: number; is_live: boolean; fixtures: string[];
  ffp: { kind: "info" | "warning"; text: string } | null; rows?: FxRow[]; caption?: string;
}

const groups = (s: Side): FxGroup[] => s.lineup.map((g) => ({
  ...g, players: g.players.map((p) => ({ ...p, proj: p.display_pts, live: p.live_pts })),
}));
const bench = (s: Side): FxBench[] => s.bench.map((b) => ({ ...b, proj: b.display_pts, live: b.live_pts }));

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
          {o.rows?.length ? <OverviewTable rows={o.rows} live={o.is_live} />
            : <Notice kind="warning" text="Could not calculate projections for fixtures." />}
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
  const names: [string, string] = [t1.display_name, t2.display_name];
  return (
    <div className="space-y-4">
      <SectionTitle>Win Probability</SectionTitle>
      <WinBar name1={names[0]} name2={names[1]} p={d.p_team1} />
      {d.subs.length > 0 && <Notice kind="info" text={"**Auto-subs:** " + d.subs.join(" | ")} />}
      <SectionTitle>Team Lineups</SectionTitle>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {[t1, t2].map((t) => (
          <div key={t.display_name} className="space-y-3">
            <ScoreCard title={t.display_name} isLive={d.is_live} live={t.live} score={t.score} preMatch={t.pre_match}
              label={d.use_blended ? "Projected Points (Rotowire + FFP)" : "Projected Points (Rotowire)"} />
            <Lineup groups={groups(t)} bench={bench(t)} />
          </div>
        ))}
      </div>
      <Differentials names={names} diffs={d.diffs}
        caption="In Draft leagues all players are unique to one team. Showing top 5 differentials per side by projected points." />
      {d.h2h && <HeadToHead h2h={d.h2h} names={names} />}
    </div>
  );
}
