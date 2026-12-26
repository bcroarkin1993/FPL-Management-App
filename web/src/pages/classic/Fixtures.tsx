/**
 * Classic Fixture Projections -- an H2H league's fixtures with win probability
 * and both lineups, or a total-points league's projected table. From
 * classic/fixture_service, the module the legacy page renders from.
 */
import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import {
  Differentials, HeadToHead, Lineup, OverviewTable, ScoreCard, WinBar,
  type CaptainInfo, type Diff, type FxBench, type FxGroup, type FxRow, type H2HRecord, type Status,
} from "../../components/fixtures";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

type Msg = { kind: "info" | "warning" | "success" | "caption"; text: string };
interface Leagues { gameweek: number; is_live: boolean; leagues: { id: number; name: string }[] }
interface LeagueView {
  league_id: number; name: string; is_h2h: boolean; gameweek: number; status: string;
  is_live?: boolean; started?: boolean; provenance?: Msg[]; ffp?: Msg | null; projections_missing?: boolean;
  rows?: FxRow[]; caption?: string; fixtures?: string[]; default_index?: number;
  max_teams?: number; table?: Table; any_predicted?: boolean; mine?: string | null;
}
interface ClassicCard {
  name: string; team: string | null; matchup: string | null; is_captain: boolean; status: Status;
  live: number | null; proj: number; xi_out: string[];
}
interface Side {
  name: string; chip: string | null; predicted: boolean; score: number; pre_match: number; live: number | null;
  lineup: { position: string; name: string; color: string; players: ClassicCard[] }[]; bench: FxBench[];
}
interface Detail {
  is_live: boolean; p_team1: number; subs: string[]; teams: [Side, Side]; any_predicted: boolean;
  diffs: [Diff[], Diff[]]; captain_info: CaptainInfo | null; h2h: H2HRecord | null;
}

const groups = (s: Side): FxGroup[] => s.lineup.map((g) => ({
  ...g, players: g.players.map((p) => ({ ...p, captain: p.is_captain, xiOut: p.xi_out })),
}));

function Message({ m }: { m: Msg }) {
  return m.kind === "caption" ? <Caption><Md text={m.text} /></Caption>
    : <Notice kind={m.kind} text={m.text} />;
}

export default function ClassicFixtures() {
  const qc = useQueryClient();
  const [auto, setAuto] = useState(false);
  const lq = useQuery({ queryKey: ["classicFixtures", "leagues"], queryFn: () => get<Leagues>("/api/classic/fixtures/leagues") });
  const live = lq.data?.is_live ?? false;
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-3xl font-bold">{live ? "🔴 " : ""}Classic League Fixture Projections</h1>
        <div className="flex items-center gap-3 text-sm">
          {live && (
            <label className="flex items-center gap-1" title="Auto-refresh every 60s">
              <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Auto
            </label>
          )}
          <button title="Refresh data" onClick={() => qc.invalidateQueries({ queryKey: ["classicFixtures"] })}
            className="rounded-md border border-border px-2 py-1 hover:bg-panel">🔄</button>
        </div>
      </div>
      <QueryState q={lq} loading="Loading your leagues…">
        {(l) => l.leagues.length ? <Leagues l={l} auto={auto} /> : (
          <Notice kind="warning" text="No Classic leagues configured. Add leagues to FPL_CLASSIC_LEAGUE_IDS in your .env file." />
        )}
      </QueryState>
    </div>
  );
}

function Leagues({ l, auto }: { l: Leagues; auto: boolean }) {
  const [leagueId, setLeagueId] = useState(l.leagues[0]!.id);
  const [numTeams, setNumTeams] = useState(20);
  const q = useQuery({
    queryKey: ["classicFixtures", "league", leagueId, numTeams],
    queryFn: () => get<LeagueView>(`/api/classic/fixtures/${leagueId}?num_teams=${numTeams}`),
    refetchInterval: auto ? 60_000 : false,
  });
  return (
    <>
      <div className="flex flex-wrap items-end gap-6">
        <label className="flex flex-col gap-1 text-sm">
          <span className="text-xs text-muted">Select League</span>
          <select value={leagueId} onChange={(e) => setLeagueId(Number(e.target.value))}
            className="rounded-md border border-border bg-panel px-2 py-1.5">
            {l.leagues.map((o) => <option key={o.id} value={o.id}>{o.name} ({o.id})</option>)}
          </select>
        </label>
        {q.data && (
          <div className="flex gap-6 text-sm">
            <div><div className="text-xs text-muted">Format</div><div className="text-xl font-bold">{q.data.is_h2h ? "H2H" : "Classic"}</div></div>
            <div><div className="text-xs text-muted">Gameweek</div><div className="text-xl font-bold">{q.data.gameweek}</div></div>
          </div>
        )}
      </div>
      <QueryState q={q} loading="Loading league data…">
        {(v) => (
          <div className="space-y-4">
            <h2 className="text-xl font-semibold">{v.name}</h2>
            {v.is_h2h ? <H2H v={v} auto={auto} /> : <Leaderboard v={v} numTeams={numTeams} setNumTeams={setNumTeams} />}
          </div>
        )}
      </QueryState>
    </>
  );
}

function Preamble({ v }: { v: LeagueView }) {
  return (
    <>
      {v.started === false && (
        <Notice kind="info" text={`**Pre-deadline mode:** Gameweek ${v.gameweek} hasn't started yet. Showing predicted optimal lineups based on current squads.`} />
      )}
      {(v.provenance ?? []).map((m, i) => <Message key={i} m={m} />)}
      {v.ffp && <Message m={v.ffp} />}
    </>
  );
}

function H2H({ v, auto }: { v: LeagueView; auto: boolean }) {
  const [index, setIndex] = useState(v.default_index ?? 0);
  useEffect(() => setIndex(v.default_index ?? 0), [v.league_id, v.default_index]);
  const head = v.is_live ? `🔴 LIVE - Gameweek ${v.gameweek} H2H Fixtures` : `Gameweek ${v.gameweek} H2H Fixtures Overview`;
  if (v.status === "no_matches") return <><SectionTitle>{head}</SectionTitle><Notice kind="warning" text="No H2H fixtures found for this gameweek." /></>;
  if (v.status === "no_gw_matches") return <><SectionTitle>{head}</SectionTitle><Notice kind="info" text={`No fixtures scheduled for Gameweek ${v.gameweek}.`} /></>;
  if (v.status === "no_valid") return <><SectionTitle>{head}</SectionTitle><Notice kind="info" text="No valid H2H matchups found." /></>;
  return (
    <>
      <SectionTitle>{head}</SectionTitle>
      <Preamble v={v} />
      {v.projections_missing && <Notice kind="warning" text="Rotowire projections unavailable. Scores will show 0." />}
      {v.rows?.length ? <OverviewTable rows={v.rows} live={!!v.is_live} />
        : <Notice kind="warning" text="Could not calculate projections for fixtures." />}
      {v.caption && <Caption><Md text={v.caption} /></Caption>}
      <hr className="border-border" />
      <SectionTitle>Detailed Match Analysis</SectionTitle>
      <label className="flex flex-col gap-1 text-sm">
        <span className="text-xs text-muted">Select a fixture to analyze:</span>
        <select value={index} onChange={(e) => setIndex(Number(e.target.value))}
          className="max-w-xl rounded-md border border-border bg-panel px-2 py-1.5">
          {(v.fixtures ?? []).map((f, i) => <option key={i} value={i}>{f}</option>)}
        </select>
      </label>
      <DetailView leagueId={v.league_id} index={index} auto={auto} />
    </>
  );
}

function DetailView({ leagueId, index, auto }: { leagueId: number; index: number; auto: boolean }) {
  const q = useQuery({
    queryKey: ["classicFixtures", "detail", leagueId, index],
    queryFn: () => get<Detail>(`/api/classic/fixtures/${leagueId}/detail/${index}`),
    refetchInterval: auto ? 60_000 : false,
  });
  if (q.isPending) return <Skeleton label="Loading the two squads…" />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  const d = q.data;
  const [t1, t2] = d.teams;
  const names: [string, string] = [t1.name, t2.name];
  const title = (t: Side) => `${t.name}${t.chip ? ` (${t.chip.toUpperCase()})` : ""}${t.predicted ? " [Predicted]" : ""}`;
  return (
    <div className="space-y-4">
      <SectionTitle>Win Probability</SectionTitle>
      <WinBar name1={names[0]} name2={names[1]} p={d.p_team1} />
      {d.subs.length > 0 && <Notice kind="info" text={"**Auto-subs:** " + d.subs.join(" | ")} />}
      <SectionTitle>Team Lineups</SectionTitle>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {[t1, t2].map((t) => (
          <div key={t.name} className="space-y-3">
            <ScoreCard title={title(t)} isLive={d.is_live} live={t.live} score={t.score} preMatch={t.pre_match} label="Projected Points" />
            <Lineup groups={groups(t)} bench={t.bench} />
          </div>
        ))}
      </div>
      {d.any_predicted && (
        <Caption><Md text="**Note:** [Predicted] lineups show optimal starting XI based on current squad and projections. Actual lineups may differ. Captain is predicted as the highest projected scorer." /></Caption>
      )}
      <Differentials names={names} diffs={d.diffs} captain={d.captain_info} />
      {d.h2h && <HeadToHead h2h={d.h2h} names={names} />}
    </div>
  );
}

function Leaderboard({ v, numTeams, setNumTeams }: { v: LeagueView; numTeams: number; setNumTeams: (n: number) => void }) {
  const [draft, setDraft] = useState(numTeams);
  useEffect(() => setDraft(numTeams), [numTeams]);
  if (v.status === "no_standings") return <Notice kind="warning" text="No standings data available." />;
  const max = v.max_teams ?? 1;
  const movement = (s: unknown) => <span style={{ color: String(s).startsWith("↑") ? "#00c853" : String(s).startsWith("↓") ? "#ff5252" : "#9ca3af", fontWeight: 700 }}>{String(s)}</span>;
  return (
    <>
      <SectionTitle>{v.is_live ? `🔴 LIVE - Gameweek ${v.gameweek} Projected Standings` : `Gameweek ${v.gameweek} Projected Standings`}</SectionTitle>
      <label className="flex max-w-md flex-col text-sm" title="Limit the number of teams to reduce API calls and loading time.">
        <span className="text-xs text-muted">Number of teams to analyze: <span className="text-text">{Math.min(draft, max)}</span></span>
        <input type="range" min={1} max={max} value={Math.min(draft, max)} onChange={(e) => setDraft(Number(e.target.value))}
          onMouseUp={() => setNumTeams(draft)} onKeyUp={() => setNumTeams(draft)} onTouchEnd={() => setNumTeams(draft)} className="accent-[#ff4757]" />
      </label>
      <Preamble v={v} />
      {v.projections_missing && <Notice kind="warning" text="Rotowire projections unavailable. Projected GW points will show 0." />}
      {v.table && <StyledTable table={v.table} opts={{ left: ["Manager"], cell: { Movement: movement } }} />}
      {v.is_live && <Caption><Md text="🔴 **LIVE**: Live GW = actual points so far. Blended GW = live + projected for remaining players. Orig Proj = pre-match projection." /></Caption>}
      <Caption>↑ N = projected to move up N positions · ↓ N = projected to move down · → 0 = no change · Chip = active chip for this gameweek (BBOOST, 3XC, …)</Caption>
      {v.any_predicted && <Caption><Md text="**Note:** Lineups are predicted based on optimal starting XI using current squads and projections. Actual lineups may differ. Captain is predicted based on highest projected scorer." /></Caption>}
      {v.mine && <Notice kind="info" text={v.mine} />}
    </>
  );
}
