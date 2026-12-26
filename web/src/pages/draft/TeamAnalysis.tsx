/**
 * Draft Team Analysis -- any team in the league: season highlights, league
 * standing, this gameweek's projections, head-to-head, points by position,
 * the bench analysis, and a squad viewer for any past gameweek.
 * From draft/team_analysis_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Notice, QueryState, SectionTitle } from "../../components/ui";
import { BenchAnalysis, PointsByPosition, SeasonHighlights, Stat, type Highlights, type Positions } from "../../components/team";

interface Teams { teams: { name: string; id: number }[]; default: string | null; gameweek: number }
interface Page {
  team: string; id: number; gameweek: number;
  highlights: Highlights | null;
  standing: { rank: number; teams: number; wins: number; draws: number; losses: number; points_for: number; points_against: number; league_points: number } | null;
  projections: Table | null; ffp: { provenance: string | null; note: string | null } | null;
  h2h: { wins: number; draws: number; losses: number; points_for: number; points_against: number; table: Table } | null;
  positions: Positions | null;
}

function Composition({ team, max }: { team: string; max: number }) {
  const [gw, setGw] = useState<number | null>(null);
  const q = useQuery({ queryKey: ["team", "draft", "composition", team, gw], enabled: gw != null,
    queryFn: () => get<{ table: Table }>(`/api/team/draft/composition?team=${encodeURIComponent(team)}&gw=${gw}`) });
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-1">
        {Array.from({ length: max }, (_, i) => i + 1).map((g) => (
          <button key={g} onClick={() => setGw(g)} className={`min-w-9 rounded border px-2 py-1 text-sm ${g === gw ? "border-accent bg-accent/15 font-bold text-accent" : "border-border text-muted hover:text-text"}`}>{g}</button>
        ))}
      </div>
      {gw == null ? <Caption>Pick a gameweek to see who this team had.</Caption>
        : q.isPending ? <Caption>Loading…</Caption>
          : q.data ? <StyledTable table={q.data.table} opts={{ sortable: false }} /> : null}
    </div>
  );
}

function Body({ team, gameweek }: { team: string; gameweek: number }) {
  const q = useQuery({ queryKey: ["team", "draft", team], queryFn: () => get<Page>(`/api/team/draft/page?team=${encodeURIComponent(team)}`) });
  return (
    <QueryState q={q} loading={`Loading ${team}…`}>{(p) => (
      <div className="space-y-6">
        {p.standing && (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Stat label="League position" value={`${p.standing.rank} / ${p.standing.teams}`} />
            <Stat label="Record" value={`${p.standing.wins}W ${p.standing.draws}D ${p.standing.losses}L`} colour="#e0e0e0" />
            <Stat label="Points for / against" value={`${p.standing.points_for} / ${p.standing.points_against}`} colour="#e0e0e0" />
            <Stat label="League points" value={p.standing.league_points} />
          </div>
        )}

        <div className="space-y-2"><SectionTitle>Season highlights</SectionTitle><SeasonHighlights h={p.highlights} classic={false} /></div>

        <div className="space-y-2">
          <SectionTitle>Gameweek {p.gameweek} projections</SectionTitle>
          {!p.projections ? <Notice kind="info" text="Rotowire hasn't published a usable rankings table for this gameweek yet (common preseason). Check back nearer the deadline." /> : (
            <>
              <StyledTable table={p.projections} opts={{ positive: ["Proj Pts"], format: { "Proj Pts": (v) => v.toFixed(1), "If Starts": (v) => v.toFixed(1), "Start %": (v) => `${Math.round(v)}%` }, sortable: true, keyColumns: ["Matchup", "Proj Pts", "Start %"] }} />
              <Caption><b>Proj Pts</b> is expected points, start chance priced in; <b>If Starts</b> is what he scores if he plays. <b>Src</b> names the sources blended.{p.ffp?.note ? ` FFP: ${p.ffp.note}` : ""}</Caption>
            </>
          )}
        </div>

        <div className="space-y-2">
          <SectionTitle>Head-to-head</SectionTitle>
          {!p.h2h ? <Caption>No head-to-head results yet.</Caption> : (
            <>
              <div className="grid grid-cols-3 sm:grid-cols-5 gap-2">
                <Stat label="Wins" value={p.h2h.wins} />
                <Stat label="Draws" value={p.h2h.draws} colour="#9ca3af" />
                <Stat label="Losses" value={p.h2h.losses} colour="#f87171" />
                <Stat label="Points for" value={p.h2h.points_for} />
                <Stat label="Points against" value={p.h2h.points_against} colour="#f87171" />
              </div>
              <StyledTable table={p.h2h.table} opts={{ positive: ["+/-"] }} />
            </>
          )}
        </div>

        <div className="space-y-2"><SectionTitle>Points by position</SectionTitle><PointsByPosition p={p.positions} /></div>

        <div className="space-y-2"><SectionTitle>Bench analysis</SectionTitle>
          <BenchAnalysis url={`/api/team/draft/bench?team=${encodeURIComponent(team)}`} queryKey={["team", "draft", "bench", team]} /></div>

        <div className="space-y-2"><SectionTitle>Squad by gameweek</SectionTitle><Composition team={team} max={gameweek} /></div>
      </div>
    )}</QueryState>
  );
}

export default function DraftTeamAnalysis() {
  const q = useQuery({ queryKey: ["team", "draft", "teams"], queryFn: () => get<Teams>("/api/team/draft/teams") });
  const [team, setTeam] = useState<string | null>(null);
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">👥 Team Analysis</h1>
        <p className="text-sm text-muted">Any team in your league: how its season has gone, what it projects this week, and where it left points behind.</p>
      </div>
      <QueryState q={q} loading="Loading the league…">{(t) => {
        const current = team ?? t.default;
        if (!current) return <Notice kind="info" text="No teams found in this league." />;
        return (
          <>
            <div className="flex flex-wrap gap-1.5">
              {t.teams.map((x) => (
                <button key={x.id} onClick={() => setTeam(x.name)}
                  className={`rounded-full border px-3 py-1 text-sm ${x.name === current ? "border-accent bg-accent/15 font-semibold text-accent" : "border-border text-muted hover:text-text"}`}>{x.name}</button>
              ))}
            </div>
            <Body team={current} gameweek={t.gameweek} />
          </>
        );
      }}</QueryState>
    </div>
  );
}
