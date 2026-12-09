/**
 * Draft League Analysis -- the league as a whole: head-to-head, scoring,
 * trends, strength of schedule, records, points by position, bench and power
 * rankings. Each tab renders only when opened, and the slow ones fetch their
 * own data. From draft/league_analysis_service, which the legacy page reads.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Notice, QueryState, Segmented } from "../../components/ui";
import { POS_COLOUR, Stat } from "../../components/team";
import { H2HGridView, LeagueBench, Lazy, PointsByPosition, ScoreBoxes, TeamLines, type H2HGrid, type Positions, type Score, type Series } from "../../components/league";

interface Rec { highest_score: { team: string; points: number; gameweek: number; opponent: string }; lowest_score: { team: string; points: number; gameweek: number; opponent: string };
  biggest_win: { winner: string; loser: string; score: string; margin: number; gameweek: number }; closest_match: { team1: string; team2: string; score: string; margin: number; gameweek: number };
  highest_aggregate: { team1: string; team2: string; score: string; total: number; gameweek: number }; lowest_aggregate: { team1: string; team2: string; score: string; total: number; gameweek: number };
  most_entertaining: { team: string; combined: number; games: number }; least_entertaining: { team: string; combined: number; games: number } }
interface Page { name: string; through: number; played: boolean;
  h2h?: H2HGrid; stats?: Table | null; scatter?: { Team: string; Total_Pts: number; Pts_Against: number; Avg_Pts: number; Avg_Against: number }[];
  scores?: Record<string, Score[]>; rank?: Series[]; cumulative?: Series[]; sos?: Table | null; records?: Rec | Record<string, never>; streaks?: Table | null }

const TABS = ["Head-to-head", "Scoring", "Trends", "Schedule", "Records", "By position", "Bench", "💪 Power rankings"] as const;

function RecordCard({ title, value, who, detail, colour = "#00ff87" }: { title: string; value: string; who: string; detail: string; colour?: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel p-4">
      <div className="text-[11px] uppercase tracking-wide text-muted">{title}</div>
      <div className="text-2xl font-extrabold" style={{ color: colour }}>{value}</div>
      <div className="text-sm font-semibold">{who}</div>
      <div className="text-xs text-muted">{detail}</div>
    </div>
  );
}

function PowerRankings() {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <Lazy<{ blend: string; mine: string | null; table: Table | null; ranks: Record<string, unknown>[]; squads: Record<string, Table> }>
      url="/api/league/draft/power" queryKey={["league", "draft", "power"]} label="Scoring every roster in the league…">
      {(p) => !p.table ? <Notice kind="info" text="No power rankings yet: they need drafted rosters." /> : (
        <div className="space-y-3">
          <Caption>Roster strength on a 0–100 scale: each player is a percentile against every FPL player at his position, and a team's score is the mean of its fifteen. Currently weighting <b>{p.blend}</b>. Click a team for its squad.</Caption>
          <StyledTable table={p.table} opts={{ positive: ["Score", "GK", "DEF", "MID", "FWD"], negative: ["Inj. Cost"], format: { Score: (v) => v.toFixed(0), GK: (v) => v.toFixed(0), DEF: (v) => v.toFixed(0), MID: (v) => v.toFixed(0), FWD: (v) => v.toFixed(0), "Inj. Cost": (v) => v.toFixed(1) },
            cell: { Team: (v) => <button onClick={() => setOpen(open === v ? null : String(v))} className={`text-left hover:underline ${v === p.mine ? "font-bold text-accent" : ""}`}>{String(v)}{open === v ? " ▾" : " ▸"}</button> } }} />
          {open && p.squads[open] && (
            <div className="rounded-lg border border-border p-3">
              <div className="mb-2 font-semibold">{open}</div>
              <StyledTable table={p.squads[open]!} opts={{ positive: ["Strength"], sortable: false, format: { Strength: (v) => v.toFixed(0), "Pts/Start": (v) => v.toFixed(1), Form: (v) => v.toFixed(1) },
                cell: { Pos: (v) => <span className="inline-block w-10 rounded px-1 text-center text-[11px] font-bold text-white" style={{ background: POS_COLOUR[String(v)] }}>{String(v)}</span> } }} />
              <Caption>By position, strongest first within each.</Caption>
            </div>
          )}
          <Caption><b>Inj. Cost</b> is the gap between a team's score with everyone fit and its actual score; an injury costs more the more of the remaining season it takes.</Caption>
        </div>
      )}
    </Lazy>
  );
}

function Body({ p }: { p: Page }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Head-to-head");
  const [trend, setTrend] = useState<"Weekly rank" | "Cumulative points">("Weekly rank");
  const r = p.records as Rec | undefined;
  return (
    <div className="space-y-4">
      <Segmented options={TABS} value={tab} onChange={setTab} />
      {tab === "Head-to-head" && <H2HGridView g={p.h2h!} />}
      {tab === "Scoring" && p.stats && (
        <div className="space-y-4">
          <StyledTable table={p.stats} opts={{ positive: ["Total", "Avg", "Consistency"], format: { Avg: (v) => v.toFixed(1), "Std Dev": (v) => v.toFixed(1), Consistency: (v) => v.toFixed(2) } }} />
          <Caption><b>Consistency</b> is the average score divided by its spread (plus one): higher means good scores, week after week.</Caption>
          <div className="grid gap-4 xl:grid-cols-2">
            <ScoreBoxes scores={p.scores ?? {}} />
            <Chart height={420} modebar={false} data={[{ type: "scatter", mode: "text+markers", x: p.scatter!.map((s) => s.Total_Pts), y: p.scatter!.map((s) => s.Pts_Against), text: p.scatter!.map((s) => s.Team), textposition: "top center", textfont: { size: 10 }, marker: { size: 11, color: "#00ff87" },
              customdata: p.scatter!.map((s) => [s.Avg_Pts, s.Avg_Against, s.Avg_Pts + s.Avg_Against]),
              hovertemplate: "<b>%{text}</b><br>Scored %{x:,} (%{customdata[0]:.1f}/GW)<br>Conceded %{y:,} (%{customdata[1]:.1f}/GW)<br>Combined %{customdata[2]:.1f} per match<extra></extra>" }]}
              layout={{ title: { text: "Points For vs. Against" }, hovermode: "closest", xaxis: { title: { text: "Points for" } }, yaxis: { title: { text: "Points against" } }, margin: { t: 60, l: 60, r: 20, b: 50 },
                shapes: [{ type: "line", xref: "x", yref: "paper", x0: avg(p.scatter!.map((s) => s.Total_Pts)), x1: avg(p.scatter!.map((s) => s.Total_Pts)), y0: 0, y1: 1, line: { dash: "dash", color: "#666" } },
                  { type: "line", xref: "paper", yref: "y", y0: avg(p.scatter!.map((s) => s.Pts_Against)), y1: avg(p.scatter!.map((s) => s.Pts_Against)), x0: 0, x1: 1, line: { dash: "dash", color: "#666" } }] }} />
          </div>
          <Caption>Right of the dashed line scores above average; below the other has conceded less. Bottom-right is strong and lucky, top-left weak and unlucky.</Caption>
        </div>
      )}
      {tab === "Trends" && (
        <div className="space-y-2">
          <Segmented options={["Weekly rank", "Cumulative points"] as const} value={trend} onChange={setTrend} />
          {trend === "Weekly rank"
            ? <TeamLines series={p.rank ?? []} title="Weekly Rank (3-GW Rolling Average)" yTitle="Rank (1 = top scorer)" reversed label={false}
                hover={(t) => `<b>${t}</b><br>GW%{x}: #%{customdata} that week<br>3-GW average %{y:.1f}<extra></extra>`} />
            : <TeamLines series={p.cumulative ?? []} title="Cumulative Points" yTitle="Points" label={false}
                hover={(t) => `<b>${t}</b><br>GW%{x}: %{y:,} total (+%{customdata} that week)<extra></extra>`} />}
          <Caption>{trend === "Weekly rank" ? "Where each team ranked among the league's scores that week, smoothed over three gameweeks so the trend reads through the noise." : "Total points scored so far, whatever the results."}</Caption>
        </div>
      )}
      {tab === "Schedule" && (p.sos ? (
        <div className="space-y-2">
          <StyledTable table={p.sos} opts={{ negative: ["Delta"], format: { "Opp Season Avg": (v) => v.toFixed(1), "Opp Avg vs Team": (v) => v.toFixed(1), Delta: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}` } }} />
          <Caption><b>SOS Rank</b> 1 faced the strongest opponents (by their season average). <b>Delta</b> is how much more those opponents scored against this team than they usually do: positive is unlucky.</Caption>
        </div>) : <Caption>Not enough data.</Caption>)}
      {tab === "Records" && (
        <div className="space-y-4">
          {r && "highest_score" in r && (
            <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
              <RecordCard title="Highest score" value={`${r.highest_score.points} pts`} who={r.highest_score.team} detail={`GW${r.highest_score.gameweek} vs ${r.highest_score.opponent}`} />
              <RecordCard title="Lowest score" value={`${r.lowest_score.points} pts`} who={r.lowest_score.team} detail={`GW${r.lowest_score.gameweek} vs ${r.lowest_score.opponent}`} colour="#f87171" />
              <RecordCard title="Biggest win" value={r.biggest_win.score} who={r.biggest_win.winner} detail={`GW${r.biggest_win.gameweek}, +${r.biggest_win.margin} vs ${r.biggest_win.loser}`} />
              <RecordCard title="Closest match" value={r.closest_match.score} who={`${r.closest_match.team1} v ${r.closest_match.team2}`} detail={`GW${r.closest_match.gameweek}, ${r.closest_match.margin}-point margin`} colour="#facc15" />
            </div>
          )}
          {r && "highest_aggregate" in r && (
            <>
              <div className="text-sm font-semibold text-muted">Most and least entertaining</div>
              <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
                <RecordCard title="Highest-scoring match" value={`${r.highest_aggregate.total} pts`} who={`${r.highest_aggregate.team1} v ${r.highest_aggregate.team2}`} detail={`GW${r.highest_aggregate.gameweek}, ${r.highest_aggregate.score}`} colour="#c084fc" />
                <RecordCard title="Lowest-scoring match" value={`${r.lowest_aggregate.total} pts`} who={`${r.lowest_aggregate.team1} v ${r.lowest_aggregate.team2}`} detail={`GW${r.lowest_aggregate.gameweek}, ${r.lowest_aggregate.score}`} colour="#9ca3af" />
                <RecordCard title="Most entertaining team" value={`${r.most_entertaining.combined} pts`} who={r.most_entertaining.team} detail={`both sides' points per match, over ${r.most_entertaining.games}`} colour="#c084fc" />
                <RecordCard title="Least entertaining team" value={`${r.least_entertaining.combined} pts`} who={r.least_entertaining.team} detail={`both sides' points per match, over ${r.least_entertaining.games}`} colour="#9ca3af" />
              </div>
            </>
          )}
          {p.streaks && <StyledTable table={p.streaks} opts={{ positive: ["Best Win Run", "Best Unbeaten Run"], negative: ["Worst Loss Run"] }} />}
        </div>
      )}
      {tab === "By position" && <Lazy<{ positions: Positions | null }> url="/api/league/draft/positions" queryKey={["league", "draft", "positions"]} label="Adding up every roster's points…">{(d) => <PointsByPosition p={d.positions} />}</Lazy>}
      {tab === "Bench" && <Lazy<{ bench: never[] }> url="/api/league/draft/bench" queryKey={["league", "draft", "bench"]} label="Replaying every team's bench…">{(d) => <LeagueBench rows={d.bench} />}</Lazy>}
      {tab === "💪 Power rankings" && <PowerRankings />}
    </div>
  );
}

const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);

export default function DraftLeagueAnalysis() {
  const q = useQuery({ queryKey: ["league", "draft", "page"], queryFn: () => get<Page>("/api/league/draft/page") });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <QueryState q={q} loading="Loading the league…">{(p) => (
        <>
          <div>
            <h1 className="text-3xl font-bold">🏆 {p.name}</h1>
            <p className="text-sm text-muted">League analysis{p.played ? ` through Gameweek ${p.through}` : ""}.</p>
          </div>
          {p.played ? <Body p={p} /> : (
            <div className="space-y-3">
              <Notice kind="info" text="No matches played yet, so head-to-head, scoring and the bench have nothing to show. Power rankings only need drafted rosters." />
              <PowerRankings />
            </div>
          )}
        </>
      )}</QueryState>
    </div>
  );
}

export { Stat };
