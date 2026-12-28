/**
 * Classic Team Analysis -- your team: the season against the average
 * manager, any gameweek's squad (with this week's projections), highlights,
 * points by position, the bench analysis, chips and your career history.
 * From classic/team_analysis_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import type { Data } from "plotly.js";
import StyledTable from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Notice, QueryState, SectionTitle, Segmented } from "../../components/ui";
import { BenchAnalysis, PointsByPosition, SeasonHighlights, Stat, type Highlights, type Positions } from "../../components/team";

interface TrendRow { GW: number; "Your Points": number; "Average Points": number; "Your Total": number; "Average Total": number; "Overall Rank": number | null; Value: number; Bank: number }
interface Page {
  header: { team: string; manager: string; overall_rank: number | null; total_points: number | null };
  season_history: { series: { season: string; points: number; rank: number }[]; table: Table } | null;
  gameweeks: number[]; gameweek: number | null; current?: number; latest?: number;
  chips: { name: string; gw: number }[];
  squad?: { summary: { chip: string | null; chip_name: string; points: number | null; rank: number | null; value: number | null; bank: number | null };
    projected: boolean; xi: Table; bench: Table; xi_proj: number | null; bench_proj: number | null } | null;
  trends?: { vs_average: number; vs_average_total: number; best: { gw: number; points: number } | null; transfers: number; hits: number; rank_change: number | null; rows: TrendRow[] } | null;
  highlights?: Highlights | null; positions?: Positions | null;
}

const money = (v: number | null | undefined) => (v == null ? "—" : `£${(v / 10).toFixed(1)}m`);
const big = (v: number | null | undefined) => (v == null ? "—" : v.toLocaleString());
const fmt = { "Proj Pts": (v: number) => v.toFixed(1), "If Starts": (v: number) => v.toFixed(1), "Start %": (v: number) => `${Math.round(v)}%` };

const TREND_VIEWS = ["Points per GW", "Season total", "Overall rank", "Value"] as const;

function Trends({ t }: { t: NonNullable<Page["trends"]> }) {
  const [view, setView] = useState<(typeof TREND_VIEWS)[number]>("Points per GW");
  const gw = t.rows.map((r) => r.GW);
  const line = (y: number[], name: string, colour: string, dash?: "dot"): Data =>
    ({ type: "scatter", mode: "lines+markers", x: gw, y, name, line: { color: colour, width: 2, dash } });
  const data: Data[] = view === "Points per GW" ? [line(t.rows.map((r) => r["Your Points"]), "You", "#00ff87"), line(t.rows.map((r) => r["Average Points"]), "Average manager", "#9ca3af", "dot")]
    : view === "Season total" ? [line(t.rows.map((r) => r["Your Total"]), "You", "#00ff87"), line(t.rows.map((r) => r["Average Total"]), "Average manager", "#9ca3af", "dot")]
      : view === "Overall rank" ? [line(t.rows.map((r) => r["Overall Rank"] ?? NaN), "Overall rank", "#00ff87")]
        : [line(t.rows.map((r) => r.Value), "Squad value", "#00ff87"), { ...line(t.rows.map((r) => r.Bank), "Bank", "#6CABDD", "dot"), yaxis: "y2" } as Data];
  const rc = t.rank_change;
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
        <Stat label="Vs average manager" value={`${t.vs_average_total >= 0 ? "+" : ""}${Math.round(t.vs_average_total)}`} colour={t.vs_average_total >= 0 ? "#00ff87" : "#f87171"} sub="points over the season" />
        <Stat label="Best gameweek" value={t.best ? `GW${t.best.gw}` : "—"} sub={t.best ? `${t.best.points} pts` : ""} />
        <Stat label="Transfers" value={t.transfers} colour="#e0e0e0" />
        <Stat label="Hits taken" value={t.hits > 0 ? `-${t.hits}` : "0"} colour={t.hits > 0 ? "#f87171" : "#00ff87"} sub="points" />
        <Stat label="Overall rank change" value={rc == null ? "—" : rc > 0 ? `▲ ${rc.toLocaleString()}` : rc < 0 ? `▼ ${Math.abs(rc).toLocaleString()}` : "0"} colour={rc == null || rc === 0 ? "#9ca3af" : rc > 0 ? "#00ff87" : "#f87171"} sub="since GW1" />
      </div>
      <Segmented options={TREND_VIEWS} value={view} onChange={setView} />
      <Chart height={320} modebar={false} data={data} layout={{
        margin: { t: 10, b: 40, l: 70, r: view === "Value" ? 60 : 10 }, hovermode: "x unified", legend: { orientation: "h", y: 1.1, x: 0 },
        xaxis: { title: { text: "Gameweek" }, dtick: 1 },
        yaxis: { title: { text: view === "Overall rank" ? "Rank (lower is better)" : view === "Value" ? "Squad value £m" : "Points" }, autorange: view === "Overall rank" ? "reversed" : true, automargin: true },
        ...(view === "Value" ? { yaxis2: { title: { text: "Bank £m" }, overlaying: "y", side: "right", showgrid: false, rangemode: "tozero" } } : {}),
      }} />
    </div>
  );
}

export default function ClassicTeamAnalysis() {
  const [gw, setGw] = useState<number | null>(null);
  const q = useQuery({ queryKey: ["team", "classic", gw], queryFn: () => get<Page>(`/api/team/classic/page${gw ? `?gw=${gw}` : ""}`), placeholderData: (prev) => prev });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <QueryState q={q} loading="Loading your team…">{(p) => {
        const h = p.header;
        const s = p.squad;
        const projKeys = s?.projected ? ["Proj Pts", "Start %"] : [];
        return (
          <div className="space-y-6">
            <div className="grid gap-2 sm:grid-cols-[minmax(0,2fr)_1fr_1fr]">
              <div className="rounded-lg border border-border bg-gradient-to-br from-[#37003c] to-[#5a0060] px-4 py-3">
                <div className="text-2xl font-extrabold text-accent">{h.team}</div>
                <div className="text-sm text-white/80">Manager: {h.manager}</div>
              </div>
              <Stat label="Overall rank" value={big(h.overall_rank)} colour="#e0e0e0" />
              <Stat label="Total points" value={big(h.total_points)} />
            </div>

            {p.gameweek == null ? <Notice kind="info" text="No gameweek data yet this season — check back once Gameweek 1 has been played." /> : (
              <>
                <div className="space-y-2">
                  <SectionTitle>Gameweek</SectionTitle>
                  <div className="flex flex-wrap gap-1">
                    {[...p.gameweeks].sort((a, b) => a - b).map((g) => (
                      <button key={g} onClick={() => setGw(g)} className={`min-w-9 rounded border px-2 py-1 text-sm ${g === p.gameweek ? "border-accent bg-accent/15 font-bold text-accent" : "border-border text-muted hover:text-text"}`}>{g}</button>
                    ))}
                  </div>
                  {s && (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                      <Stat label={`GW${p.gameweek} points`} value={s.summary.points ?? "—"} />
                      <Stat label="GW rank" value={big(s.summary.rank)} colour="#e0e0e0" />
                      <Stat label="Squad value" value={money(s.summary.value)} colour="#e0e0e0" />
                      <Stat label="Bank" value={money(s.summary.bank)} />
                      <Stat label="Chip" value={s.summary.chip ? s.summary.chip_name : "None"} colour={s.summary.chip ? "#f39c12" : "#9ca3af"} />
                    </div>
                  )}
                  {/* The service adds the projection columns only for the current
                      gameweek, once Rotowire has published (team_analysis_service.squad);
                      a past gameweek shows what each scored. Name them as key columns
                      only when they exist, or the phone view drops them silently. */}
                  {!s ? <Notice kind="warning" text={`Could not load the squad for GW${p.gameweek}.`} /> : (
                    <div className="space-y-4">
                      <div>
                        <div className="mb-1 text-sm font-semibold">Starting XI{s.xi_proj ? <span className="ml-2 font-normal text-muted">projected {s.xi_proj.toFixed(1)}</span> : null}</div>
                        <StyledTable table={s.xi} opts={{ positive: ["GW Pts", "Proj Pts"], format: fmt, sortable: false, keyColumns: ["Position", "GW Pts", ...projKeys] }} />
                      </div>
                      <div>
                        <div className="mb-1 text-sm font-semibold">Bench{s.bench_proj ? <span className="ml-2 font-normal text-muted">projected {s.bench_proj.toFixed(1)}</span> : null}</div>
                        <StyledTable table={s.bench} opts={{ format: fmt, sortable: false, keyColumns: ["Priority", "GW Pts", ...projKeys] }} />
                      </div>
                    </div>
                  )}
                  <Caption>{s?.projected
                    ? <><b>GW Pts</b> is what each scored this gameweek so far (the captain's doubled). <b>Proj Pts</b> is expected points for GW{p.current}, start chance priced in; <b>If Starts</b> is what he scores if he plays.</>
                    : <><b>GW Pts</b> is what each player scored in GW{p.gameweek} (the captain's doubled). Projections are shown for the current gameweek, GW{p.current}.</>}</Caption>
                </div>

                {p.trends && <div className="space-y-2"><SectionTitle>Your season</SectionTitle><Trends t={p.trends} /></div>}

                <div className="space-y-2"><SectionTitle>Season highlights</SectionTitle><SeasonHighlights h={p.highlights ?? null} classic /></div>
                <div className="space-y-2"><SectionTitle>Points by position</SectionTitle><PointsByPosition p={p.positions ?? null} /></div>
                <div className="space-y-2"><SectionTitle>Bench analysis</SectionTitle>
                  <BenchAnalysis url="/api/team/classic/bench" queryKey={["team", "classic", "bench"]} /></div>
                <div className="space-y-2">
                  <SectionTitle>Chips used</SectionTitle>
                  {p.chips.length === 0 ? <Caption>No chips used yet this season.</Caption> : (
                    <div className="flex flex-wrap gap-2">{p.chips.map((c, i) => <span key={i} className="rounded-full border border-[#f39c12]/60 px-3 py-1 text-sm"><b>{c.name}</b> <span className="text-muted">GW{c.gw}</span></span>)}</div>
                  )}
                </div>
              </>
            )}

            {p.season_history && (
              <div className="space-y-2">
                <SectionTitle>Career</SectionTitle>
                <div className="grid gap-4 lg:grid-cols-2">
                  <Chart height={280} modebar={false} data={[{ type: "scatter", mode: "lines+markers", x: p.season_history.series.map((s) => s.season), y: p.season_history.series.map((s) => s.rank), line: { color: "#00ff87", width: 2 }, hovertemplate: "%{x}: rank %{y:,}<extra></extra>" }]}
                    layout={{ title: { text: "Overall rank by season" }, margin: { t: 40, b: 40, l: 80, r: 10 }, yaxis: { autorange: "reversed", automargin: true } }} />
                  <Chart height={280} modebar={false} data={[{ type: "scatter", mode: "lines+markers", x: p.season_history.series.map((s) => s.season), y: p.season_history.series.map((s) => s.points), line: { color: "#6CABDD", width: 2 }, hovertemplate: "%{x}: %{y} pts<extra></extra>" }]}
                    layout={{ title: { text: "Total points by season" }, margin: { t: 40, b: 40, l: 60, r: 10 } }} />
                </div>
                <StyledTable table={p.season_history.table} opts={{ sortable: false }} />
                <Caption>League placements are entered by hand on League Setup: FPL's API has no record of private mini-leagues.</Caption>
              </div>
            )}
          </div>
        );
      }}</QueryState>
    </div>
  );
}
