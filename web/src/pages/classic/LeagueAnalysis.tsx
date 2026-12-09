/**
 * Classic League Analysis -- a mini-league as a whole: chips, rank movement,
 * the gap to the leader, team values, scoring, points by position, bench,
 * and the Rival Tracker (who owns what). Each tab renders only when opened,
 * and the slow ones fetch their own data. From classic/league_analysis_service.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Notice, QueryState, Segmented } from "../../components/ui";
import { Stat } from "../../components/team";
import { LeagueBench, Lazy, PointsByPosition, ScoreBoxes, TeamLines, type Positions, type Score, type Series } from "../../components/league";

interface Leagues { leagues: { id: number; name: string }[] }
interface Page { name: string; total_teams: number; analysed: number; limit: { min: number; max: number } | null; gameweek: number;
  chips: Table; chip_events: { Team: string; Chip: string; Gameweek: number }[];
  movers: { Team: string; Start_Rank: number; Current_Rank: number; Rank_Change: number }[]; rank: Series[];
  standings: Table | null; behind: Series[]; values: Table; performance: Table; scores: Record<string, Score[]> }
interface Rivals { available: boolean; n_squads: number; have_mine?: boolean; template?: number | null; stale?: number; stale_gw?: number | null; max_own?: number;
  n_differentials?: number; top_gap?: { name: string; eo: number } | null; best_differential?: { name: string; proj: number; own: number } | null;
  differentials?: Table; gaps?: Table; ownership?: Table; proj_max?: number | null; totals?: { Manager: string; Proj_Total: number; Gap_To_You: number | null; Mine: boolean }[] | null }

const TABS = ["Chips", "Rank movement", "Gap to leader", "Team values", "Scoring", "By position", "Bench", "🎯 Rival Tracker"] as const;
const CHIP_COLOUR: Record<string, string> = { Wildcard: "#e74c3c", "Free Hit": "#3498db", "Bench Boost": "#2ecc71", "Triple Captain": "#9b59b6" };

function RivalTracker({ q }: { q: string }) {
  const [go, setGo] = useState(false);
  if (!go) return (
    <div className="space-y-2">
      <Caption>Who in your league owns what: your differentials, the template you're missing, effective ownership and every rival's projected total. Resolving every squad takes a few seconds.</Caption>
      <button onClick={() => setGo(true)} className="rounded-md bg-[#ff4757] px-3 py-1.5 text-sm font-semibold text-white">Load rival squads</button>
    </div>
  );
  return (
    <Lazy<Rivals> url={`/api/league/classic/rivals?${q}`} queryKey={["league", "classic", "rivals", q]} label="Resolving every squad in the league…">{(r) => {
      if (!r.available) return <Notice kind="warning" text="Could not resolve any squads for this league." />;
      const fmt = { "Own %": (v: number) => `${Math.round(v)}%`, "EO %": (v: number) => `${Math.round(v)}%`, Proj: (v: number) => v.toFixed(1), "Next 3": (v: number) => v.toFixed(1) };
      const range = r.proj_max ? { Proj: [0, r.proj_max] as [number, number] } : undefined;
      const noYours = (t: Table) => ({ columns: t.columns.filter((c) => c !== "Yours"), rows: t.rows });
      return (
        <div className="space-y-4">
          <Caption>Ownership across the {r.n_squads} squads analysed, not global ownership: a haul from a player most of your league owns moves you nowhere.</Caption>
          {!!r.stale && <Notice kind="warning" text={`${r.stale} of ${r.n_squads} squads are last deadline's${r.stale_gw ? ` (GW${r.stale_gw})` : ""}: FPL doesn't publish a rival's transfers or captain until the deadline passes.`} />}
          <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
            <Stat label="Your squad's EO" value={r.template != null ? `${Math.round(r.template)}%` : "—"} colour="#60a5fa" sub={r.template != null ? "mean effective ownership" : "your team isn't in this league"} />
            <Stat label="Differentials" value={r.have_mine ? r.n_differentials! : "—"} sub={`owned by ≤${r.max_own ?? 0}% of the league`} />
            <Stat label="Biggest exposure" value={r.top_gap?.name ?? "—"} colour="#ff6b6b" sub={r.top_gap ? `${Math.round(r.top_gap.eo)}% EO, you don't own him` : "no big gaps"} />
            <Stat label="Best differential" value={r.best_differential?.name ?? "—"} sub={r.best_differential ? `${r.best_differential.proj.toFixed(1)} proj, ${Math.round(r.best_differential.own)}% owned` : ""} />
          </div>
          {r.have_mine ? (
            <div className="grid gap-4 xl:grid-cols-2">
              <div><div className="mb-1 font-semibold">Your differentials</div><Caption>Yours, and most of the league's isn't. This is where you gain.</Caption>
                <StyledTable table={noYours(r.differentials!)} opts={{ positive: ["Proj"], range, format: fmt }} /></div>
              <div><div className="mb-1 font-semibold">Template you're missing</div><Caption>The league owns them heavily; you don't. This is where you lose.</Caption>
                <StyledTable table={noYours(r.gaps!)} opts={{ positive: ["Proj"], range, format: fmt }} /></div>
            </div>
          ) : <Notice kind="info" text="Set your Classic team on League Setup (or raise the team limit so it's included) to see your differentials." />}
          <div><div className="mb-1 font-semibold">League ownership</div>
            <StyledTable table={r.ownership!} opts={{ positive: ["EO %", "Proj"], range, format: fmt, maxHeight: 600 }} />
            <Caption>Effective ownership weights by multiplier, so a captain counts double, which is why it can pass 100%. ✓ marks your players.</Caption></div>
          {r.totals && (
            <div className="grid gap-4 xl:grid-cols-2">
              <StyledTable table={{ columns: ["#", "Manager", "Projected", "vs You"], rows: r.totals.map((t, i) => ({ "#": i + 1, Manager: t.Manager, Projected: t.Proj_Total, "vs You": t.Gap_To_You })) as never }}
                opts={{ positive: ["Projected"], format: { Projected: (v) => v.toFixed(1), "vs You": (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}` }, cell: { Manager: (v, row) => <span className={r.totals!.find((t) => t.Manager === v)?.Mine ? "font-bold text-accent" : ""}>{String(v)}{void row}</span> } }} />
              <Chart height={360} modebar={false} data={[{ type: "bar", x: r.totals.map((t) => t.Manager), y: r.totals.map((t) => t.Proj_Total), marker: { color: r.totals.map((t) => (t.Mine ? "#00ff87" : "#60a5fa")) },
                customdata: r.totals.map((t) => [t.Mine ? "your team" : t.Gap_To_You == null ? "" : `${Math.abs(t.Gap_To_You).toFixed(1)} ${t.Gap_To_You >= 0 ? "more" : "fewer"} than you`]),
                hovertemplate: "<b>%{x}</b><br>%{y:.1f} projected<br>%{customdata[0]}<extra></extra>" }]}
                layout={{ title: { text: "Projected Gameweek Total" }, xaxis: { tickangle: -35, automargin: true }, margin: { t: 50, l: 50, r: 10, b: 40 } }} />
            </div>
          )}
        </div>
      );
    }}</Lazy>
  );
}

function Body({ p, q }: { p: Page; q: string }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Chips");
  const teams = [...new Set(p.chip_events.map((e) => e.Team))];
  return (
    <div className="space-y-4">
      <Segmented options={TABS} value={tab} onChange={setTab} />
      {tab === "Chips" && (
        <div className="space-y-3">
          {/* Each played chip in its own colour, matching the timeline below. */}
          <StyledTable table={p.chips} opts={{ sortable: true, positive: ["Total Used"],
            cell: Object.fromEntries(Object.entries(CHIP_COLOUR).map(([chip, colour]) => [chip, (v: unknown) => v === "-" || v == null ? <span className="text-muted">—</span>
              : <span className="inline-flex flex-wrap justify-center gap-1">{String(v).split(", ").map((gw) => <span key={gw} className="rounded px-1.5 py-0.5 text-xs font-semibold text-white" style={{ background: colour }}>{gw}</span>)}</span>])) }} />
          {p.chip_events.length === 0 ? <Caption>No chips played yet.</Caption> : (
            <Chart height={Math.max(360, teams.length * 30)} modebar={false} data={Object.keys(CHIP_COLOUR).map((c) => ({ type: "scatter", mode: "markers", name: c,
              x: p.chip_events.filter((e) => e.Chip === c).map((e) => e.Gameweek), y: p.chip_events.filter((e) => e.Chip === c).map((e) => e.Team), marker: { size: 14, color: CHIP_COLOUR[c] },
              hovertemplate: `<b>%{y}</b><br>${c} in GW%{x}<extra></extra>` }))}
              layout={{ title: { text: "Chip Usage Timeline" }, hovermode: "closest", xaxis: { title: { text: "Gameweek" }, dtick: 1 }, yaxis: { automargin: true }, legend: { orientation: "h", y: 1.08 }, margin: { t: 60, l: 10, r: 10, b: 40 } }} />
          )}
        </div>
      )}
      {tab === "Rank movement" && (
        <div className="space-y-3">
          <div className="grid gap-4 lg:grid-cols-2">
            {([["Most improved", p.movers.slice(0, 3), "#00ff87"], ["Biggest drops", p.movers.slice(-3).reverse(), "#f87171"]] as const).map(([t, rows, c]) => (
              <div key={t}><div className="mb-1 text-sm font-semibold">{t}</div><div className="grid grid-cols-3 gap-2">
                {rows.map((m) => <Stat key={m.Team} label={m.Team} value={`#${m.Current_Rank.toLocaleString()}`} colour={c} sub={`${m.Rank_Change > 0 ? "+" : ""}${m.Rank_Change.toLocaleString()} places`} />)}
              </div></div>
            ))}
          </div>
          <TeamLines series={p.rank} title="Overall Rank" yTitle="Overall rank (lower is better)" reversed label={false}
            hover={(t) => `<b>${t}</b><br>GW%{x}: rank %{y:,}<extra></extra>`} />
        </div>
      )}
      {tab === "Gap to leader" && (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
          {p.standings && <StyledTable table={p.standings} opts={{ negative: ["Behind Leader"] }} />}
          <TeamLines series={p.behind} title="Points Behind the Leader" yTitle="Points behind" reversed label={false}
            hover={(t) => `<b>${t}</b><br>GW%{x}: %{y} pts behind (%{customdata:,} total)<extra></extra>`} />
        </div>
      )}
      {tab === "Team values" && (
        <div className="space-y-3">
          <StyledTable table={p.values} opts={{ positive: ["Squad Value", "Bank", "Total Value", "Value Gain"], format: { "Squad Value": (v) => `£${v.toFixed(1)}m`, Bank: (v) => `£${v.toFixed(1)}m`, "Total Value": (v) => `£${v.toFixed(1)}m`, "Value Gain": (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}` } }} />
          <Caption><b>Value Gain</b> is squad value plus bank, against where each team started the season.</Caption>
        </div>
      )}
      {tab === "Scoring" && (
        <div className="space-y-3">
          <StyledTable table={p.performance} opts={{ positive: ["Total", "Avg/GW"], format: { "Avg/GW": (v) => v.toFixed(1), "Std Dev": (v) => v.toFixed(1) } }} />
          <ScoreBoxes scores={p.scores} />
        </div>
      )}
      {tab === "By position" && <Lazy<{ positions: Positions | null }> url={`/api/league/classic/positions?${q}`} queryKey={["league", "classic", "positions", q]} label="Adding up every squad's points by position…">{(d) => <PointsByPosition p={d.positions} />}</Lazy>}
      {tab === "Bench" && <Lazy<{ bench: never[] }> url={`/api/league/classic/bench?${q}`} queryKey={["league", "classic", "bench", q]} label="Replaying every team's bench…">{(d) => <LeagueBench rows={d.bench} />}</Lazy>}
      {tab === "🎯 Rival Tracker" && <RivalTracker q={q} />}
    </div>
  );
}

function LeagueView({ league }: { league: number }) {
  const [limit, setLimit] = useState<number | null>(null);
  const [draft, setDraft] = useState<number | null>(null);
  const q = `league=${league}${limit ? `&limit=${limit}` : ""}`;
  const page = useQuery({ queryKey: ["league", "classic", "page", q], queryFn: () => get<Page>(`/api/league/classic/page?${q}`), placeholderData: (prev) => prev });
  return (
    <QueryState q={page} loading="Loading the league…">{(p) => (
      <div className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div><h2 className="text-xl font-bold">{p.name}</h2><Caption>{p.analysed} of {p.total_teams} teams analysed, through Gameweek {p.gameweek}.</Caption></div>
          {p.limit && (
            <label className="flex flex-col text-xs text-muted">Teams to analyse <span className="text-text">{draft ?? p.analysed}</span>
              <input type="range" min={p.limit.min} max={p.limit.max} value={draft ?? p.analysed} onChange={(e) => setDraft(Number(e.target.value))}
                onMouseUp={() => draft && setLimit(draft)} onKeyUp={() => draft && setLimit(draft)} className="w-56 accent-[#ff4757]" />
            </label>
          )}
        </div>
        <Body key={q} p={p} q={q} />
      </div>
    )}</QueryState>
  );
}

export default function ClassicLeagueAnalysis() {
  const leagues = useQuery({ queryKey: ["league", "classic", "leagues"], queryFn: () => get<Leagues>("/api/league/classic/leagues") });
  const [sel, setSel] = useState<number | null>(null);
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div><h1 className="text-3xl font-bold">🏆 League Analysis</h1>
        <p className="text-sm text-muted">Your mini-leagues as a whole: chips, rank movement, values, scoring, and who owns what.</p></div>
      <QueryState q={leagues} loading="Loading your leagues…">{(l) => {
        if (!l.leagues.length) return <Notice kind="info" text="No Classic leagues configured. Add them on League Setup." />;
        const current = sel ?? l.leagues[0]!.id;
        return (
          <>
            {l.leagues.length > 1 && (
              <div className="flex flex-wrap gap-1.5">{l.leagues.map((x) => (
                <button key={x.id} onClick={() => setSel(x.id)} className={`rounded-full border px-3 py-1 text-sm ${x.id === current ? "border-accent bg-accent/15 font-semibold text-accent" : "border-border text-muted hover:text-text"}`}>{x.name}</button>
              ))}</div>
            )}
            <LeagueView key={current} league={current} />
          </>
        );
      }}</QueryState>
    </div>
  );
}
