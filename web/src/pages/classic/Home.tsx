/**
 * Classic Home: the league, your team, and your week -- the React port of
 * scripts/classic/home.py.
 *
 * Every number comes from api/routers/classic.py, which calls the same
 * services the legacy page renders from. Each section is its own query, so
 * the standings appear while Season Odds is still simulating and the
 * luck-adjusted replay runs only when that view is chosen.
 */
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ExternalLink, RefreshCw } from "lucide-react";
import type { Data } from "plotly.js";
import {
  get,
  post,
  type HistoryRow,
  type League,
  type Leagues,
  type MyTeam,
  type Odds,
  type Progression,
  type SeasonRecord,
  type Table,
  type Week,
  type WeekItem,
} from "../../lib/api";
import { STATUS_STYLE } from "../../lib/colors";
import { LEGACY_URL, routeFor } from "../../lib/pages";
import StyledTable from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Md, Notice, QueryState, SectionTitle, Segmented, Skeleton } from "../../components/ui";

const ACCENT = "#00ff87";
const ACCENT_ALT = "#4ecca3";

export default function ClassicHome() {
  const leaguesQ = useQuery({ queryKey: ["classic", "leagues"], queryFn: () => get<Leagues>("/api/classic/leagues") });
  const [params, setParams] = useSearchParams();
  const qc = useQueryClient();

  return (
    <div className="mx-auto max-w-[1400px]">
      <div className="mb-4 flex items-center justify-between">
        <h1 className="text-3xl font-bold">Classic FPL League</h1>
        <button
          onClick={() => qc.invalidateQueries({ queryKey: ["classic"] })}
          className="flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm text-muted hover:text-text"
          title="Re-fetch everything on this page"
        >
          <RefreshCw size={14} /> Refresh
        </button>
      </div>
      <QueryState q={leaguesQ} loading="Loading leagues…">
        {(data) => {
          if (!data.leagues.length) {
            return (
              <Notice
                kind="warning"
                text="No Classic leagues configured. Add them on the League Setup page in the legacy app."
              />
            );
          }
          const fromUrl = Number(params.get("league"));
          const league = data.leagues.find((l) => l.id === fromUrl) ?? data.leagues[0]!;
          return (
            <LeagueView
              key={league.id}
              leagues={data}
              leagueId={league.id}
              onSelect={(id) => setParams({ league: String(id) })}
            />
          );
        }}
      </QueryState>
    </div>
  );
}

function LeagueView({
  leagues,
  leagueId,
  onSelect,
}: {
  leagues: Leagues;
  leagueId: number;
  onSelect: (id: number) => void;
}) {
  const leagueQ = useQuery({
    queryKey: ["classic", "league", leagueId],
    queryFn: () => get<League>(`/api/classic/leagues/${leagueId}`),
  });
  const scoring = leagueQ.data?.scoring_type;
  const meQ = useQuery({ queryKey: ["classic", "me"], queryFn: () => get<{ team: MyTeam | null }>("/api/classic/me") });
  const weekQ = useQuery({
    queryKey: ["classic", "week", leagueId, scoring],
    queryFn: () => get<Week>(`/api/classic/week?league_id=${leagueId}&scoring_type=${scoring}`),
    enabled: !!scoring,
    // The server assembles the week in ~6s cold and caches it for 120s.
    staleTime: 120_000,
  });
  const [tab, setTab] = useState<"League" | "My week in full">("League");
  const hasTeam = leagues.team_id != null;

  return (
    <>
      {/* The top band: one grid, so the cards stretch to each other. */}
      <div className={`grid items-stretch gap-4 ${hasTeam ? "grid-cols-[1fr_1fr_2fr]" : "grid-cols-[1fr_2fr]"}`}>
        <div className="flex flex-col gap-2">
          <select
            value={leagueId}
            onChange={(e) => onSelect(Number(e.target.value))}
            className="rounded-md border border-border bg-panel px-2 py-1.5 text-sm"
          >
            {leagues.leagues.map((l) => (
              <option key={l.id} value={l.id}>
                {l.display}
              </option>
            ))}
          </select>
          {leagueQ.data ? <LeagueCard league={leagueQ.data} /> : <QueryState q={leagueQ}>{() => null}</QueryState>}
        </div>
        {hasTeam && (
          <div className="flex flex-col">
            <QueryState q={meQ}>{(d) => (d.team ? <TeamCard team={d.team} /> : null)}</QueryState>
          </div>
        )}
        <div className="flex flex-col">
          {weekQ.isPending ? <Skeleton label="Checking your week…" /> : <QueryState q={weekQ}>{(w) => <WeekCard week={w} />}</QueryState>}
        </div>
      </div>

      <div className="mt-6 mb-4 flex gap-1 border-b border-border">
        {(["League", "My week in full"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-4 py-2 text-sm ${tab === t ? "border-bad text-text" : "border-transparent text-muted hover:text-text"}`}
          >
            {t === "League" ? "🏆  League" : "🗓️  My week in full"}
          </button>
        ))}
      </div>

      {tab === "League" ? (
        <QueryState q={leagueQ} loading="Loading league data…">
          {(league) => <LeagueTab league={league} />}
        </QueryState>
      ) : (
        <QueryState q={weekQ} loading="Checking your week…">
          {(w) => <WeekDetail week={w} />}
        </QueryState>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------
// The top band
// ---------------------------------------------------------------------------
function Stat({ value, label, color }: { value: string; label: string; color?: string }) {
  return (
    <div>
      <div className="text-xl font-extrabold leading-tight" style={{ color }}>
        {value}
      </div>
      <div className="text-[0.72em] uppercase tracking-wide text-muted">{label}</div>
    </div>
  );
}

function LeagueCard({ league }: { league: League }) {
  const s = league.summary;
  const h2h = s.scoring_type === "H2H";
  return (
    <div className="card flex-1">
      <div className="eyebrow">League</div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-lg font-bold leading-tight">{s.name}</span>
        <span
          className="rounded px-1.5 py-0.5 text-[0.7em] font-bold"
          style={{ color: h2h ? ACCENT_ALT : ACCENT, border: `1px solid ${h2h ? ACCENT_ALT : ACCENT}` }}
        >
          {s.scoring_type}
        </span>
      </div>
      <div className="mt-1 text-sm text-muted">
        {s.managers} manager{s.managers === 1 ? "" : "s"} · gameweek {s.gameweek}
      </div>
      {s.my_rank_text && (
        <div className="mt-auto flex gap-6 pt-3">
          <Stat value={s.my_rank_text} label="your rank" color={ACCENT} />
          <Stat value={String(s.my_total)} label="total pts" />
        </div>
      )}
    </div>
  );
}

function TeamCard({ team }: { team: MyTeam }) {
  return (
    <div className="card flex-1">
      <div className="eyebrow">My team</div>
      <div className="text-lg font-bold leading-tight">{team.name}</div>
      {team.manager && <div className="text-sm text-muted">{team.manager}</div>}
      {team.loaded ? (
        <>
          <div className="mt-3 flex flex-wrap gap-5">
            <Stat value={String(team.total_points ?? "—")} label="total pts" color={ACCENT} />
            <Stat value={String(team.gw_points ?? "—")} label={`GW${team.gameweek ?? ""} pts`} />
            <Stat value={team.rank_text ?? "—"} label="overall rank" />
          </div>
          <div className="mt-auto pt-3 text-sm text-muted">
            {team.chips?.length
              ? "Chips: " + team.chips.map((c) => `${c.name} GW${c.event ?? "?"}`).join(", ")
              : "No chips played yet."}
          </div>
        </>
      ) : (
        <div className="mt-auto pt-3 text-sm text-muted">Could not load your team history.</div>
      )}
    </div>
  );
}

function WeekCard({ week }: { week: Week }) {
  if (!week.available) {
    return (
      <div className="card flex-1">
        <div className="eyebrow" style={{ color: ACCENT }}>
          Your week
        </div>
        <div className="text-sm text-muted">
          {week.reason === "no_team"
            ? "Set your own Classic team on the League Setup page to see your week checked."
            : "Could not check your week just now — this is not an all-clear. Try Refresh."}
        </div>
      </div>
    );
  }
  const flagged = week.items.filter((i) => i.flagged);
  return (
    <div className="card flex-1">
      <div className="mb-1 flex items-baseline justify-between">
        <span className="text-[0.8em] font-bold uppercase tracking-widest" style={{ color: ACCENT }}>
          Your week
        </span>
        <span className="text-[0.78em] text-muted">{week.deadline_stamp}</span>
      </div>
      {flagged.length ? (
        flagged.map((i) => <AlertRow key={i.key} item={i} />)
      ) : (
        <div className="border-t border-rule pt-2 text-sm font-semibold" style={{ color: ACCENT }}>
          ✅ Nothing needs doing before the deadline.
        </div>
      )}
      {week.caveat && <div className="mt-2 text-sm text-muted">{week.caveat}</div>}
      <WeekActions week={week} flagged={flagged} />
    </div>
  );
}

function AlertRow({ item }: { item: WeekItem }) {
  const s = STATUS_STYLE[item.status] ?? STATUS_STYLE.unknown!;
  return (
    <div className="flex items-baseline gap-2 border-t border-rule py-1.5">
      <span className="text-[0.9em]">{s.icon}</span>
      <span className="min-w-[78px] text-[0.72em] font-bold uppercase tracking-wide" style={{ color: s.color }}>
        {item.pill}
      </span>
      <span className="text-[0.9em] leading-snug">{item.verdict}</span>
    </div>
  );
}

function WeekActions({ week, flagged }: { week: Extract<Week, { available: true }>; flagged: WeekItem[] }) {
  const qc = useQueryClient();
  const confirm = useMutation({
    mutationFn: () => post("/api/classic/week/confirm-xi", { gameweek: week.target_gw, signature: week.signature }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["classic", "week"] }),
  });
  const nav = flagged.filter((i) => i.page);
  const btn = "flex items-center justify-center gap-1 rounded-md border border-border bg-panel px-3 py-1.5 text-sm hover:border-accent-alt";
  if (!nav.length && !week.can_confirm_xi && week.authed) return null;
  return (
    <div className="mt-auto flex flex-wrap gap-2 pt-3">
      {week.can_confirm_xi && (
        <button
          className={btn}
          disabled={confirm.isPending}
          onClick={() => confirm.mutate()}
          title="Silences the lineup alert for this gameweek. It comes back if you transfer."
        >
          ✓ I've set my XI
        </button>
      )}
      {nav.map((i) => {
        const route = routeFor(i.section, i.page);
        const label = i.page.trim();
        return route ? (
          <a key={i.key} href={route} className={btn}>
            {label}
          </a>
        ) : (
          <a key={i.key} href={LEGACY_URL} target="_blank" rel="noreferrer" className={btn} title="Opens the legacy app">
            {label} <ExternalLink size={11} />
          </a>
        );
      })}
      {!week.authed && (
        <a
          href={LEGACY_URL}
          target="_blank"
          rel="noreferrer"
          className={btn}
          title="League Setup, in the legacy app. Without an account FPL publishes no pre-deadline squad."
        >
          Connect FPL account <ExternalLink size={11} />
        </a>
      )}
      {confirm.isError && <span className="text-sm text-warn">{(confirm.error as Error).message}</span>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// The league tab
// ---------------------------------------------------------------------------
const streakCell = (v: unknown) => {
  const s = String(v ?? "-");
  const color = s.endsWith("W") ? ACCENT : s.endsWith("L") ? "#ff4757" : "#9ca3af";
  return <span style={{ color, fontWeight: 700 }}>{s}</span>;
};

function LeagueTab({ league }: { league: League }) {
  const h2h = league.scoring_type === "H2H";
  const [view, setView] = useState<"Table" | "Luck Adjusted">("Table");
  const empty = league.standings.rows.length === 0;

  return (
    <div className="space-y-6">
      <section>
        <SectionTitle>League Standings</SectionTitle>
        {empty ? (
          <Notice kind="info" text="No standings data available yet." />
        ) : (
          <>
            {h2h && (
              <div className="mb-3">
                <Segmented options={["Table", "Luck Adjusted"] as const} value={view} onChange={setView} />
              </div>
            )}
            {h2h && view === "Luck Adjusted" ? (
              <LuckTable leagueId={league.league_id} />
            ) : (
              <StyledTable
                table={league.standings}
                opts={{
                  // The legacy renderer's columns (luck_analysis.render_standings_table).
                  positive: h2h ? ["W", "PF", "Pts"] : ["Total Pts", "GW Pts"],
                  negative: h2h ? ["L"] : [],
                  cell: { Streak: streakCell },
                }}
              />
            )}
          </>
        )}
        {league.has_next && <Caption>Showing first page of standings. Large leagues have additional pages.</Caption>}
      </section>

      {!empty && (
        <section className={h2h ? "grid grid-cols-2 gap-6" : ""}>
          <div>
            <h4 className="mb-2 font-semibold">🔮 Season Odds</h4>
            <SeasonOdds leagueId={league.league_id} />
          </div>
          {h2h && (
            <div>
              <h4 className="mb-2 font-semibold">🔥 Streaks</h4>
              {league.streaks ? (
                <StyledTable
                  table={league.streaks}
                  opts={{
                    positive: ["Best Win Run", "Best Unbeaten Run"],
                    negative: ["Worst Loss Run"],
                    cell: { Current: streakCell },
                  }}
                />
              ) : (
                <Caption>No played fixtures yet, so there are no streaks to show.</Caption>
              )}
            </div>
          )}
        </section>
      )}

      {empty ? (
        <Notice kind="info" text="Charts will be available once the season starts." />
      ) : (
        <>
          <hr className="border-border" />
          <ProgressionCharts leagueId={league.league_id} teamsAvailable={league.standings.rows.length} />
          {h2h && <SeasonRecords leagueId={league.league_id} />}
        </>
      )}
    </div>
  );
}

function LuckTable({ leagueId }: { leagueId: number }) {
  // Fetched only when chosen: replaying every fixture is the expensive half.
  const q = useQuery({
    queryKey: ["classic", "luck", leagueId],
    queryFn: () => get<Table>(`/api/classic/leagues/${leagueId}/luck`),
  });
  return (
    <QueryState q={q} loading="Replaying every fixture…">
      {(t) => (
        <>
          <StyledTable
            table={t}
            opts={{
              // The legacy renderer's columns (luck_analysis.render_luck_adjusted_table).
              positive: ["AP W", "AP Win%", "Avg Score"],
              negative: ["AP L", "Avg GW Rank", "Luck +/-"],
              format: { "AP Win%": (v) => `${v.toFixed(1)}%`, "Avg Score": (v) => v.toFixed(1), "Avg GW Rank": (v) => v.toFixed(2) },
            }}
          />
          <Caption>
            <Md text="**Luck +/-** is your actual rank minus your all-play rank: positive means the schedule has cost you places, negative that it has helped." />
          </Caption>
        </>
      )}
    </QueryState>
  );
}

function SeasonOdds({ leagueId }: { leagueId: number }) {
  const q = useQuery({
    queryKey: ["classic", "odds", leagueId],
    queryFn: () => get<Odds>(`/api/classic/leagues/${leagueId}/odds`),
  });
  return (
    <QueryState q={q} loading="Simulating the rest of the season…">
      {(o) => {
        if (o.status === "message") return <>{o.messages.map((m, i) => <Notice key={i} {...m} />)}</>;
        if (o.status === "error")
          return <Notice kind="warning" text={`The simulation did not come out consistent, so it is not shown: ${o.error}`} />;
        const top = `Top ${o.playoff_places}`;
        const pct = (v: number) => `${v.toFixed(1)}%`;
        const table = { columns: o.table.columns.filter((c) => c !== "entry"), rows: o.table.rows };
        return (
          <>
            <StyledTable
              table={table}
              opts={{
                positive: ["Title", top],
                format: { Title: pct, [top]: pct, Last: pct, "Proj Pts": (v) => v.toFixed(1), "Avg Finish": (v) => v.toFixed(2), PPG: (v) => v.toFixed(1) },
              }}
            />
            <Caption>
              <Md text={o.caption} />
            </Caption>
            {o.notes.map((m, i) => (
              <Caption key={i}>{m.text}</Caption>
            ))}
          </>
        );
      }}
    </QueryState>
  );
}

const CHART_TABS = ["Total Points", "Gameweek Points", "Rank Progression"] as const;

function ProgressionCharts({ leagueId, teamsAvailable }: { leagueId: number; teamsAvailable: number }) {
  const maxTeams = Math.min(teamsAvailable, 20);
  const [teams, setTeams] = useState(Math.min(teamsAvailable, 10));
  const [debounced, setDebounced] = useState(teams);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(teams), 300);
    return () => clearTimeout(t);
  }, [teams]);
  const [tab, setTab] = useState<(typeof CHART_TABS)[number]>("Total Points");
  const [totalView, setTotalView] = useState<"All Teams" | "vs League Average">("vs League Average");
  const [gwView, setGwView] = useState<"All Teams" | "vs League Average">("vs League Average");
  const [rankView, setRankView] = useState<"Gameweek Rank" | "Overall Rank">("Gameweek Rank");

  const q = useQuery({
    queryKey: ["classic", "progression", leagueId, debounced],
    queryFn: () => get<Progression>(`/api/classic/leagues/${leagueId}/progression?teams=${debounced}`),
    placeholderData: (prev) => prev,
  });

  return (
    <section>
      <SectionTitle>Season Progression</SectionTitle>
      {teamsAvailable > 5 && (
        <label className="mb-3 flex items-center gap-3 text-sm text-muted">
          Number of teams to show in charts: <span className="w-6 text-text">{teams}</span>
          <input type="range" min={3} max={maxTeams} value={teams} onChange={(e) => setTeams(Number(e.target.value))} className="w-64 accent-[#ff4757]" />
        </label>
      )}
      <div className="mb-3 flex gap-1 border-b border-border">
        {CHART_TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-3 py-1.5 text-sm ${tab === t ? "border-bad text-text" : "border-transparent text-muted"}`}
          >
            {t}
          </button>
        ))}
      </div>
      <QueryState q={q} loading="Loading team histories…">
        {(p) => {
          if (!p.rows.length) return <Notice kind="info" text="No gameweek data available yet. Charts will appear once games are played." />;
          if (tab === "Total Points")
            return (
              <>
                <Segmented options={["All Teams", "vs League Average"] as const} value={totalView} onChange={setTotalView} />
                <LineChart
                  rows={p.rows}
                  y={totalView === "All Teams" ? "Total_Points" : "Points_vs_Avg"}
                  title={totalView === "All Teams" ? "Total Points Over Time" : "Total Points vs League Average"}
                  yTitle={totalView === "All Teams" ? "Total Points" : "Points vs Average"}
                  zeroLine={totalView !== "All Teams"}
                />
              </>
            );
          if (tab === "Gameweek Points")
            return (
              <>
                <Segmented options={["All Teams", "vs League Average"] as const} value={gwView} onChange={setGwView} />
                <LineChart
                  rows={p.rows}
                  y={gwView === "All Teams" ? "GW_Points" : "GW_Pts_vs_Avg"}
                  title={gwView === "All Teams" ? "Gameweek Points Over Time" : "Gameweek Points vs League Average"}
                  yTitle={gwView === "All Teams" ? "GW Points" : "GW Points vs Average"}
                  zeroLine={gwView !== "All Teams"}
                />
              </>
            );
          const overall = rankView === "Overall Rank";
          return (
            <>
              <Segmented options={["Gameweek Rank", "Overall Rank"] as const} value={rankView} onChange={setRankView} />
              <LineChart
                rows={p.rows}
                y={overall ? "Overall_Rank" : "GW_Rank"}
                title={overall ? "Overall Rank Progression" : "Gameweek Rank Progression"}
                yTitle={overall ? "Overall Rank" : "GW Rank"}
                reversed
              />
              <Caption>Lower rank = better position (rank 1 is best)</Caption>
            </>
          );
        }}
      </QueryState>
    </section>
  );
}

function LineChart({
  rows,
  y,
  title,
  yTitle,
  zeroLine = false,
  reversed = false,
}: {
  rows: HistoryRow[];
  y: keyof HistoryRow;
  title: string;
  yTitle: string;
  zeroLine?: boolean;
  reversed?: boolean;
}) {
  const data = useMemo<Data[]>(() => {
    // One line per team, in first-appearance order -- plotly express's order.
    const byTeam = new Map<string, HistoryRow[]>();
    for (const r of rows) {
      if (r[y] == null) continue;
      byTeam.set(r.Team, [...(byTeam.get(r.Team) ?? []), r]);
    }
    return [...byTeam.entries()].map(([team, rs]) => ({
      type: "scatter",
      mode: "lines",
      name: team,
      x: rs.map((r) => r.Gameweek),
      y: rs.map((r) => r[y] as number),
      hovertemplate: `${team}: %{y:,.1f}<extra></extra>`,
    }));
  }, [rows, y]);
  const layout = useMemo(
    () => ({
      title: { text: title },
      hovermode: "x unified" as const,
      xaxis: { title: { text: "Gameweek" }, gridcolor: "#2a2a3e" },
      yaxis: { title: { text: yTitle }, gridcolor: "#2a2a3e", autorange: reversed ? ("reversed" as const) : true },
      shapes: zeroLine
        ? [{ type: "line" as const, xref: "paper" as const, x0: 0, x1: 1, y0: 0, y1: 0, line: { dash: "dash" as const, color: "#888" }, opacity: 0.6 }]
        : [],
    }),
    [title, yTitle, zeroLine, reversed],
  );
  return (
    <div className="mt-3">
      <Chart data={data} layout={layout} />
    </div>
  );
}

function SeasonRecords({ leagueId }: { leagueId: number }) {
  const q = useQuery({
    queryKey: ["classic", "records", leagueId],
    queryFn: () => get<{ records: SeasonRecord[] }>(`/api/classic/leagues/${leagueId}/records`),
  });
  if (!q.data?.records.length) return null;
  return (
    <section>
      <hr className="mb-6 border-border" />
      <SectionTitle>Season Records</SectionTitle>
      <div className="grid grid-cols-4 gap-3">
        {q.data.records.map((r) => (
          <div key={r.title} className="card">
            <div className="eyebrow">{r.title}</div>
            <div className="text-2xl font-extrabold leading-tight" style={{ color: r.accent }}>
              {r.value}
            </div>
            <div className="mt-1 text-sm font-semibold">{r.who}</div>
            <div className="mt-auto pt-2 text-sm text-muted">{r.detail}</div>
          </div>
        ))}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// My week in full
// ---------------------------------------------------------------------------
function WeekDetail({ week }: { week: Week }) {
  const [tab, setTab] = useState<"All checks" | "Transfer plan">("All checks");
  if (!week.available) {
    return (
      <Notice
        kind={week.reason === "no_team" ? "info" : "warning"}
        text={
          week.reason === "no_team"
            ? "Set your own Classic team on the League Setup page to see your week checked — fitness, transfers, chips and prices."
            : "Could not check your week just now. This is not an all-clear — try Refresh."
        }
      />
    );
  }
  return (
    <div>
      <div className="mb-3">
        <Segmented options={["All checks", "Transfer plan"] as const} value={tab} onChange={setTab} />
      </div>
      {tab === "All checks" ? (
        <div className="space-y-2">
          {week.items.map((i) => {
            const s = STATUS_STYLE[i.status] ?? STATUS_STYLE.unknown!;
            return (
              <div key={i.key} className="card !py-2.5" style={{ borderLeft: `4px solid ${s.color}` }}>
                <div className="flex items-baseline gap-2.5">
                  <span>{s.icon}</span>
                  <span className="min-w-[104px] text-[0.74em] uppercase tracking-wide text-muted">{i.title}</span>
                  <span className="text-[0.95em]">{i.verdict}</span>
                </div>
                {i.detail && <div className="mt-1 text-sm text-muted">{i.detail}</div>}
              </div>
            );
          })}
        </div>
      ) : (
        <TransferPlan plan={week.plan} />
      )}
    </div>
  );
}

function TransferPlan({ plan }: { plan: Extract<Week, { available: true }>["plan"] }) {
  if (!plan || !Object.keys(plan).length)
    return <Caption>No transfer plan could be solved — the squad or the player pool is incomplete. Transfer Suggestions has the full picture.</Caption>;
  if (plan.error)
    return (
      <Caption>
        Your squad could not be reproduced by the optimizer, so no plan is offered. This usually means a selling price is missing — connect your
        account on League Setup.
      </Caption>
    );
  return (
    <div className="space-y-3">
      {plan.hold && <Notice kind="success" text="Holding is the best move: no combination of your transfers gains enough to be worth making." />}
      {!!plan.frontier?.length && (
        <>
          <h4 className="font-semibold">What each number of transfers buys</h4>
          <StyledTable
            table={{ columns: ["Transfers", "Hit", "Gain (pts)"], rows: plan.frontier }}
            opts={{ positive: ["Gain (pts)"], format: { "Gain (pts)": (v) => (v >= 0 ? "+" : "") + v.toFixed(1), Hit: (v) => String(v) } }}
          />
        </>
      )}
      <ul className="list-disc pl-5 text-sm">
        {plan.legs?.map((l, i) => (
          <li key={i}>
            <strong>{l.out}</strong> → <strong>{l.in}</strong> ({l.net < 0 ? `frees £${(-l.net).toFixed(1)}m` : `costs £${l.net.toFixed(1)}m`})
          </li>
        ))}
      </ul>
      {plan.horizon != null && (
        <Caption>
          Scored over {plan.horizon.toFixed(1)} gameweeks, which is how a −4 hit is priced. Transfer Suggestions renders the legs with the sanity
          veto, price trends and ownership.
        </Caption>
      )}
    </div>
  );
}
