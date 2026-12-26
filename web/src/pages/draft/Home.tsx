/**
 * Draft Home: the league, your team, and your week -- the React port of
 * scripts/draft/home.py, on api/routers/draft.py. Every number comes from the
 * services the legacy page renders from.
 */
import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import {
  get,
  post,
  type DraftHistoryRow,
  type DraftLeague,
  type DraftMe,
  type DraftResults,
  type DraftWeek,
} from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Notice, QueryState, SectionTitle, Segmented, Skeleton } from "../../components/ui";
import {
  ACCENT,
  ACCENT_ALT,
  ACTION_BTN,
  LineChart,
  LuckTable,
  OpenRowLink,
  SeasonOdds,
  Stat,
  WeekAlerts,
  WeekChecks,
  WeekUnavailable,
  STANDINGS_KEY,
  streakCell,
} from "../../components/home";
import { WaiverAckButton } from "../../components/waiverAck";

const WARN = "#ffa502";

export default function DraftHome() {
  const qc = useQueryClient();
  const leagueQ = useQuery({ queryKey: ["draft", "league"], queryFn: () => get<DraftLeague>("/api/draft/league") });
  const meQ = useQuery({ queryKey: ["draft", "me"], queryFn: () => get<DraftMe>("/api/draft/me") });
  const weekQ = useQuery({
    queryKey: ["draft", "week"],
    queryFn: () => get<DraftWeek>("/api/draft/week"),
    staleTime: 120_000,
  });
  const [tab, setTab] = useState<"League" | "My week in full">("League");
  const hasTeam = !!meQ.data?.team;

  return (
    <div className="mx-auto max-w-[1400px]">
      <div className="mb-4 flex items-center justify-between">
        <h1 className="text-3xl font-bold">My Fantasy Draft Team &amp; League Standings</h1>
        <button
          onClick={() => qc.invalidateQueries({ queryKey: ["draft"] })}
          className="flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm text-muted hover:text-text"
          title="Re-fetch everything on this page"
        >
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {leagueQ.data?.season_complete && (
        <div className="mb-4">
          <Notice
            kind="info"
            text="🏁 **The FPL Draft season has concluded!** Final standings are shown below. Season Wrapped has your full season review."
          />
        </div>
      )}

      {leagueQ.isError ? (
        <Notice kind="warning" text={(leagueQ.error as Error).message} />
      ) : (
        <>
          <div className={`grid items-stretch gap-4 ${hasTeam ? "grid-cols-2 md:grid-cols-[1fr_1fr_2fr]" : "grid-cols-1 md:grid-cols-[1fr_2fr]"}`}>
            <div className="flex flex-col">
              {leagueQ.data ? <LeagueCard league={leagueQ.data} /> : <Skeleton label="Loading league…" />}
            </div>
            {hasTeam && (
              <div className="flex flex-col">
                <TeamCard team={meQ.data!.team!} />
              </div>
            )}
            <div className="flex flex-col max-md:col-span-full">
              {weekQ.isPending ? <Skeleton label="Checking your week…" /> : <QueryState q={weekQ}>{(w) => <WeekCard week={w} />}</QueryState>}
            </div>
          </div>

          <div className="mb-4 mt-6 flex gap-1 border-b border-border">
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
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// The top band
// ---------------------------------------------------------------------------
function LeagueCard({ league }: { league: DraftLeague }) {
  const s = league.summary;
  const colour = s.window_mode === "free-agency" ? ACCENT : WARN;
  return (
    <div className="card flex-1">
      <div className="eyebrow">League</div>
      <div className="text-lg font-bold leading-tight">{s.name}</div>
      <div className="mt-3 flex gap-6">
        <Stat value={String(s.teams)} label="teams" />
        <Stat value={`GW${s.gameweek}`} label="now" />
      </div>
      <div className="mt-auto pt-3">
        <span className="rounded px-1.5 py-0.5 text-[0.75em] font-bold" style={{ color: colour, border: `1px solid ${colour}` }}>
          {s.window_label}
        </span>
      </div>
    </div>
  );
}

function TeamCard({ team }: { team: NonNullable<DraftMe["team"]> }) {
  return (
    <div className="card flex-1">
      <div className="eyebrow">My team</div>
      <div className="text-lg font-bold leading-tight">{team.team}</div>
      <div className="text-sm text-muted">{team.manager}</div>
      <div className="mt-3 flex flex-wrap gap-5">
        <Stat value={team.rank_text} label="rank" />
        <Stat value={team.record} label="record" />
        <Stat value={String(team.points_for)} label="points for" />
      </div>
      {team.waiver_pick != null && (
        <div className="mt-auto pt-3">
          <span
            className="rounded px-1.5 py-0.5 text-[0.75em] font-bold"
            style={{ color: ACCENT_ALT, border: `1px solid ${ACCENT_ALT}` }}
            title="Where you sit in the claim queue for the next waiver round"
          >
            Waiver pick {team.waiver_pick}
          </span>
        </div>
      )}
    </div>
  );
}

function WeekCard({ week }: { week: DraftWeek }) {
  const qc = useQueryClient();
  const claims = useMutation({
    mutationFn: () => post<{ ok: boolean }>("/api/draft/week/claims", {}),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["draft", "week"] }),
  });
  const confirm = useMutation({
    mutationFn: () =>
      week.available ? post("/api/draft/week/confirm-xi", { gameweek: week.target_gw, signature: week.signature }) : Promise.resolve(null),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["draft", "week"] }),
  });
  if (!week.available) {
    return <WeekUnavailable reason={week.reason} setup="Set your Draft league and team on League Setup to see your week here." />;
  }
  const nav = week.items.filter((i) => i.flagged && i.page);
  return (
    <div className="card flex-1">
      <WeekAlerts items={week.items} stamp={week.deadline_stamp} />
      <div className="mt-auto flex flex-wrap gap-2 pt-3">
        <WaiverAckButton />
        {week.can_confirm_xi && (
          <button
            className={ACTION_BTN}
            disabled={confirm.isPending}
            onClick={() => confirm.mutate()}
            title="Silences the lineup alert for this gameweek. FPL publishes no pending XI before the deadline, so the comparison is against your last one; this comes back if you claim a player."
          >
            ✓ I've set my XI
          </button>
        )}
        {!week.claim_checked && (
          <button
            className={ACTION_BTN}
            disabled={claims.isPending}
            onClick={() => claims.mutate()}
            title="Searches the whole available pool against your roster. Not automatic: a cold search takes around fifteen seconds."
          >
            {claims.isPending ? "Searching the pool… (~15s)" : "🔎 Check for claims"}
          </button>
        )}
        {nav.map((i) => (
          <OpenRowLink key={i.key} item={i} className={ACTION_BTN} />
        ))}
      </div>
      {(claims.isError || confirm.isError) && (
        <div className="mt-2 text-sm text-warn">{((claims.error ?? confirm.error) as Error).message}</div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// The league tab
// ---------------------------------------------------------------------------
function LeagueTab({ league }: { league: DraftLeague }) {
  const [view, setView] = useState<"Table" | "Luck Adjusted">("Table");
  return (
    <div className="space-y-6">
      <section>
        <SectionTitle>FPL Draft League Table</SectionTitle>
        <div className="mb-3">
          <Segmented options={["Table", "Luck Adjusted"] as const} value={view} onChange={setView} />
        </div>
        {view === "Luck Adjusted" ? (
          <LuckTable url="/api/draft/luck" queryKey={["draft", "luck"]} />
        ) : (
          <>
            {league.notice && (
              <div className="mb-3">
                <Notice kind="info" text={`⚠️ ${league.notice}`} />
              </div>
            )}
            <StyledTable
              table={league.standings}
              opts={{ positive: ["W", "PF", "Pts"], negative: ["L"], left: ["Player"], cell: { Streak: streakCell }, keyColumns: STANDINGS_KEY }}
            />
          </>
        )}
      </section>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div>
          <h4 className="mb-2 font-semibold">🔮 Season Odds</h4>
          <SeasonOdds url="/api/draft/odds" queryKey={["draft", "odds"]} />
        </div>
        <div>
          <h4 className="mb-2 font-semibold">🔥 Streaks</h4>
          {league.streaks ? (
            <StyledTable
              table={league.streaks}
              opts={{ positive: ["Best Win Run", "Best Unbeaten Run"], negative: ["Worst Loss Run"], cell: { Current: streakCell } }}
            />
          ) : (
            <Caption>No played fixtures yet, so there are no streaks to show.</Caption>
          )}
        </div>
      </section>

      <hr className="border-border" />
      <Results initial={league.results_gameweek} />
      <hr className="border-border" />
      <Progression />
    </div>
  );
}

function Results({ initial }: { initial: number }) {
  const [gw, setGw] = useState(initial);
  const q = useQuery({
    queryKey: ["draft", "results", gw],
    queryFn: () => get<DraftResults>(`/api/draft/results?gameweek=${gw}`),
    placeholderData: (prev) => prev,
  });
  return (
    <section>
      <SectionTitle>Gameweek Results</SectionTitle>
      <select
        value={gw}
        onChange={(e) => setGw(Number(e.target.value))}
        className="mb-3 rounded-md border border-border bg-panel px-2 py-1.5 text-sm"
      >
        {Array.from({ length: 38 }, (_, i) => i + 1).map((g) => (
          <option key={g} value={g}>
            Gameweek {g}
          </option>
        ))}
      </select>
      <QueryState q={q} loading="Loading results…">
        {(r) =>
          r.results ? (
            <StyledTable table={r.results} opts={{ sortable: false, left: ["Team 1", "Team 2"], cell: { "Team 1 Result": resultCell, "Team 2 Result": resultCell } }} />
          ) : (
            <Notice kind={r.message.startsWith("No results available") ? "warning" : "info"} text={r.message} />
          )
        }
      </QueryState>
    </section>
  );
}

const resultCell = (v: unknown) => {
  const s = String(v ?? "");
  const color = s === "W" ? ACCENT : s === "L" ? "#ff4757" : "#9ca3af";
  return <span style={{ color, fontWeight: 700 }}>{s}</span>;
};

const PROGRESSION_TABS = ["League Points", "Total Points", "Gameweek Points", "Position Progression"] as const;

function Progression() {
  const q = useQuery({ queryKey: ["draft", "history"], queryFn: () => get<{ rows: DraftHistoryRow[] }>("/api/draft/history") });
  const [tab, setTab] = useState<(typeof PROGRESSION_TABS)[number]>("League Points");
  const [totalView, setTotalView] = useState<"All Teams" | "vs League Average">("vs League Average");
  const [gwView, setGwView] = useState<"All Teams" | "vs League Average">("vs League Average");
  return (
    <section>
      <SectionTitle>Season Progression</SectionTitle>
      <div className="mb-3 flex gap-1 border-b border-border">
        {PROGRESSION_TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-3 py-1.5 text-sm ${tab === t ? "border-bad text-text" : "border-transparent text-muted"}`}
          >
            {t}
          </button>
        ))}
      </div>
      <QueryState q={q} loading="Loading history…">
        {({ rows }) => {
          if (!rows.length) return <Notice kind="info" text="No gameweek data available yet. Charts will appear once games are played." />;
          if (tab === "League Points") return <LineChart rows={rows} y="League_Pts" title="League Points Over Time" yTitle="League Points" />;
          if (tab === "Total Points") {
            const all = totalView === "All Teams";
            return (
              <>
                <Segmented options={["All Teams", "vs League Average"] as const} value={totalView} onChange={setTotalView} />
                <LineChart
                  rows={rows}
                  y={all ? "Total_Points" : "Points_vs_Avg"}
                  title={all ? "Total Points Over Time" : "Total Points vs League Average"}
                  yTitle={all ? "Total Points" : "Points vs Average"}
                  zeroLine={!all}
                />
              </>
            );
          }
          if (tab === "Gameweek Points") {
            const all = gwView === "All Teams";
            return (
              <>
                <Segmented options={["All Teams", "vs League Average"] as const} value={gwView} onChange={setGwView} />
                <LineChart
                  rows={rows}
                  y={all ? "GW_Points" : "GW_Pts_vs_Avg"}
                  title={all ? "Gameweek Points Over Time" : "Gameweek Points vs League Average"}
                  yTitle={all ? "GW Points" : "GW Points vs Average"}
                  zeroLine={!all}
                />
              </>
            );
          }
          return (
            <>
              <LineChart rows={rows} y="League_Position" title="League Position Over Time" yTitle="Position" reversed />
              <Caption>Lower position = better rank (1st is best)</Caption>
            </>
          );
        }}
      </QueryState>
    </section>
  );
}

// ---------------------------------------------------------------------------
// My week in full
// ---------------------------------------------------------------------------
function WeekDetail({ week }: { week: DraftWeek }) {
  const [tab, setTab] = useState<"All checks" | "Claim plan">("All checks");
  if (!week.available) {
    return (
      <Notice
        kind={week.reason === "no_team" ? "info" : "warning"}
        text={
          week.reason === "no_team"
            ? "Set your Draft league and team on League Setup to see your week here."
            : "Could not check your week just now. This is not an all-clear — try Refresh."
        }
      />
    );
  }
  return (
    <div>
      <div className="mb-3">
        <Segmented options={["All checks", "Claim plan"] as const} value={tab} onChange={setTab} />
      </div>
      {tab === "All checks" ? (
        <WeekChecks items={week.items} />
      ) : !week.claim_checked ? (
        <Caption>
          Press <strong>Check for claims</strong> above to search the available pool. It is not automatic because a cold search costs around fifteen
          seconds.
        </Caption>
      ) : !week.claim_plan.length ? (
        <Caption>No claim worth making was found.</Caption>
      ) : (
        <>
          <h4 className="mb-2 font-semibold">Suggested claim order</h4>
          <StyledTable
            table={{ columns: ["Priority", "Add", "Drop", "Type", "Gain"], rows: week.claim_plan }}
            opts={{ positive: ["Gain"], left: ["Add", "Drop"], sortable: false, format: { Gain: (v) => (v >= 0 ? "+" : "") + v.toFixed(1) } }}
          />
          <Caption>Gain is expected points over the next three gameweeks, the Waiver Wire's default sort. A failed claim costs nothing — only a successful one sends you to the back of the queue — so put the long shots first.</Caption>
        </>
      )}
    </div>
  );
}
