/** What the betting markets expect: anytime goal and assist, clean sheets
 *  and match results. FFP's odds share its gameweek gate. */
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type MatchOdds, type OddsTab } from "../../lib/api";
import { nameMatches, uniqueSorted } from "../../lib/search";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState } from "../../components/ui";
import { ACCENT_FFP, Chips, SourceBanner } from "./Sources";

const ACCENT_CLEAN_SHEET = "#34d399";
const ACCENT_ODDS_API = "#a78bfa";

function Gate({ d }: { d: OddsTab }) {
  return (
    <>
      {d.messages.map((m, i) => (
        <div key={i} className="mb-3">
          <Notice {...m} />
        </div>
      ))}
    </>
  );
}

export function GoalsView() {
  const q = useQuery({ queryKey: ["hub", "goals"], queryFn: () => get<OddsTab>("/api/projections/odds/goals") });
  return (
    <QueryState q={q} loading="Loading goalscorer odds…">
      {(d) => (
        <>
          <SourceBanner
            name="Fantasy Football Pundit (Betting Odds)"
            description="Anytime goalscorer and assist probabilities converted from bookmaker odds."
            accent={ACCENT_FFP}
            url={d.source_url}
          />
          <Gate d={d} />
          {d.show &&
            (d.table ? <GoalsTable d={d} /> : <Notice kind="warning" text="Goalscorer odds are not in the current Fantasy Football Pundit feed." />)}
        </>
      )}
    </QueryState>
  );
}

function GoalsTable({ d }: { d: OddsTab }) {
  const rows = d.table!.rows;
  const [search, setSearch] = useState("");
  const [positions, setPositions] = useState<string[]>([]);
  const [teams, setTeams] = useState<string[]>([]);
  const shown = useMemo(
    () =>
      rows.filter(
        (r) =>
          nameMatches(r, search, ["Player"]) &&
          (!positions.length || positions.includes(String(r.Position))) &&
          (!teams.length || teams.includes(String(r.Team))),
      ),
    [rows, search, positions, teams],
  );
  const pct = ["Goal %", "Assist %", "Return %", "Start %"].filter((c) => d.table!.columns.includes(c));
  return (
    <>
      <div className="mb-3 flex flex-wrap items-center gap-4 text-sm">
        <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search by name — e.g. Haaland" className="w-56 rounded-md border border-border bg-panel px-2 py-1.5" />
        <Chips options={uniqueSorted(rows, "Position")} value={positions} onChange={setPositions} />
        <Chips options={uniqueSorted(rows, "Team")} value={teams} onChange={setTeams} />
      </div>
      <h4 className="mb-2 text-lg font-semibold">GW{d.gameweek} Goalscorer &amp; Assist Probabilities</h4>
      <StyledTable
        table={{ columns: d.table!.columns, rows: shown }}
        opts={{ positive: pct, maxHeight: 600, format: Object.fromEntries(pct.map((c) => [c, (v: number) => `${v.toFixed(0)}%`])) }}
      />
      <Caption>
        Showing {shown.length} of {rows.length} players. Betting odds converted to probabilities{d.caption ? ` · ${d.caption}.` : "."}
      </Caption>
    </>
  );
}

export function CleanSheetsView() {
  const q = useQuery({ queryKey: ["hub", "cleansheets"], queryFn: () => get<OddsTab>("/api/projections/odds/clean-sheets") });
  return (
    <QueryState q={q} loading="Loading clean sheet odds…">
      {(d) => (
        <>
          <SourceBanner
            name="Fantasy Football Pundit (Clean Sheet Odds)"
            description="Team clean sheet probabilities from betting markets."
            accent={ACCENT_CLEAN_SHEET}
            url={d.source_url}
          />
          <Gate d={d} />
          {d.show &&
            (d.table == null ? (
              <Notice kind="warning" text="Clean sheet odds are not in the current Fantasy Football Pundit feed." />
            ) : !d.table.rows.length ? (
              <Notice kind="warning" text="Data format not as expected." />
            ) : (
              <>
                <h4 className="mb-2 text-lg font-semibold">GW{d.gameweek} Clean Sheet Probabilities</h4>
                <div className="space-y-1.5">
                  {d.table.rows.map((r) => {
                    const p = Number(r["CS Prob %"] ?? 0) || 0;
                    return (
                      <div key={String(r.Team)} className="grid grid-cols-[1fr_3fr_1.5fr] items-center gap-3 text-sm">
                        <b>{String(r.Team)}</b>
                        <div className="relative h-5 overflow-hidden rounded bg-panel">
                          <div className="h-full rounded" style={{ width: `${Math.min(p, 100)}%`, background: ACCENT_CLEAN_SHEET }} />
                          <span className="absolute inset-y-0 left-2 flex items-center text-xs font-bold text-ground">{p.toFixed(0)}%</span>
                        </div>
                        <span className="text-xs text-muted">{String(r.Fixture ?? "")}</span>
                      </div>
                    );
                  })}
                </div>
                <Caption>
                  Showing {d.table.rows.length} teams. Betting odds converted to probabilities{d.caption ? ` · ${d.caption}.` : "."}
                </Caption>
              </>
            ))}
        </>
      )}
    </QueryState>
  );
}

export function MatchesView() {
  const q = useQuery({ queryKey: ["hub", "matches"], queryFn: () => get<MatchOdds>("/api/projections/odds/matches") });
  return (
    <QueryState q={q} loading="Loading match odds…">
      {(d) => (
        <>
          <SourceBanner name="The Odds API" description="Match betting odds aggregated from UK bookmakers (h2h markets)." accent={ACCENT_ODDS_API} url="https://the-odds-api.com" />
          {d.status === "no_key" ? (
            <Notice kind="warning" text="**ODDS_API_KEY not configured.** Add your API key to `.env` to enable match odds. Get a free key at the-odds-api.com (500 requests/month)." />
          ) : d.status === "failed" ? (
            <Notice kind="warning" text={d.message} />
          ) : (
            <>
              <Caption>
                <Md text="Each card is one fixture -- **home** left, **away** right -- with a proportional bar where each segment's width is that outcome's likelihood: green the home win, grey the draw, purple the away win. Kickoffs are Eastern Time." />
              </Caption>
              {d.groups.map((g, gi) => (
                <section key={gi} className="mt-4">
                  <h4 className="mb-2 text-lg font-semibold">{g.gameweek != null ? `GW${g.gameweek} Match Odds` : "Match Odds"}</h4>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {g.matches.map((m, i) => (
                      <MatchCard key={i} m={m} />
                    ))}
                  </div>
                  {g.gameweek != null && <Caption>{g.matches.length} matches. UK bookmakers average odds.</Caption>}
                </section>
              ))}
            </>
          )}
        </>
      )}
    </QueryState>
  );
}

function MatchCard({ m }: { m: Extract<MatchOdds, { status: "ok" }>["groups"][number]["matches"][number] }) {
  const total = Math.max(m.home_pct + m.draw_pct + m.away_pct, 1);
  const seg = [
    { w: (m.home_pct / total) * 100, v: m.home_pct, c: "#10b981", bold: true },
    { w: (m.draw_pct / total) * 100, v: m.draw_pct, c: "#64748b", bold: false },
    { w: (m.away_pct / total) * 100, v: m.away_pct, c: "#6366f1", bold: true },
  ];
  return (
    <div className="rounded-xl border border-border bg-panel p-4">
      <div className="mb-2 text-center text-xs text-muted">{m.kickoff_text}</div>
      <div className="mb-2 flex items-center justify-between">
        <div>
          <div className="text-[10px] uppercase tracking-wide text-muted">Home</div>
          <div className="text-[17px] font-bold text-white">{m.home}</div>
        </div>
        <span className="text-xs text-dim">vs</span>
        <div className="text-right">
          <div className="text-[10px] uppercase tracking-wide text-muted">Away</div>
          <div className="text-[17px] font-bold text-white">{m.away}</div>
        </div>
      </div>
      <div className="flex h-[30px] overflow-hidden rounded-md">
        {seg.map((s, i) => (
          <div key={i} className={`flex items-center justify-center text-white ${s.bold ? "font-bold" : ""}`} style={{ width: `${s.w}%`, background: s.c, fontSize: s.w < 18 ? 11 : 14 }}>
            {s.v.toFixed(0)}%
          </div>
        ))}
      </div>
    </div>
  );
}
