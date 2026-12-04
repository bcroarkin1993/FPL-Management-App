/**
 * Gameweek Fixtures -- the difficulty grid, the next deadlines, every match in
 * a window, one club's run, average difficulty per club and the schedule day
 * by day. From fpl/fixtures_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Notice, QueryState, SectionTitle } from "../../components/ui";

interface Match { home: string; away: string; score: string | null; time: string }
interface Page {
  gameweek: number; start_gw: number; weeks: number; max_weeks: number; grid_max: number;
  all_clubs: string[]; team_clubs: string[]; team: string | null;
  grid: { table: Table; gw_cols: string[] };
  deadlines: { gameweek: number; deadline: string; waivers: string | null; trades: string | null; kickoff: string | null } | null;
  matches: Table; team_table: Table | null; fdr_summary: Table;
  schedule: { gw: number; days: { header: string; matches: Match[] }[] }[];
}

const FDR_RANGE: [number, number] = [1, 5];

function Metric({ label, value }: { label: string; value: string }) {
  const passed = value.endsWith("— passed");
  return (
    <div className="card">
      <div className="text-[11px] uppercase tracking-wide text-muted">{label}</div>
      <div className={`text-base font-semibold ${passed ? "text-muted line-through" : "text-text"}`}>{value.replace(" — passed", "")}</div>
      {passed && <div className="text-xs text-muted">passed</div>}
    </div>
  );
}

export default function Fixtures() {
  const [startGw, setStartGw] = useState<number | null>(null);
  const [weeks, setWeeks] = useState(5);
  const [clubs, setClubs] = useState<string[]>([]);
  const [team, setTeam] = useState<string | null>(null);
  const [gridWeeks, setGridWeeks] = useState(6);
  const params = new URLSearchParams({ weeks: String(weeks), clubs: clubs.join(","), grid_weeks: String(gridWeeks) });
  if (startGw) params.set("start_gw", String(startGw));
  if (team) params.set("team", team);
  const q = useQuery({
    queryKey: ["fixtures", params.toString()],
    queryFn: () => get<Page>(`/api/fpl/fixtures/page?${params}`),
    placeholderData: keepPreviousData,
  });
  const toggle = (c: string) => setClubs(clubs.includes(c) ? clubs.filter((x) => x !== c) : [...clubs, c]);
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <h1 className="text-3xl font-bold">📅 Club Fixtures & Difficulty (FDR)</h1>
      <QueryState q={q} loading="Loading fixtures…">{(p) => {
        const colourBy = Object.fromEntries(p.grid.gw_cols.map((c) => [c, `_${c}`]));
        const range = Object.fromEntries(p.grid.gw_cols.map((c) => [c, FDR_RANGE]));
        return (
          <>
            <details open className="rounded-lg border border-border px-3 py-2 text-sm">
              <summary className="cursor-pointer">Fixture Difficulty Grid (overview)</summary>
              <label className="my-2 flex w-1/3 flex-col text-xs text-muted">
                Horizon (GWs) <span className="text-text">{gridWeeks}</span>
                <input type="range" min={1} max={p.grid_max} value={Math.min(gridWeeks, p.grid_max)}
                  onChange={(e) => setGridWeeks(Number(e.target.value))} className="accent-[#ff4757]" />
              </label>
              <StyledTable table={p.grid.table} opts={{
                negative: [...p.grid.gw_cols, "Avg FDR"], colourBy,
                range: { ...range, "Avg FDR": FDR_RANGE }, format: { "Avg FDR": (v) => v.toFixed(1) },
              }} />
              <Caption>Rows = Team; cells = that team's own fixtures (H/A) coloured by FPL difficulty (1 easy → 5 hard). Sorted by average difficulty over the horizon.</Caption>
            </details>

            <div className="grid grid-cols-3 gap-6 text-sm">
              <label className="flex flex-col gap-1">
                <span className="text-xs text-muted">Start Gameweek</span>
                <input type="number" min={1} max={38} value={p.start_gw}
                  onChange={(e) => setStartGw(Number(e.target.value))} className="rounded border border-border bg-panel px-2 py-1" />
              </label>
              <label className="flex flex-col text-xs text-muted">
                How many weeks? <span className="text-text">{p.weeks}</span>
                <input type="range" min={1} max={p.max_weeks} value={p.weeks}
                  onChange={(e) => setWeeks(Number(e.target.value))} className="accent-[#ff4757]" />
              </label>
              <details className="rounded border border-border px-2 py-1">
                <summary className="cursor-pointer text-xs text-muted">Filter clubs (optional){clubs.length ? ` — ${clubs.length} selected` : ""}</summary>
                <div className="mt-1 grid grid-cols-2 gap-x-3 text-xs">
                  {p.all_clubs.map((c) => (
                    <label key={c} className="flex items-center gap-1.5">
                      <input type="checkbox" checked={clubs.includes(c)} onChange={() => toggle(c)} /> {c}
                    </label>
                  ))}
                </div>
              </details>
            </div>

            <SectionTitle>⏰ Next Deadlines</SectionTitle>
            {p.deadlines ? (
              <>
                <div className="grid grid-cols-4 gap-3">
                  <Metric label={`GW${p.deadlines.gameweek} Deadline`} value={p.deadlines.deadline} />
                  <Metric label="Draft Waivers" value={p.deadlines.waivers ?? "—"} />
                  <Metric label="Draft Trades (approval)" value={p.deadlines.trades ?? "—"} />
                  <Metric label="First Kickoff" value={p.deadlines.kickoff ?? "—"} />
                </div>
                <Caption>Published by FPL for each gameweek. Test the Discord reminders on the Alert Settings page.</Caption>
              </>
            ) : <Notice kind="info" text="Could not read FPL's published deadlines." />}

            <SectionTitle>All Clubs — Sorted Fixture List</SectionTitle>
            <StyledTable table={p.matches} opts={{ negative: ["Home FDR", "Away FDR"], range: { "Home FDR": FDR_RANGE, "Away FDR": FDR_RANGE },
              format: { "Home FDR": (v) => v.toFixed(0), "Away FDR": (v) => v.toFixed(0) }, left: ["Home Team", "Away Team"], maxHeight: 420 }} />

            <div className="grid grid-cols-[1.75fr_1fr] gap-6">
              <div className="space-y-2">
                <SectionTitle>🔎 Team Fixture Table</SectionTitle>
                {p.team_table ? (
                  <>
                    <select value={p.team ?? ""} onChange={(e) => setTeam(e.target.value)} className="rounded border border-border bg-panel px-2 py-1.5 text-sm">
                      {p.team_clubs.map((c) => <option key={c}>{c}</option>)}
                    </select>
                    <StyledTable table={p.team_table} opts={{ negative: ["FDR"], range: { FDR: FDR_RANGE }, format: { FDR: (v) => v.toFixed(1) } }} />
                  </>
                ) : <Notice kind="info" text="No team fixtures in the selected window." />}
              </div>
              <div className="space-y-2">
                <SectionTitle>Average Upcoming FDR</SectionTitle>
                <StyledTable table={p.fdr_summary} opts={{ negative: ["Avg_FDR"], format: { Avg_FDR: (v) => v.toFixed(1) } }} />
              </div>
            </div>

            <SectionTitle>🗓️ Fixtures (Text View)</SectionTitle>
            {p.schedule.length === 0 ? <Notice kind="info" text="No fixtures to show for the selected range." /> : p.schedule.map((b) => (
              <div key={b.gw} className="space-y-2">
                <div className="inline-block rounded-lg bg-gradient-to-br from-[#37003c] to-[#5a0060] px-3.5 py-2 text-xl font-extrabold text-accent">Gameweek {b.gw}</div>
                <div className="grid grid-cols-2 gap-3">
                  {b.days.map((d) => (
                    <div key={d.header} className="rounded-lg border border-border bg-panel px-3.5 py-3">
                      <div className="mb-2 border-b border-border pb-1.5 text-sm font-bold">{d.header}</div>
                      {d.matches.map((m, i) => (
                        <div key={i} className="flex items-center justify-between py-1 text-sm">
                          <span><b>{m.home}</b> {m.score ? <span className="font-extrabold text-accent">{m.score}</span> : <span className="text-muted">vs</span>} <b>{m.away}</b></span>
                          <span className="text-xs text-muted">{m.time}</span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </>
        );
      }}</QueryState>
    </div>
  );
}
