/**
 * Gameweek Fixtures -- one window (start gameweek, number of weeks, optional
 * clubs) drives every section: the next deadlines, the difficulty grid with
 * each club's average, the selected club's run, and the matches by day or as
 * a table. Difficulty is drawn in FPL's own colours (components/fdr). From
 * fpl/fixtures_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { get, type Row, type Table } from "../../lib/api";
import { FdrBadge } from "../../components/fdr";
import { Caption, Notice, QueryState, SectionTitle, Segmented } from "../../components/ui";

interface GridCell { text: string | null; fdr: number | null; count: number }
interface GridRow { short: string; name: string; cells: GridCell[]; avg: number | null }
interface Match { home: string; away: string; score: string | null; time: string }
interface Page {
  gameweek: number; start_gw: number; weeks: number; max_weeks: number;
  all_clubs: string[]; team: string | null;
  grid: { gws: string[]; rows: GridRow[] };
  deadlines: { gameweek: number; deadline: string; waivers: string | null; trades: string | null; kickoff: string | null } | null;
  matches: Table; team_table: Table | null;
  schedule: { gw: number; days: { header: string; matches: Match[] }[] }[];
}

/** One deadline in the strip; a passed one is struck through. */
function Deadline({ label, value }: { label: string; value: string | null }) {
  if (!value) return null;
  const passed = value.endsWith("— passed");
  return (
    <div className="flex flex-col">
      <span className="text-[11px] uppercase tracking-wide text-muted">{label}{passed ? " · passed" : ""}</span>
      <span className={`text-sm font-semibold ${passed ? "text-muted line-through" : ""}`}>{value.replace(" — passed", "")}</span>
    </div>
  );
}

function WindowBar({ p, set, clubs, toggle }: {
  p: Page; set: (s: { start?: number; weeks?: number }) => void; clubs: string[]; toggle: (c: string) => void;
}) {
  return (
    <div className="flex flex-wrap items-end gap-6 rounded-lg border border-border bg-panel px-4 py-3">
      <label className="flex flex-col gap-1 text-xs text-muted">
        From gameweek
        <input type="number" min={1} max={38} value={p.start_gw} onChange={(e) => set({ start: Number(e.target.value) })}
          className="w-24 rounded border border-border bg-panel px-2 py-1 text-sm text-text" />
      </label>
      <label className="flex min-w-48 flex-col gap-1 text-xs text-muted">
        <span>Weeks <span className="text-text">{p.weeks} — GW{p.start_gw}–GW{p.start_gw + p.weeks - 1}</span></span>
        <input type="range" min={1} max={p.max_weeks} value={p.weeks} onChange={(e) => set({ weeks: Number(e.target.value) })}
          className="accent-[#ff4757]" />
      </label>
      <details className="relative text-xs">
        <summary className="cursor-pointer rounded border border-border px-3 py-1.5 text-muted">
          Clubs: <span className="text-text">{clubs.length ? clubs.join(", ") : "all"}</span>
        </summary>
        <div className="absolute z-20 mt-1 grid w-80 max-md:fixed max-md:inset-x-3 max-md:w-auto grid-cols-2 gap-x-3 gap-y-0.5 rounded-lg border border-border bg-panel p-3">
          {p.all_clubs.map((c) => (
            <label key={c} className="flex items-center gap-1.5">
              <input type="checkbox" checked={clubs.includes(c)} onChange={() => toggle(c)} /> {c}
            </label>
          ))}
        </div>
      </details>
    </div>
  );
}

/** The difficulty grid: each cell filled with its FDR; a blank is a grey
 *  dash, a double shows both opponents and is flagged x2. Clicking a row
 *  selects that club's run. */
function Grid({ g, selected, onSelect }: { g: Page["grid"]; selected: string | null; onSelect: (n: string) => void }) {
  return (
    <div className="overflow-auto rounded-lg border border-border">
      <table className="w-full border-separate border-spacing-[3px] text-xs tabular-nums">
        <thead>
          <tr>
            <th className="rounded bg-panel-2 px-2 py-1.5 text-left font-semibold text-accent-alt">Club</th>
            {g.gws.map((gw) => <th key={gw} className="rounded bg-panel-2 px-2 py-1.5 font-semibold text-accent-alt">{gw}</th>)}
            <th className="rounded bg-panel-2 px-2 py-1.5 font-semibold text-accent-alt">Avg FDR</th>
          </tr>
        </thead>
        <tbody>
          {g.rows.map((r) => (
            <tr key={r.short} onClick={() => onSelect(r.name)}
              className={`cursor-pointer ${selected === r.name ? "outline outline-2 outline-accent" : "hover:opacity-90"}`}>
              <td className="whitespace-nowrap px-2 font-semibold">{r.short}</td>
              {r.cells.map((c, i) => (
                <td key={i} className="p-0 text-center">
                  {c.count === 0
                    ? <FdrBadge value={null} label="—" className="block w-full" />
                    : <FdrBadge value={c.fdr} className="block w-full whitespace-nowrap"
                        label={<>{c.text}{c.count > 1 && <span className="ml-1 rounded bg-black/25 px-1 text-[10px]">×2</span>}</>} />}
                </td>
              ))}
              <td className="p-0 text-center"><FdrBadge value={r.avg} label={r.avg == null ? undefined : r.avg.toFixed(1)} className="block w-full" /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The selected club's run, one tile per gameweek of the window, under the
 *  grid so the grid keeps the page's full width. A week the club does not
 *  play reads as a blank, not a gap. */
function ClubRun({ team, rows, gws }: { team: string; rows: Row[]; gws: string[] }) {
  const byGw = new Map<number, Row[]>();
  for (const r of rows) byGw.set(Number(r["Gameweek"]), [...(byGw.get(Number(r["Gameweek"])) ?? []), r]);
  return (
    <div className="space-y-2 rounded-lg border border-border bg-panel px-4 py-3">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-sm font-bold">{team}'s run</span>
        <span className="text-xs text-muted">Click a row in the grid to see another club.</span>
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        {gws.map((label) => {
          const gw = Number(label.slice(2));
          const games = byGw.get(gw) ?? [];
          return (
            <div key={gw} className="flex flex-col gap-1.5 rounded-md border border-border/60 px-2.5 py-2">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">{label}</span>
              {games.length === 0 ? <span className="text-sm text-muted">Blank — no fixture</span> : games.map((m, i) => (
                <div key={i} className="flex flex-col gap-0.5">
                  <div className="flex items-center gap-2">
                    <FdrBadge value={typeof m["FDR"] === "number" ? m["FDR"] : null} className="min-w-7 text-center text-xs" />
                    <span className="text-sm font-semibold">{String(m["Opponent"])} ({String(m["Venue"])})</span>
                  </div>
                  <span className="text-xs text-muted">{String(m["Date (ET)"])} · {String(m["Time (ET)"])}</span>
                </div>
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function MatchTable({ t }: { t: Table }) {
  return (
    <div className="max-h-[480px] overflow-auto rounded-lg border border-border">
      <table className="w-full border-collapse text-sm tabular-nums">
        <thead className="sticky top-0 bg-panel-2 text-accent-alt">
          <tr>{["GW", "Date (ET)", "Time (ET)", "Home", "Away"].map((h) => <th key={h} className="border-b border-border px-3 py-2 text-left font-semibold">{h}</th>)}</tr>
        </thead>
        <tbody>
          {t.rows.map((r, i) => (
            <tr key={i} className="border-b border-border/50">
              <td className="px-3 py-1.5">{String(r["Gameweek"])}</td>
              <td className="px-3 py-1.5">{String(r["Date (ET)"])}</td>
              <td className="px-3 py-1.5">{String(r["Time (ET)"])}</td>
              <td className="px-3 py-1.5"><span className="inline-flex items-center gap-2"><FdrBadge value={r["Home FDR"] as number} className="min-w-7 text-center text-xs" />{String(r["Home Team"])}</span></td>
              <td className="px-3 py-1.5"><span className="inline-flex items-center gap-2"><FdrBadge value={r["Away FDR"] as number} className="min-w-7 text-center text-xs" />{String(r["Away Team"])}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ByDay({ schedule }: { schedule: Page["schedule"] }) {
  return (
    <div className="space-y-4">
      {schedule.map((b) => (
        <div key={b.gw} className="space-y-2">
          <div className="inline-block rounded-lg bg-gradient-to-br from-[#37003c] to-[#5a0060] px-3.5 py-1.5 text-lg font-extrabold text-accent">Gameweek {b.gw}</div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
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
    </div>
  );
}

export default function Fixtures() {
  const [start, setStart] = useState<number | null>(null);
  const [weeks, setWeeks] = useState(6);
  const [clubs, setClubs] = useState<string[]>([]);
  const [team, setTeam] = useState<string | null>(null);
  const [view, setView] = useState<"By day" | "Table">("By day");
  const params = new URLSearchParams({ weeks: String(weeks), clubs: clubs.join(",") });
  if (start) params.set("start_gw", String(start));
  if (team) params.set("team", team);
  const q = useQuery({
    queryKey: ["fixtures", params.toString()],
    queryFn: () => get<Page>(`/api/fpl/fixtures/page?${params}`),
    placeholderData: keepPreviousData,
  });
  const toggle = (c: string) => setClubs(clubs.includes(c) ? clubs.filter((x) => x !== c) : [...clubs, c]);
  const set = (s: { start?: number; weeks?: number }) => {
    if (s.start !== undefined) setStart(s.start);
    if (s.weeks !== undefined) setWeeks(s.weeks);
  };
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <h1 className="text-3xl font-bold">📅 Club Fixtures & Difficulty (FDR)</h1>
      <QueryState q={q} loading="Loading fixtures…">{(p) => (
        <>
          <WindowBar p={p} set={set} clubs={clubs} toggle={toggle} />

          {p.deadlines ? (
            <div className="flex flex-wrap items-end gap-x-8 gap-y-2 rounded-lg border border-border px-4 py-2.5">
              <span className="text-sm font-bold">⏰ Next deadlines</span>
              <Deadline label={`GW${p.deadlines.gameweek} deadline`} value={p.deadlines.deadline} />
              <Deadline label="Draft waivers" value={p.deadlines.waivers} />
              <Deadline label="Draft trades (approval)" value={p.deadlines.trades} />
              <Deadline label="First kickoff" value={p.deadlines.kickoff} />
            </div>
          ) : <Notice kind="info" text="Could not read FPL's published deadlines." />}

          <SectionTitle>Difficulty</SectionTitle>
          <div className="space-y-1">
            <Grid g={p.grid} selected={p.team} onSelect={setTeam} />
            <Caption>Each cell is that club's fixture, filled by FPL difficulty (1 easiest → 5 hardest); — is a blank week, ×2 a double. Sorted by average difficulty over the window. Click a row to see that club's run below.</Caption>
          </div>
          {p.team && p.team_table && <ClubRun team={p.team} rows={p.team_table.rows} gws={p.grid.gws} />}

          <div className="flex items-center justify-between">
            <SectionTitle>Matches</SectionTitle>
            <Segmented options={["By day", "Table"] as const} value={view} onChange={setView} />
          </div>
          {p.schedule.length === 0 ? <Notice kind="info" text="No fixtures to show for the selected window." />
            : view === "By day" ? <ByDay schedule={p.schedule} /> : <MatchTable t={p.matches} />}
        </>
      )}</QueryState>
    </div>
  );
}
