/**
 * Player Statistics -- the advanced stats table (presets, columns, filters),
 * leader charts and the expected-vs-actual scatter, and the set-piece
 * takers. Each tab is its own query, so a tab costs nothing until opened.
 * From fpl/player_stats_service, the module the legacy page renders from.
 */
import { useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import type { Data } from "plotly.js";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Notice, QueryState, SectionTitle, Segmented, Skeleton } from "../../components/ui";

interface Col { key: string; label: string; high_is_good: boolean | null; format: string; category: string }
interface Meta { columns: Col[]; presets: Record<string, string[]>; descriptions: Record<string, string>; positions: string[]; teams: string[] }
interface TableResp { table: Table | null; positive?: string[]; negative?: string[]; formats?: Record<string, string> }
interface Charts { goals: Table; assists: Table; clean_sheets: Table; xgi: Table; points: Table; colors: Record<string, string> }
interface Duty { name: string; pos: string; pts: number | null; doubtful: boolean; order: number }
interface SetPieces { grid: { team: string; duties: Record<string, Duty | null> }[]; table: Table | null; teams: string[]; positions: string[] }

const TABS = ["Advanced Stats", "Charts", "Set Pieces"] as const;

/** Squad order, wherever positions are listed. */
const POSITION_ORDER = ["GKP", "DEF", "MID", "FWD"];
const byPosition = (ps: string[]) => [...ps].sort((a, b) => POSITION_ORDER.indexOf(a) - POSITION_ORDER.indexOf(b));
const POS_COLOURS: Record<string, string> = { GKP: "#f0c419", DEF: "#38bdf8", MID: "#00ff87", FWD: "#ff4757" };
/** A marker label: the surname, which is what a reader scans for. */
const surname = (name: string) => name.split(" ").slice(-1)[0] ?? name;

/** The legacy format kinds as functions. */
function formatter(kind: string): ((v: number) => string) | undefined {
  if (kind === "text") return undefined;
  if (kind === "price") return (v) => `£${v.toFixed(1)}m`;
  if (kind === ",d") return (v) => Math.round(v).toLocaleString();
  const m = kind.match(/^(\+)?\.(\d)f$/);
  if (m) return (v) => (m[1] && v >= 0 ? "+" : "") + v.toFixed(Number(m[2]));
  return undefined;
}

function ordinal(n: number) {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th";
  return `${n}${s}`;
}

/** A toggleable chip list, all on by default. */
function Chips({ label, options: raw, value, onChange }: { label: string; options: string[]; value: string[]; onChange: (v: string[]) => void }) {
  const options = byPosition(raw);
  const on = value.length ? value : options;
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-xs">
      <span className="text-muted">{label}</span>
      {options.map((o) => {
        const active = on.includes(o);
        return (
          <button key={o} onClick={() => {
            const next = active ? on.filter((x) => x !== o) : [...on, o];
            onChange(next.length === options.length ? [] : next);
          }} className={`rounded-full border px-2.5 py-0.5 ${active ? "border-accent text-accent" : "border-border text-muted"}`}>{o}</button>
        );
      })}
    </div>
  );
}

function TeamPicker({ teams, value, onChange, label = "Teams" }: { teams: string[]; value: string[]; onChange: (v: string[]) => void; label?: string }) {
  return (
    <details className="relative text-xs">
      <summary className="cursor-pointer rounded border border-border px-3 py-1.5 text-muted">{label}: <span className="text-text">{value.length ? `${value.length} selected` : "all"}</span></summary>
      <div className="absolute z-20 mt-1 grid w-80 max-md:fixed max-md:inset-x-3 max-md:w-auto grid-cols-2 gap-x-3 gap-y-0.5 rounded-lg border border-border bg-panel p-3">
        {teams.map((t) => (
          <label key={t} className="flex items-center gap-1.5">
            <input type="checkbox" checked={value.includes(t)} onChange={() => onChange(value.includes(t) ? value.filter((x) => x !== t) : [...value, t])} /> {t}
          </label>
        ))}
        {value.length > 0 && <button onClick={() => onChange([])} className="col-span-2 mt-1 text-left text-accent">Clear — show all</button>}
      </div>
    </details>
  );
}

// ---------------------------------------------------------------- Advanced
function Advanced({ meta }: { meta: Meta }) {
  const [preset, setPreset] = useState("Essential");
  const [columns, setColumns] = useState<string[]>(meta.presets["Essential"] ?? []);
  const [minMinutes, setMinMinutes] = useState(90);
  const [positions, setPositions] = useState<string[]>([]);
  const [teams, setTeams] = useState<string[]>([]);
  const choosePreset = (p: string) => { setPreset(p); if (meta.presets[p]) setColumns(meta.presets[p]!); };
  const params = new URLSearchParams({ columns: columns.join(","), min_minutes: String(minMinutes), positions: positions.join(","), teams: teams.join(",") });
  const q = useQuery({ queryKey: ["playerStats", "table", params.toString()], queryFn: () => get<TableResp>(`/api/fpl/player-stats/table?${params}`), placeholderData: keepPreviousData, enabled: columns.length > 0 });
  const byCategory = useMemo(() => {
    const out: Record<string, Col[]> = {};
    for (const c of meta.columns) (out[c.category] ??= []).push(c);
    return out;
  }, [meta.columns]);
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-6">
        <label className="flex flex-col gap-1 text-xs text-muted">Column preset
          <select value={preset} onChange={(e) => choosePreset(e.target.value)} className="rounded border border-border bg-panel px-2 py-1.5 text-sm text-text">
            {["Custom", ...Object.keys(meta.presets)].map((p) => <option key={p}>{p}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-muted">Min minutes
          <input type="number" min={0} max={3500} step={90} value={minMinutes} onChange={(e) => setMinMinutes(Number(e.target.value))} className="w-24 rounded border border-border bg-panel px-2 py-1 text-sm text-text" />
        </label>
        <Chips label="Positions" options={meta.positions} value={positions} onChange={setPositions} />
        <TeamPicker teams={meta.teams} value={teams} onChange={setTeams} />
      </div>
      {meta.descriptions[preset] && <Caption>{meta.descriptions[preset]}</Caption>}
      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer">Columns ({columns.length})</summary>
        <div className="mt-2 grid grid-cols-2 gap-3 md:grid-cols-4">
          {Object.entries(byCategory).map(([cat, cols]) => (
            <div key={cat}>
              <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">{cat}</div>
              {cols.map((c) => (
                <label key={c.key} className="flex items-center gap-1.5 text-xs">
                  <input type="checkbox" checked={columns.includes(c.key)} onChange={() => {
                    setPreset("Custom");
                    setColumns(columns.includes(c.key) ? columns.filter((x) => x !== c.key) : [...columns, c.key]);
                  }} /> {c.label}
                </label>
              ))}
            </div>
          ))}
        </div>
      </details>
      {columns.length === 0 ? <Notice kind="warning" text="Select at least one column to display." />
        : q.isPending ? <Skeleton label="Building the table…" />
        : q.isError ? <Notice kind="warning" text={(q.error as Error).message} />
        : !q.data.table ? <Notice kind="info" text="No players match the current filters." />
        : (
          <>
            <StyledTable table={q.data.table} opts={{
              positive: q.data.positive, negative: q.data.negative, maxHeight: 640,
              format: Object.fromEntries(Object.entries(q.data.formats ?? {}).flatMap(([k, f]) => { const fn = formatter(f); return fn ? [[k, fn]] : []; })),
            }} />
            <Caption>{q.data.table.rows.length} players. Click a column heading to sort.</Caption>
          </>
        )}
    </div>
  );
}

// ---------------------------------------------------------------- Charts
function leaderChart(t: Table, title: string, label: string, colors: Record<string, string>): { data: Data[]; layout: object } {
  const rows = [...t.rows].reverse();
  return {
    data: [{
      type: "bar", orientation: "h", y: rows.map((r) => String(r.player)), x: rows.map((r) => r.value as number),
      // An outline, so a club whose colour is near-black (Newcastle) still
      // draws a visible bar on the dark chart.
      marker: { color: rows.map((r) => colors[String(r.team_name)] ?? "#00ff87"), line: { color: "#6b7280", width: 1 } },
      text: rows.map((r) => String(r.value)), textposition: "outside", cliponaxis: false, textfont: { color: "#ffffff" },
      customdata: rows.map((r) => String(r.team_name)),
      hovertemplate: `<b>%{y}</b><br>%{customdata}<br>${label}: %{x}<extra></extra>`,
    } as Data],
    // automargin sizes the left margin to the longest name, which a fixed
    // margin cut off ("Dominic Calvert-Lewin").
    layout: { title: { text: title, font: { size: 16 } }, margin: { l: 10, r: 36, t: 46, b: 30 }, showlegend: false,
      yaxis: { automargin: true, tickfont: { size: 12 } }, xaxis: { gridcolor: "#2a2a3e", rangemode: "tozero" } },
  };
}

function ChartsTab({ meta }: { meta: Meta }) {
  const [topN, setTopN] = useState(10);
  const [positions, setPositions] = useState<string[]>([]);
  const [cs, setCs] = useState<string[]>([]);
  const [teams, setTeams] = useState<string[]>([]);
  const params = new URLSearchParams({ top_n: String(topN), positions: positions.join(","), cs_positions: (cs.length ? cs : ["GKP", "DEF"]).join(","), teams: teams.join(",") });
  const q = useQuery({ queryKey: ["playerStats", "charts", params.toString()], queryFn: () => get<Charts>(`/api/fpl/player-stats/charts?${params}`), placeholderData: keepPreviousData });
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-6">
        <label className="flex flex-col text-xs text-muted">Players shown <span className="text-text">{topN}</span>
          <input type="range" min={5} max={20} value={topN} onChange={(e) => setTopN(Number(e.target.value))} className="accent-[#ff4757]" />
        </label>
        <Chips label="Positions" options={meta.positions} value={positions} onChange={setPositions} />
        <Chips label="Clean sheets" options={["GKP", "DEF"]} value={cs} onChange={setCs} />
        <TeamPicker teams={meta.teams} value={teams} onChange={setTeams} label="Teams (scatter and spread)" />
      </div>
      <QueryState q={q} loading="Loading charts…">{(c) => {
        // One range for both axes, tight to the data: from zero, and with a
        // forced square aspect, the axis ran to 15+ and every dot bunched in
        // one corner with its labels on top of each other.
        const vals = c.xgi.rows.flatMap((r) => [r.expected_goal_involvements as number, r.actual_goal_involvements as number]);
        const lo = vals.length ? Math.max(0, Math.floor(Math.min(...vals) - 1)) : 0;
        const scatterMax = vals.length ? Math.ceil(Math.max(...vals) + 1) : 1;
        const scatterLo = lo;
        const posColours = POS_COLOURS;
        const byPos = (rows: Table["rows"]) => byPosition(meta.positions).map((p) => [p, rows.filter((r) => r.position_abbrv === p)] as const);
        // Height follows the number of players, so 20 bars are not squashed.
        const barHeight = 90 + topN * 30;
        // The spread covers players who have played: unused backups at 0
        // points pulled the goalkeeper median to zero.
        const played = c.points.rows.filter((r) => (r.minutes as number) > 0);
        return (
          <>
            <div className="grid grid-cols-1 gap-3 xl:grid-cols-3">
              {([["goals", "🏆 Top Goal Scorers", "Goals"], ["assists", "🎯 Top Assist Providers", "Assists"], ["clean_sheets", "🧤 Clean Sheet Leaders", "Clean sheets"]] as const).map(([k, title, label]) => {
                const fig = leaderChart(c[k], title, label, c.colors);
                return <Chart key={k} data={fig.data} layout={fig.layout} height={barHeight} modebar={false} />;
              })}
            </div>
            <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
              <Chart height={460} data={[
                ...byPos(c.xgi.rows).filter(([, rows]) => rows.length).map(([p, rows]) => ({
                  type: "scatter", mode: "text+markers", name: p,
                  textposition: "top center", texttemplate: rows.map((r) => surname(String(r.player))), textfont: { size: 10, color: "#e0e0e0" },
                  x: rows.map((r) => r.expected_goal_involvements as number), y: rows.map((r) => r.actual_goal_involvements as number),
                  text: rows.map((r) => `<b>${r.player}</b><br>${r.team_name} · ${p}<br>xGI ${(r.expected_goal_involvements as number).toFixed(2)} · actual ${r.actual_goal_involvements}<br>${r.total_points} pts`),
                  hovertemplate: "%{text}<extra></extra>",
                  marker: { color: posColours[p] ?? "#00ff87", opacity: 0.85, size: rows.map((r) => Math.max(8, Math.sqrt(r.total_points as number) * 2.4)) },
                } as Data)),
                { type: "scatter", mode: "lines", x: [scatterLo, scatterMax], y: [scatterLo, scatterMax], line: { color: "#6b7280", dash: "dash", width: 1 }, hoverinfo: "skip", showlegend: false } as Data,
              ]} modebar={false} layout={{
                title: { text: "Expected vs Actual Goal Involvements", font: { size: 16 } },
                legend: { orientation: "h", y: 1.08, x: 0 }, margin: { l: 60, r: 20, t: 70, b: 50 },
                xaxis: { range: [scatterLo, scatterMax], dtick: 1, title: { text: "Expected (xGI)" }, gridcolor: "#2a2a3e" },
                yaxis: { range: [scatterLo, scatterMax], dtick: 1, title: { text: "Actual (goals + assists)" }, gridcolor: "#2a2a3e" },
                annotations: [{ x: scatterLo + (scatterMax - scatterLo) * 0.12, y: scatterLo + (scatterMax - scatterLo) * 0.12, text: "xGI = actual", showarrow: false, xanchor: "left", yanchor: "top", font: { color: "#9aa0a6", size: 10 } }],
              }} />
              <Chart height={460} modebar={false} data={byPos(played).map(([p, rows]) => ({
                type: "box", name: p, x: rows.map(() => p), y: rows.map((r) => r.total_points as number), marker: { color: posColours[p] ?? "#00ff87" },
                text: rows.map((r) => `${r.player} (${r.team_name})`), hovertemplate: "%{text}: %{y} pts<extra></extra>", boxpoints: "outliers",
              } as Data))} layout={{ title: { text: "Total Points by Position", font: { size: 16 } }, showlegend: false, xaxis: { type: "category" }, yaxis: { title: { text: "Total points" }, gridcolor: "#2a2a3e" } }} />
            </div>
            <Caption>Above the dashed line a player is out-scoring his chances; below it he is due a correction. Marker size is total points. The points spread covers the {played.length} players who have played this season.</Caption>
          </>
        );
      }}</QueryState>
    </div>
  );
}

// ---------------------------------------------------------------- Set pieces
function SetPiecesTab() {
  const [teams, setTeams] = useState<string[]>([]);
  const [positions, setPositions] = useState<string[]>([]);
  const params = new URLSearchParams({ teams: teams.join(","), positions: positions.join(",") });
  const q = useQuery({ queryKey: ["playerStats", "setPieces", params.toString()], queryFn: () => get<SetPieces>(`/api/fpl/player-stats/set-pieces?${params}`), placeholderData: keepPreviousData });
  return (
    <QueryState q={q} loading="Loading set-piece takers…">{(s) => s.grid.length === 0 ? <Notice kind="info" text="No set piece taker data available." /> : (
      <div className="space-y-3">
        <Caption>Players assigned penalty, corner or free-kick duties in FPL. Order is priority: 1st is the primary taker.</Caption>
        <SectionTitle>Primary takers</SectionTitle>
        <div className="overflow-auto rounded-lg border border-border">
          <table className="w-full border-collapse text-sm">
            <thead className="bg-panel-2 text-accent-alt">
              <tr>{["Team", "Penalties", "Corners", "Free Kicks"].map((h) => <th key={h} className="border-b border-border px-3 py-2 text-left font-semibold">{h}</th>)}</tr>
            </thead>
            <tbody>
              {s.grid.map((row) => (
                <tr key={row.team} className="border-b border-border/50 odd:bg-panel">
                  <td className="px-3 py-1.5 font-bold">{row.team}</td>
                  {["Penalties", "Corners", "Free Kicks"].map((d) => {
                    const t = row.duties[d];
                    return (
                      <td key={d} className="px-3 py-1.5">
                        {!t ? <span className="text-muted">—</span> : (
                          <>
                            {t.name}{t.doubtful && <span className="ml-1 text-[#e67e22]" title="Doubtful">⚠</span>}
                            <span className="ml-1 text-xs text-muted">({t.pos}, {t.pts ?? "—"} pts)</span>
                            {t.order > 1 && <span className="ml-1 text-xs text-[#f1c40f]" title={`Normally ${ordinal(t.order)}; promoted because the taker above is unavailable`}>(was {ordinal(t.order)})</span>}
                          </>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <SectionTitle>All set-piece takers</SectionTitle>
        <div className="flex flex-wrap items-end gap-6">
          <Chips label="Positions" options={s.positions} value={positions} onChange={setPositions} />
          <TeamPicker teams={s.teams} value={teams} onChange={setTeams} />
        </div>
        {!s.table ? <Notice kind="info" text="No players match the current filters." /> : (
          <StyledTable table={s.table} opts={{
            positive: ["Pts", "Form", "Goals", "Assists", "xG"], negative: ["Pen Miss"], maxHeight: 600,
            format: { Pts: (v) => v.toFixed(0), Form: (v) => v.toFixed(1), Goals: (v) => v.toFixed(0), Assists: (v) => v.toFixed(0), xG: (v) => v.toFixed(2), Price: (v) => `£${v.toFixed(1)}m`, "Pen Miss": (v) => v.toFixed(0) },
          }} />
        )}
      </div>
    )}</QueryState>
  );
}

export default function PlayerStats() {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Advanced Stats");
  const meta = useQuery({ queryKey: ["playerStats", "meta"], queryFn: () => get<Meta>("/api/fpl/player-stats/meta") });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">📊 Player Statistics</h1>
        <p className="text-sm text-muted">Season stats for every FPL player: advanced table, leaders and set-piece duties.</p>
      </div>
      <Segmented options={TABS} value={tab} onChange={setTab} />
      <QueryState q={meta} loading="Loading players…">{(m) =>
        tab === "Advanced Stats" ? <Advanced meta={m} /> : tab === "Charts" ? <ChartsTab meta={m} /> : <SetPiecesTab />}
      </QueryState>
    </div>
  );
}
