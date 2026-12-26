/**
 * Sections both League Analysis pages share: the points-by-position table and
 * charts, the scoring box plot, a per-team line chart, and the league bench
 * table. Shared so the Draft and Classic pages cannot drift apart.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { Data } from "plotly.js";
import { get, type Row, type Table } from "../lib/api";
import StyledTable from "./StyledTable";
import Chart from "./Chart";
import { Caption, Notice, Segmented, Skeleton } from "./ui";
import { POS_COLOUR, Stat } from "./team";

const POSITIONS = ["GK", "DEF", "MID", "FWD"];

/** A loading wrapper for a tab whose data is its own (slow) request. */
export function Lazy<T>({ url, queryKey, label, children }: { url: string; queryKey: unknown[]; label: string; children: (d: T) => React.ReactNode }) {
  const q = useQuery({ queryKey, queryFn: () => get<T>(url) });
  if (q.isPending) return <Skeleton label={label} />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  return <>{children(q.data)}</>;
}

interface PosView { rows: Table; average: Row }
export interface Positions { raw: PosView; pct: PosView }

/** Above the league average shades green, below it red, against the row's own
 *  column -- so a GK figure is judged against other GK figures. */
function vsAverage(v: number, avg: number, lo: number, hi: number) {
  if (v > avg && hi > avg) return `color-mix(in srgb, #4ade80 ${Math.round(Math.min(1, (v - avg) / (hi - avg)) * 100)}%, #9ca3af)`;
  if (v < avg && lo < avg) return `color-mix(in srgb, #f87171 ${Math.round(Math.min(1, (avg - v) / (avg - lo)) * 100)}%, #9ca3af)`;
  return "#9ca3af";
}

export function PointsByPosition({ p }: { p: Positions | null }) {
  const [mode, setMode] = useState<"Points" | "Share of team total">("Points");
  if (!p) return <Caption>No position data yet.</Caption>;
  const v = mode === "Points" ? p.raw : p.pct;
  const unit = mode === "Points" ? "" : "%";
  const rows = v.rows.rows;
  const range = (c: string) => { const xs = rows.map((r) => Number(r[c])); return [Math.min(...xs), Math.max(...xs)]; };
  const totals = POSITIONS.map((c) => p.raw.rows.rows.reduce((s, r) => s + Number(r[c]), 0));
  return (
    <div className="space-y-4">
      <Segmented options={["Points", "Share of team total"] as const} value={mode} onChange={setMode} />
      <div className="overflow-auto rounded-lg border border-border">
        <table className="w-full text-sm">
          <thead><tr className="bg-panel-2 text-accent-alt">{["Team", ...POSITIONS, "Total"].map((c) => <th key={c} className={`px-3 py-2 ${c === "Team" ? "text-left" : "text-center"}`}>{c}</th>)}</tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className="border-t border-border/60">
                <td className="px-3 py-1.5 font-semibold">{String(r.Team)}</td>
                {POSITIONS.map((c) => { const [lo, hi] = range(c); return (
                  <td key={c} className="px-3 py-1.5 text-center font-semibold" style={{ color: vsAverage(Number(r[c]), Number(v.average[c]), lo!, hi!) }}>{Number(r[c]).toFixed(mode === "Points" ? 0 : 1)}{unit}</td>); })}
                <td className="px-3 py-1.5 text-center">{Number(r.Total).toFixed(mode === "Points" ? 0 : 0)}{unit}</td>
              </tr>
            ))}
            <tr className="border-t-2 border-accent bg-panel-2 font-bold text-accent">
              <td className="px-3 py-1.5">League average</td>
              {POSITIONS.map((c) => <td key={c} className="px-3 py-1.5 text-center">{Number(v.average[c]).toFixed(1)}{unit}</td>)}
              <td className="px-3 py-1.5 text-center">{Number(v.average.Total).toFixed(mode === "Points" ? 1 : 0)}{unit}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <Caption>Green is above the league average for that position, red below it.</Caption>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Chart height={420} modebar={false} data={POSITIONS.map((c) => ({ type: "bar", name: c, x: p.raw.rows.rows.map((r) => r.Team), y: p.raw.rows.rows.map((r) => Number(r[c])), marker: { color: POS_COLOUR[c] },
          customdata: p.raw.rows.rows.map((r) => [Number(r.Total) ? (100 * Number(r[c])) / Number(r.Total) : 0]),
          hovertemplate: `<b>%{x}</b><br>${c}: %{y:,} pts (%{customdata[0]:.0f}% of total)<extra></extra>` }) as Data)}
          layout={{ barmode: "stack", hovermode: "closest", title: { text: "Points by Position by Team" }, legend: { orientation: "h", y: 1.08, x: 1, xanchor: "right" }, xaxis: { tickangle: -35, automargin: true }, yaxis: { title: { text: "Points" } }, margin: { t: 60, l: 60, r: 10, b: 40 } }} />
        <Chart height={420} modebar={false} data={[{ type: "pie", labels: POSITIONS, values: totals, marker: { colors: POSITIONS.map((c) => POS_COLOUR[c] ?? "#888") }, textinfo: "label+percent", hole: 0.45, sort: false,
          hovertemplate: "<b>%{label}</b><br>%{value:,} pts (%{percent})<extra></extra>" }]}
          layout={{ title: { text: "League-wide Share by Position" }, showlegend: false, margin: { t: 60, l: 10, r: 10, b: 10 } }} />
      </div>
    </div>
  );
}

export interface Score { pts: number; gw: number; opp?: string }

/** Each team's gameweek scores as a box, best median first. Tooltips are per
 *  score -- points, gameweek and, where known, the opponent -- because the
 *  team is already on the axis and the box's own summary tooltip repeated it. */
export function ScoreBoxes({ scores, title = "Scoring Distribution by Team" }: { scores: Record<string, Score[]>; title?: string }) {
  const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); const m = Math.floor(s.length / 2); return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2; };
  const pts = (t: string) => scores[t]!.map((s) => s.pts);
  const teams = Object.keys(scores).sort((a, b) => median(pts(b)) - median(pts(a)));
  const hasOpp = teams.some((t) => scores[t]!.some((s) => s.opp));
  return <Chart height={420} modebar={false} data={teams.map((t) => ({ type: "box", name: t, y: pts(t), boxpoints: "all", jitter: 0.4, pointpos: 0, marker: { size: 5 },
    hoveron: "points", customdata: scores[t]!.map((s) => [s.gw, s.opp ?? ""]),
    hovertemplate: hasOpp ? "<b>%{y} pts</b><br>GW%{customdata[0]} vs %{customdata[1]}<extra></extra>" : "<b>%{y} pts</b><br>GW%{customdata[0]}<extra></extra>" }) as Data)}
    layout={{ title: { text: title }, showlegend: false, hovermode: "closest", xaxis: { tickangle: -35, automargin: true }, yaxis: { title: { text: "Gameweek points" } }, margin: { t: 60, l: 60, r: 10, b: 40 } }} />;
}

export interface Series { team: string; x: number[]; y: number[]; extra?: number[] }

/** One line per team, with the series' last value labelled at its end. */
/** ``hover`` builds each team's tooltip: the team in bold, then what the
 *  point means (Plotly fills ``%{x}``, ``%{y}`` and ``%{customdata}`` from the
 *  series' ``extra``). Nearest point only -- a unified hover over a dozen
 *  lines is a wall of names. */
export function TeamLines({ series, title, yTitle, reversed, label = true, hover }: { series: Series[]; title: string; yTitle: string; reversed?: boolean; label?: boolean; hover?: (team: string) => string }) {
  const maxX = Math.max(0, ...series.flatMap((s) => s.x));
  return <Chart height={480} modebar={false} data={series.map((s) => ({ type: "scatter", mode: "lines+markers", name: s.team, x: s.x, y: s.y, customdata: s.extra, line: { width: 2.5 }, marker: { size: 5 },
    hovertemplate: hover ? hover(s.team) : `<b>${s.team}</b><br>GW%{x}: %{y:,}<extra></extra>` }) as Data)}
    layout={{ title: { text: title }, hovermode: "closest", legend: { orientation: "h", y: -0.18, x: 0.5, xanchor: "center" },
      xaxis: { title: { text: "Gameweek" }, dtick: 1, range: label ? [0.5, maxX + 2.5] : undefined }, yaxis: { title: { text: yTitle }, autorange: reversed ? "reversed" : true, automargin: true },
      annotations: label ? series.map((s) => ({ x: s.x[s.x.length - 1], y: s.y[s.y.length - 1], text: ` ${s.team}`, showarrow: false, xanchor: "left", font: { size: 10, color: "#e0e0e0" } })) : [],
      margin: { t: 60, l: 70, r: 20, b: 40 } }} />;
}

interface BenchRow { Team: string; "Bench Mgmt Score": number; "Selection %": number; "Bench Strength": number; "Avg Bench/GW": number; "Total Pts Lost": number; "Avg Lost/GW": number; "Worst GW": string }

export function LeagueBench({ rows }: { rows: BenchRow[] }) {
  if (!rows.length) return <Caption>Not enough data for bench analysis.</Caption>;
  const best = (k: keyof BenchRow) => rows.reduce((a, b) => (Number(b[k]) > Number(a[k]) ? b : a));
  const sorted = [...rows].sort((a, b) => a["Bench Mgmt Score"] - b["Bench Mgmt Score"]);
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-3 gap-2">
        <Stat label="Best bench manager" value={best("Bench Mgmt Score").Team} sub={`score ${best("Bench Mgmt Score")["Bench Mgmt Score"]}`} />
        <Stat label="Strongest bench" value={best("Avg Bench/GW").Team} colour="#60a5fa" sub={`${best("Avg Bench/GW")["Avg Bench/GW"]} pts/GW on the bench`} />
        <Stat label="Best selector" value={best("Selection %").Team} sub={`${best("Selection %")["Selection %"]}% selection accuracy`} />
      </div>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <StyledTable table={{ columns: ["Rank", "Team", "Bench Mgmt Score", "Selection %", "Bench Strength", "Avg Bench/GW", "Total Pts Lost", "Avg Lost/GW", "Worst GW"],
          rows: rows.map((r, i) => ({ Rank: i + 1, ...r })) as never }}
          opts={{ positive: ["Bench Mgmt Score", "Selection %", "Bench Strength"], negative: ["Total Pts Lost"], format: { "Avg Bench/GW": (v) => v.toFixed(1), "Avg Lost/GW": (v) => v.toFixed(1), "Selection %": (v) => `${v.toFixed(1)}%`, "Bench Mgmt Score": (v) => v.toFixed(1), "Bench Strength": (v) => v.toFixed(1) } }} />
        <Chart height={Math.max(320, rows.length * 34)} modebar={false} data={[{ type: "bar", orientation: "h", y: sorted.map((r) => r.Team), x: sorted.map((r) => r["Bench Mgmt Score"]), marker: { color: "#00ff87" },
          customdata: sorted.map((r) => [r["Selection %"], r["Bench Strength"], r["Total Pts Lost"]]),
          hovertemplate: "<b>%{y}</b><br>Score %{x:.1f} · selection %{customdata[0]:.0f}%<br>Bench strength %{customdata[1]:.1f} · %{customdata[2]} pts left on the bench<extra></extra>" }]} layout={{ title: { text: "Bench Management Score" }, margin: { t: 50, l: 10, r: 10, b: 40 }, yaxis: { automargin: true } }} />
      </div>
      <Caption>How well each manager picks his XI: points left on the bench each week against the best legal XI, and how strong the bench was to begin with.</Caption>
    </div>
  );
}

/** A diverging fill read the way a spreadsheet heatmap is: a pale neutral at
 *  ``mid``, deepening to dark green above it and dark red below it, so a
 *  darker green is always a stronger one. (The first version ran the other
 *  way -- a dark neutral brightening outward -- and a faint green tint over
 *  the dark page read as *dark*, i.e. strong, when it meant barely above
 *  even.) */
type RGB = [number, number, number];
const NEUTRAL: RGB = [222, 226, 230];
// Three stops each way -- pale, a clear mid tint, deep -- so the middle of
// the scale is a recognisable light green or red rather than a muddy blend
// of grey and the deep end.
const GREENS: RGB[] = [NEUTRAL, [134, 239, 172], [34, 197, 94], [20, 83, 45]];
const REDS: RGB[] = [NEUTRAL, [252, 165, 165], [239, 68, 68], [127, 29, 29]];
function reach(v: number, mid: number, spread: number, below: number) {
  return Math.max(-1, Math.min(1, (v - mid) / (v >= mid ? spread : below)));
}
function ramp(stops: RGB[], k: number): RGB {
  const x = k * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  return stops[i]!.map((c, j) => Math.round(c + (stops[i + 1]![j]! - c) * f)) as RGB;
}
export function divergingFill(v: number, mid: number, spread: number, below = spread): string {
  if (!Number.isFinite(v) || spread <= 0 || below <= 0) return "transparent";
  // Each side has its own reach, so the best value is the darkest green and
  // the worst the darkest red even when they are unequally far from ``mid``.
  const t = reach(v, mid, spread, below);
  const c = ramp(t >= 0 ? GREENS : REDS, Math.abs(t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/** Dark text on the pale end of the scale, white on the deep end. */
export function fillText(v: number, mid: number, spread: number, below = spread): string {
  if (!Number.isFinite(v) || spread <= 0 || below <= 0) return "#e0e0e0";
  return Math.abs(reach(v, mid, spread, below)) > 0.7 ? "#ffffff" : "#111827";
}

export function FillLegend({ low, high }: { low: string; high: string }) {
  return (
    <div className="flex items-center gap-2 text-xs text-muted">
      <span>{low}</span>
      <span className="h-2.5 w-40 rounded" style={{ background: `linear-gradient(90deg, ${divergingFill(-1, 0, 1)}, ${divergingFill(0, 0, 1)}, ${divergingFill(1, 0, 1)})` }} />
      <span>{high}</span>
    </div>
  );
}

export interface H2HCell { w: number; d: number; l: number; games: number; pf: number; pa: number }
export interface H2HGrid { teams: string[]; cells: Record<string, Record<string, H2HCell>> }
const H2H_VIEWS = ["Record (W-D-L)", "Average score", "Average margin"] as const;

/** Head-to-head as a heat grid, from the row team's side, with an "All"
 *  column for the row team's record or average against everybody. */
export function H2HGridView({ g }: { g: H2HGrid }) {
  const [view, setView] = useState<(typeof H2H_VIEWS)[number]>("Record (W-D-L)");
  const sum = (a: H2HCell[]) => a.reduce((x, c) => ({ w: x.w + c.w, d: x.d + c.d, l: x.l + c.l, games: x.games + c.games, pf: x.pf + c.pf, pa: x.pa + c.pa }), { w: 0, d: 0, l: 0, games: 0, pf: 0, pa: 0 });
  // The record shades by net wins, so 2-0-0 is stronger than 1-0-0 (both
  // would be +1.0 a game).
  const value = (c: H2HCell) => view === "Record (W-D-L)" ? c.w - c.l : view === "Average score" ? c.pf / c.games : (c.pf - c.pa) / c.games;
  const text = (c: H2HCell) => view === "Record (W-D-L)" ? `${c.w}-${c.d}-${c.l}` : view === "Average score" ? (c.pf / c.games).toFixed(1) : `${c.pf - c.pa >= 0 ? "+" : ""}${((c.pf - c.pa) / c.games).toFixed(1)}`;
  const all = Object.fromEntries(g.teams.map((t) => [t, sum(Object.values(g.cells[t] ?? {}))]));
  const cellVals = g.teams.flatMap((t) => Object.values(g.cells[t] ?? {}).filter((c) => c.games).map(value));
  const mid = view === "Average score" ? (cellVals.reduce((a, b) => a + b, 0) / Math.max(1, cellVals.length)) : 0;
  const order = [...g.teams].sort((a, b) => value(all[b]!) - value(all[a]!));
  // The All column has its own scale: a pair can be +1.0 a game (2-0-0), so
  // on the cells' scale even the league's best overall record barely coloured.
  const allVals = g.teams.map((t) => value(all[t]!));
  const allMid = view === "Average score" ? allVals.reduce((a, b) => a + b, 0) / Math.max(1, allVals.length) : 0;
  const allUp = Math.max(1e-9, ...allVals.map((v) => v - allMid));
  const allDown = Math.max(1e-9, ...allVals.map((v) => allMid - v));
  const up = Math.max(1e-9, ...cellVals.map((v) => v - mid));
  const down = Math.max(1e-9, ...cellVals.map((v) => mid - v));
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented options={H2H_VIEWS} value={view} onChange={setView} />
        <FillLegend low={view === "Average score" ? "below average" : "losing"} high={view === "Average score" ? "above average" : "winning"} />
      </div>
      <div className="overflow-auto rounded-lg border border-border">
        <table className="w-full text-sm">
          <thead><tr className="bg-panel-2 text-accent-alt">
            <th className="px-3 py-2 text-left">vs →</th>
            {order.map((t) => <th key={t} className="px-2 py-2 text-center text-xs font-semibold">{t}</th>)}
            <th className="border-l-2 border-border px-3 py-2 text-center">All</th>
          </tr></thead>
          <tbody>
            {order.map((row) => (
              <tr key={row} className="border-t border-border/50">
                <td className="whitespace-nowrap px-3 py-1.5 font-semibold">{row}</td>
                {order.map((col) => {
                  const c = g.cells[row]?.[col];
                  if (row === col) return <td key={col} className="bg-[#111] px-2 py-1.5 text-center text-muted">·</td>;
                  if (!c || !c.games) return <td key={col} className="px-2 py-1.5 text-center text-muted">—</td>;
                  return <td key={col} title={`${row} v ${col}: ${c.w}W ${c.d}D ${c.l}L over ${c.games}, averaging ${(c.pf / c.games).toFixed(1)}–${(c.pa / c.games).toFixed(1)}`}
                    className="whitespace-nowrap px-2 py-1.5 text-center font-semibold tabular-nums" style={{ background: divergingFill(value(c), mid, up, down), color: fillText(value(c), mid, up, down) }}>{text(c)}</td>;
                })}
                <td className="border-l-2 border-border px-3 py-1.5 text-center font-bold tabular-nums" style={{ background: divergingFill(value(all[row]!), allMid, allUp, allDown), color: fillText(value(all[row]!), allMid, allUp, allDown) }}>{text(all[row]!)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Caption>{view === "Record (W-D-L)" ? "Each cell is the row team's record against the column team, green for winning it, red for losing it."
        : view === "Average score" ? `The row team's average score against the column team, green above the league's average match score (${mid.toFixed(1)}), red below it. Averages, not totals: some pairs have met more often than others.`
        : "How much the row team has won or lost by against the column team, on average per meeting."} Teams are ordered by their overall figure; the All column is shaded against the other teams' overall figures. Hover a cell for the full record.</Caption>
    </div>
  );
}
