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
        <Chart height={420} modebar={false} data={POSITIONS.map((c) => ({ type: "bar", name: c, x: p.raw.rows.rows.map((r) => r.Team), y: p.raw.rows.rows.map((r) => Number(r[c])), marker: { color: POS_COLOUR[c] } }) as Data)}
          layout={{ barmode: "stack", title: { text: "Points by position, by team" }, legend: { orientation: "h", y: 1.08, x: 1, xanchor: "right" }, xaxis: { tickangle: -35, automargin: true }, yaxis: { title: { text: "Points" } }, margin: { t: 60, l: 60, r: 10, b: 40 } }} />
        <Chart height={420} modebar={false} data={[{ type: "pie", labels: POSITIONS, values: totals, marker: { colors: POSITIONS.map((c) => POS_COLOUR[c]) }, textinfo: "label+percent", hole: 0.45, sort: false }]}
          layout={{ title: { text: "League-wide share" }, showlegend: false, margin: { t: 60, l: 10, r: 10, b: 10 } }} />
      </div>
    </div>
  );
}

/** Each team's gameweek scores as a box, best median first. */
export function ScoreBoxes({ scores, title = "Scoring distribution by team" }: { scores: Record<string, number[]>; title?: string }) {
  const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); const m = Math.floor(s.length / 2); return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2; };
  const teams = Object.keys(scores).sort((a, b) => median(scores[b]!) - median(scores[a]!));
  return <Chart height={420} modebar={false} data={teams.map((t) => ({ type: "box", name: t, y: scores[t], boxpoints: "all", jitter: 0.4, pointpos: 0, marker: { size: 4 } }) as Data)}
    layout={{ title: { text: title }, showlegend: false, xaxis: { tickangle: -35, automargin: true }, yaxis: { title: { text: "Gameweek points" } }, margin: { t: 60, l: 60, r: 10, b: 40 } }} />;
}

export interface Series { team: string; x: number[]; y: number[]; extra?: number[] }

/** One line per team, with the series' last value labelled at its end. */
export function TeamLines({ series, title, yTitle, reversed, label = true, hover }: { series: Series[]; title: string; yTitle: string; reversed?: boolean; label?: boolean; hover?: string }) {
  const maxX = Math.max(0, ...series.flatMap((s) => s.x));
  return <Chart height={480} modebar={false} data={series.map((s) => ({ type: "scatter", mode: "lines+markers", name: s.team, x: s.x, y: s.y, customdata: s.extra, line: { width: 2.5 }, marker: { size: 5 },
    hovertemplate: hover ?? `<b>${s.team}</b><br>GW %{x}: %{y}<extra></extra>` }) as Data)}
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
          hovertemplate: "%{y}: %{x:.1f}<extra></extra>" }]} layout={{ title: { text: "Bench management score" }, margin: { t: 50, l: 10, r: 10, b: 40 }, yaxis: { automargin: true } }} />
      </div>
      <Caption>How well each manager picks his XI: points left on the bench each week against the best legal XI, and how strong the bench was to begin with.</Caption>
    </div>
  );
}
