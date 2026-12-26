/**
 * The parts both Home pages share: the week card's rows, the checklist, the
 * standings colour rules, Season Odds, the luck table and the progression
 * line chart. One copy, so Classic and Draft cannot drift apart.
 */
import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import type { Data } from "plotly.js";
import { get, type Odds, type Table, type WeekItem } from "../lib/api";
import { STATUS_STYLE } from "../lib/colors";
import { routeFor } from "../lib/pages";
import StyledTable from "./StyledTable";
import Chart from "./Chart";
import { Caption, Md, Notice, QueryState } from "./ui";

export const ACCENT = "#00ff87";
export const ACCENT_ALT = "#4ecca3";

export type ChartRow = { Team: string | number; Gameweek: number } & Record<string, unknown>;

export function Stat({ value, label, color }: { value: string; label: string; color?: string }) {
  return (
    <div>
      <div className="text-xl font-extrabold leading-tight" style={{ color }}>
        {value}
      </div>
      <div className="text-[0.72em] uppercase tracking-wide text-muted">{label}</div>
    </div>
  );
}

export function AlertRow({ item }: { item: WeekItem }) {
  const s = STATUS_STYLE[item.status] ?? STATUS_STYLE.unknown!;
  return (
    <div className="flex items-baseline gap-2 border-t border-rule py-1.5">
      <span className="text-[0.9em]">{s.icon}</span>
      <span className="min-w-[78px] text-[0.72em] font-bold uppercase tracking-wide" style={{ color: s.color }}>
        {item.pill}
      </span>
      <span className="text-[0.9em] leading-snug"><Md text={item.verdict} /></span>
    </div>
  );
}

/** Every checklist row as its own card, the status colour as a left edge. */
export function WeekChecks({ items }: { items: WeekItem[] }) {
  return (
    <div className="space-y-2">
      {items.map((i) => {
        const s = STATUS_STYLE[i.status] ?? STATUS_STYLE.unknown!;
        return (
          <div key={i.key} className="card !py-2.5" style={{ borderLeft: `4px solid ${s.color}` }}>
            <div className="flex items-baseline gap-2.5">
              <span>{s.icon}</span>
              <span className="min-w-[104px] text-[0.74em] uppercase tracking-wide text-muted">{i.title}</span>
              <span className="text-[0.95em]"><Md text={i.verdict} /></span>
            </div>
            {i.detail && <div className="mt-1 text-sm text-muted"><Md text={i.detail} /></div>}
          </div>
        );
      })}
    </div>
  );
}

/** The alert list at the top of a week card: flagged rows, or a derived
 *  all-clear. Unknown rows are flagged by the server, so an outage cannot
 *  hide under the green line. */
export function WeekAlerts({ items, stamp }: { items: WeekItem[]; stamp: string }) {
  const flagged = items.filter((i) => i.flagged);
  return (
    <>
      <div className="mb-1 flex items-baseline justify-between">
        <span className="text-[0.8em] font-bold uppercase tracking-widest" style={{ color: ACCENT }}>
          Your week
        </span>
        <span className="text-[0.78em] text-muted">{stamp}</span>
      </div>
      {flagged.length ? (
        flagged.map((i) => <AlertRow key={i.key} item={i} />)
      ) : (
        <div className="border-t border-rule pt-2 text-sm font-semibold" style={{ color: ACCENT }}>
          ✅ Nothing needs doing before the deadline.
        </div>
      )}
    </>
  );
}

/** The link that fixes a flagged row. Every page has a route; a label that
 *  matches none (a renamed page) shows as text rather than a dead link. */
export function OpenRowLink({ item, className }: { item: WeekItem; className: string }) {
  const route = routeFor(item.section, item.page);
  const label = item.page.trim();
  return route ? (
    <a href={route} className={className}>
      {label}
    </a>
  ) : (
    <span className={className}>{label}</span>
  );
}

export const ACTION_BTN =
  "flex items-center justify-center gap-1 rounded-md border border-border bg-panel px-3 py-1.5 text-sm hover:border-accent-alt disabled:opacity-50";

export function WeekUnavailable({ reason, setup }: { reason: "no_team" | "failed"; setup: string }) {
  return (
    <div className="card flex-1">
      <div className="eyebrow" style={{ color: ACCENT }}>
        Your week
      </div>
      <div className="text-sm text-muted">
        {reason === "no_team" ? setup : "Could not check your week just now — this is not an all-clear. Try Refresh."}
      </div>
    </div>
  );
}

/** An H2H standings table on a phone (Draft and Classic): who, the record, the points. */
export const STANDINGS_KEY = ["Team", "W", "D", "L", "Pts"];

export const streakCell = (v: unknown) => {
  const s = String(v ?? "-");
  const color = s.endsWith("W") ? ACCENT : s.endsWith("L") ? "#ff4757" : "#9ca3af";
  return <span style={{ color, fontWeight: 700 }}>{s}</span>;
};

export function LuckTable({ url, queryKey }: { url: string; queryKey: unknown[] }) {
  // Fetched only when chosen: replaying every fixture is the expensive half.
  const q = useQuery({
    queryKey,
    queryFn: () => get<Table>(url),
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

export function SeasonOdds({ url, queryKey }: { url: string; queryKey: unknown[] }) {
  const q = useQuery({
    queryKey,
    queryFn: () => get<Odds>(url),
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
                keyColumns: ["Title", top, "Proj Pts"],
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

export function LineChart({
  rows,
  y,
  title,
  yTitle,
  zeroLine = false,
  reversed = false,
}: {
  rows: ChartRow[];
  y: string;
  title: string;
  yTitle: string;
  zeroLine?: boolean;
  reversed?: boolean;
}) {
  const data = useMemo<Data[]>(() => {
    // One line per team, in first-appearance order -- plotly express's order.
    const byTeam = new Map<string, ChartRow[]>();
    for (const r of rows) {
      if (r[y] == null) continue;
      byTeam.set(String(r.Team), [...(byTeam.get(String(r.Team)) ?? []), r]);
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

