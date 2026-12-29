/**
 * Chip Strategy -- what to do with the chips you can play now, and a plan for
 * every copy still to come.
 *
 * Every chip has two copies a season (GW1/2-19 and GW20-38). Each number here
 * belongs to one copy and is taken only over the weeks that copy can reach:
 * the page once advised GW22 for a Free Hit that expired after GW19. The plan
 * puts each copy in its own gameweek (FPL allows one chip a week). From
 * classic/chip_service via api/routers/chips.py.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import { valueRgb } from "../../lib/colors";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, SectionTitle, Segmented } from "../../components/ui";

type Msg = { kind: "info" | "warning" | "success"; text: string };
interface Pill { chip: string; label: string; color: string; state: "available" | "later" | "used"; opens?: number; played?: string }
interface Week { gw: number; points: number | null; win: number | null; planned: boolean }
interface Card {
  key: string; chip: string; label: string; color: string; window: [number, number];
  weeks: Week[]; state: "play" | "wait" | "hold" | "skip" | "unknown"; planned?: number | null; verdict: string;
}
interface PlanWeek { gw: number; chip: string | null; label: string | null; color: string | null; points: number | null; now: boolean }
interface PlanRow {
  key: string; chip: string; label: string; color: string; window: [number, number];
  planned: number | null; points: number | null; runner_up: { gw: number; points: number } | null; note: string | null;
}
interface Cell { state: "ok" | "used" | "closed"; points?: number | null; win?: number | null; tip?: string }
interface GridRow { chip: string; label: string; color: string; cells: Record<string, Cell>; best: string; valued: boolean }
interface Badge { blank: string[]; double: string[]; mine_blank: number; mine_double: number }
interface Page {
  status: "ok" | "no_squad" | "empty_squad"; gameweek: number; reason?: string;
  clock: { headline: Msg; pills: Pill[]; cancel_note: string };
  stale_note?: string | null; horizon_warning?: string | null; gameweeks?: number[];
  decide?: { cards: Card[]; empty: string | null };
  calendar?: { weeks: PlanWeek[]; rows: PlanRow[]; wildcard: string | null };
  grid?: { rows: GridRow[]; span: [number, number] | null; win_span: [number, number] | null; badges: Record<string, Badge>; caption: string };
  solve_message?: string | null; budget_caption?: string | null;
  h2h?: { empty: string } | { table: Table; caption: string } | null;
  schedule?: { caption?: string; lines?: string[] };
}

const pct = (v: number) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(0)}%`;
const HATCH = "repeating-linear-gradient(135deg, #1f1f2b 0 6px, #262636 6px 12px)";

/** The chip's colour as a dot: several chip colours are too dark to read as
 *  text on the dark panels. */
function Dot({ color }: { color: string | null }) {
  return <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full align-middle" style={{ background: color ?? "#666" }} />;
}

function PillRow({ pills }: { pills: Pill[] }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {pills.map((p) =>
        p.state === "available" ? (
          <span key={p.chip} className="rounded-full px-3 py-1 text-xs font-bold text-white" style={{ background: p.color }}>{p.label} · now</span>
        ) : p.state === "later" ? (
          <span key={p.chip} className="rounded-full border border-dashed border-[#4b5563] bg-[#2d2d2d] px-3 py-1 text-xs text-[#9ca3af]">{p.label} · GW{p.opens}</span>
        ) : (
          <span key={p.chip} className="rounded-full bg-[#2d2d2d] px-3 py-1 text-xs text-[#666]">{p.label} ({p.played})</span>
        ))}
    </div>
  );
}

export default function ChipStrategy() {
  const q = useQuery({
    queryKey: ["chips"],
    queryFn: () => get<Page>("/api/classic/chips/page"),
  });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">🃏 Chip Strategy</h1>
        <p className="text-sm text-muted">What to do with the chips you can play now, and when to play the rest: one chip a gameweek, each valued only in the weeks it can reach.</p>
      </div>
      <QueryState q={q} loading="Valuing your chips (Free Hit and Wildcard re-solve your squad)…">{(p) => <Body p={p} />}</QueryState>
    </div>
  );
}

function Body({ p }: { p: Page }) {
  return (
    <>
      <Notice kind={p.clock.headline.kind} text={p.clock.headline.text} />
      <PillRow pills={p.clock.pills} />
      {p.stale_note && <Caption>{p.stale_note}</Caption>}
      {p.status !== "ok" ? <Notice kind="warning" text={p.reason ?? ""} /> : (
        <>
          {p.horizon_warning && <Notice kind="warning" text={p.horizon_warning} />}
          {p.solve_message && <Notice kind="warning" text={p.solve_message} />}

          <section>
            <SectionTitle>Decide now</SectionTitle>
            {p.decide?.empty ? <Notice kind="info" text={p.decide.empty} /> : (
              <div className="grid gap-3 md:grid-cols-2">
                {(p.decide?.cards ?? []).map((c) => <DecideCard key={c.key} c={c} />)}
              </div>
            )}
          </section>

          {p.calendar && <Calendar cal={p.calendar} />}

          {p.grid && p.grid.rows.length > 0 && <Grid g={p.grid} gws={p.gameweeks ?? []} h2h={!!p.h2h && "table" in p.h2h} />}

          <details className="rounded-lg border border-border px-3 py-2 text-sm">
            <summary className="cursor-pointer text-muted">Notes, head-to-head detail and fixtures</summary>
            <div className="mt-2 space-y-2">
              {p.h2h && ("empty" in p.h2h ? <Caption>{p.h2h.empty}</Caption> : (
                <>
                  <p className="font-semibold">Projected head-to-head, week by week</p>
                  <StyledTable table={p.h2h.table} opts={{
                    format: {
                      "P(win)": (v: number) => `${(v * 100).toFixed(0)}%`, You: (v: number) => v.toFixed(1),
                      Them: (v: number) => v.toFixed(1), Margin: (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}`,
                    },
                  }} />
                  <Caption><Md text={p.h2h.caption} /></Caption>
                </>
              ))}
              {p.schedule?.caption && <Caption>{p.schedule.caption}</Caption>}
              {p.schedule?.lines && p.schedule.lines.length > 0 && (
                <ul className="list-disc space-y-1 pl-5">{p.schedule.lines.map((l, i) => <li key={i}><Md text={l} /></li>)}</ul>
              )}
              {p.budget_caption && <Caption>Free Hit and Wildcard: {p.budget_caption}</Caption>}
              <Caption>{p.clock.cancel_note}</Caption>
            </div>
          </details>
        </>
      )}
    </>
  );
}

const STATE_TAG: Record<Card["state"], { text: string; cls: string }> = {
  play: { text: "Play now", cls: "bg-accent text-black" },
  wait: { text: "Wait", cls: "bg-warn text-black" },
  hold: { text: "Hold", cls: "bg-[#374151] text-text" },
  skip: { text: "No gain", cls: "bg-[#374151] text-text" },
  unknown: { text: "Not valued", cls: "bg-[#374151] text-text" },
};

function DecideCard({ c }: { c: Card }) {
  const tag = STATE_TAG[c.state];
  const top = Math.max(...c.weeks.map((w) => w.points ?? 0), 0.01);
  return (
    <div className="card gap-3" style={{ borderLeft: `4px solid ${c.color}` }}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-lg font-bold"><Dot color={c.color} />{c.label}</div>
        <div className="flex items-center gap-2 text-xs">
          <span className="text-muted">until GW{c.window[1]}</span>
          <span className={`rounded-full px-2.5 py-0.5 font-bold ${tag.cls}`}>{tag.text}</span>
        </div>
      </div>
      <div className="space-y-1.5">
        {c.weeks.map((w) => (
          <div key={w.gw} className="grid grid-cols-[3.5rem_1fr_auto] items-center gap-2 text-sm">
            <span className={w.planned ? "font-bold" : "text-muted"}>GW{w.gw}</span>
            <div className="h-5 rounded bg-[#11131c]">
              {w.points != null && (
                <div className="h-5 rounded" style={{ width: `${Math.max(2, (w.points / top) * 100)}%`, background: w.planned ? c.color : "#3b4252" }} />
              )}
            </div>
            <span className="whitespace-nowrap text-right tabular-nums">
              {w.points == null ? "—" : `${w.points.toFixed(1)} pts`}
              {w.win != null && <span className="ml-2 text-muted">{pct(w.win)} win</span>}
            </span>
          </div>
        ))}
      </div>
      <p className="text-sm leading-relaxed"><Md text={c.verdict} /></p>
    </div>
  );
}

function Calendar({ cal }: { cal: NonNullable<Page["calendar"]> }) {
  return (
    <section>
      <SectionTitle>Chip plan — one chip a gameweek</SectionTitle>
      <div className="overflow-x-auto">
        <div className="flex min-w-max gap-1.5">
          {cal.weeks.map((w) => (
            <div key={w.gw} className="w-32 rounded-md border border-border px-2 py-1.5 text-center"
              style={w.chip ? { background: `${w.color}33`, borderColor: w.color ?? undefined } : undefined}>
              <div className="text-xs text-muted">GW{w.gw}{w.now ? " · now" : ""}</div>
              <div className="truncate text-sm font-semibold">{w.label ?? "—"}</div>
              <div className="text-xs tabular-nums text-muted">{w.points != null ? `+${w.points.toFixed(1)}` : " "}</div>
            </div>
          ))}
        </div>
      </div>
      {cal.rows.length > 0 && (
        <ul className="mt-3 space-y-1.5 text-sm">
          {cal.rows.map((r) => (
            <li key={r.key} className="flex flex-wrap gap-x-2">
              <span className="font-semibold"><Dot color={r.color} />{r.label}</span>
              <span className="text-muted">GW{r.window[0]}–GW{r.window[1]}:</span>
              {r.planned != null
                ? <span>GW{r.planned} (+{(r.points ?? 0).toFixed(1)}){r.runner_up && <span className="text-muted">, then GW{r.runner_up.gw} (+{r.runner_up.points.toFixed(1)})</span>}</span>
                : <span className="text-muted">not placed</span>}
              {r.note && <span className="w-full text-xs text-muted md:w-auto">{r.note}</span>}
            </li>
          ))}
        </ul>
      )}
      {cal.wildcard && <p className="mt-2 text-sm"><Md text={cal.wildcard} /></p>}
    </section>
  );
}

function Grid({ g, gws, h2h }: { g: NonNullable<Page["grid"]>; gws: number[]; h2h: boolean }) {
  const [mode, setMode] = useState<"Points" | "Win chance">("Points");
  const win = mode === "Win chance";
  const span = win ? g.win_span : g.span;
  const cols = gws.map((n) => `GW${n}`);
  return (
    <section>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <SectionTitle>What each chip adds, week by week</SectionTitle>
        {h2h && <Segmented options={["Points", "Win chance"] as const} value={mode} onChange={setMode} />}
      </div>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-border text-muted">
              <th className="sticky left-0 bg-panel px-3 py-2 text-left font-medium">Chip</th>
              {cols.map((c) => {
                const b = g.badges[c];
                return (
                  <th key={c} className="px-3 py-2 text-right font-medium" title={b ? [b.double.length ? `Double: ${b.double.join(", ")}` : "", b.blank.length ? `Blank: ${b.blank.join(", ")}` : ""].filter(Boolean).join(" · ") : undefined}>
                    {c}
                    {b && b.double.length > 0 && <span className="ml-1 rounded bg-accent/20 px-1 text-[10px] text-accent">DGW{b.mine_double ? `·${b.mine_double}` : ""}</span>}
                    {b && b.blank.length > 0 && <span className="ml-1 rounded bg-bad/20 px-1 text-[10px] text-bad">BGW{b.mine_blank ? `·${b.mine_blank}` : ""}</span>}
                  </th>
                );
              })}
              <th className="px-3 py-2 text-right font-medium">Best</th>
            </tr>
          </thead>
          <tbody>
            {g.rows.map((r) => (
              <tr key={r.chip} className="border-b border-border/60 last:border-0">
                <td className="sticky left-0 whitespace-nowrap bg-panel px-3 py-2 font-semibold"><Dot color={r.color} />{r.label}</td>
                {cols.map((c) => {
                  const cell = r.cells[c];
                  if (!cell || cell.state !== "ok") {
                    return <td key={c} className="px-3 py-2 text-right text-dim" style={{ background: HATCH }} title={cell?.tip}>—</td>;
                  }
                  const v = win ? cell.win : cell.points;
                  const bg = v != null && span ? valueRgb(v, span[0], span[1]) : null;
                  return (
                    <td key={c} className="px-3 py-2 text-right tabular-nums" style={bg ? { background: bg, color: "#111" } : undefined}>
                      {v == null ? (r.valued ? "—" : "?") : win ? pct(v) : v.toFixed(1)}
                    </td>
                  );
                })}
                <td className="whitespace-nowrap px-3 py-2 text-right">{r.best}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Caption>{win ? "Change in your chance of winning that week's head-to-head if you play the chip. It peaks when you trail by about half the chip's gain." : g.caption} "Best" is per copy you still hold (this half · next half).</Caption>
    </section>
  );
}
