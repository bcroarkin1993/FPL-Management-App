/**
 * The Wildcard Optimizer -- the fifteen that maximise expected points over a
 * 3-6 gameweek horizon with the XI and captain picked afresh each week, so a
 * bench player is valued only for the weeks he would start.
 * From classic/wildcard_service, the module the legacy page renders from.
 * This week is the engine's blend; later weeks are Fantasy Football Pundit's
 * forecast for each gameweek, the grid Chip Strategy and Free Hit use too.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Cell, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

type Msg = { kind: "info" | "warning" | "success" | "caption"; text: string };
interface Context { budget: number; budget_source: string; bench_weight: number; gameweek: number; formations: string[]; chip_note: Msg | null }
interface Result {
  status: "ok" | "infeasible"; pool_size: number; data_sources: string; first_gw: number; last_gw: number;
  messages: Msg[]; ffp: Msg | null;
  starter_points?: number; cap_bonus?: number; bench_points?: number; total_with_captain?: number;
  total_cost?: string; remaining?: string; remaining_ok?: boolean; formation?: string; captain_display?: string;
  gw_cols?: string[]; bench_cost?: string; fdr_available?: boolean;
  starters?: Table; bench?: Table; weeks?: Table; fdr?: Table | null; by_team?: Table; by_position?: Table;
}
interface Settings {
  budget: number; horizon: number; formation: string; bench_weight: number; exclude_injured: boolean; min_chance: number;
}

/** The legacy heatmap's five levels, 1 (easiest) to 5. */
const FDR_BG: Record<number, string> = { 1: "#00c853", 2: "#86efac", 3: "#ffc107", 4: "#ff9800", 5: "#dc3545" };

function FdrCell({ v }: { v: Cell }) {
  if (typeof v !== "number") return <span className="text-muted">—</span>;
  const level = Math.max(1, Math.min(5, Math.round(v)));
  return (
    <span className="inline-block min-w-8 rounded px-2 py-0.5 font-semibold"
      style={{ background: FDR_BG[level], color: level >= 5 ? "#fff" : "#111" }}>{v.toFixed(0)}</span>
  );
}

function Message({ m }: { m: Msg }) {
  return m.kind === "caption" ? <Caption><Md text={m.text} /></Caption> : <Notice kind={m.kind} text={m.text} />;
}

function Card({ label, value, color = "#00ff87" }: { label: string; value: string; color?: string }) {
  return (
    <div className="card items-center text-center">
      <div className="text-[11px] uppercase tracking-wide text-muted">{label}</div>
      <div className="text-2xl font-bold" style={{ color }}>{value}</div>
    </div>
  );
}

export default function Wildcard() {
  const q = useQuery({ queryKey: ["wildcard", "context"], queryFn: () => get<Context>("/api/classic/wildcard/context") });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">Wildcard Optimizer</h1>
        <p className="text-sm text-muted">Find the mathematically optimal 15-player squad for your Wildcard chip. Optimizes across multiple gameweeks, picking the best XI and captain each week.</p>
      </div>
      <QueryState q={q} loading="Reading your budget…">{(c) => <Form c={c} />}</QueryState>
    </div>
  );
}

function Form({ c }: { c: Context }) {
  const [s, setS] = useState<Settings>({ budget: c.budget, horizon: 4, formation: "auto", bench_weight: c.bench_weight, exclude_injured: true, min_chance: 75 });
  const [run, setRun] = useState<Settings | null>(null);
  const set = (patch: Partial<Settings>) => setS({ ...s, ...patch });
  return (
    <>
      {c.chip_note && <Message m={c.chip_note} />}
      <SectionTitle>Settings</SectionTitle>
      <div className="grid grid-cols-3 gap-6 text-sm">
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">Total Budget (£m)</span>
          <input type="number" min={80} max={120} step={0.1} value={s.budget} onChange={(e) => set({ budget: Number(e.target.value) })}
            className="rounded border border-border bg-panel px-2 py-1" />
          <Caption>Budget {c.budget_source}</Caption>
        </label>
        <label className="flex flex-col gap-1 text-xs text-muted" title="Number of gameweeks to optimize for">
          Optimization Horizon (GWs) <span className="text-text">{s.horizon} — GW{c.gameweek}–GW{c.gameweek + s.horizon - 1}</span>
          <input type="range" min={3} max={6} value={s.horizon} onChange={(e) => set({ horizon: Number(e.target.value) })} className="accent-[#ff4757]" />
        </label>
        <label className="flex flex-col gap-1" title="Auto lets the optimizer choose the best formation">
          <span className="text-xs text-muted">Formation</span>
          <select value={s.formation} onChange={(e) => set({ formation: e.target.value })} className="rounded border border-border bg-panel px-2 py-1.5">
            {c.formations.map((f) => <option key={f}>{f}</option>)}
          </select>
        </label>
      </div>
      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer">Advanced Settings</summary>
        <div className="mt-2 grid grid-cols-2 gap-6">
          <label className="flex flex-col text-xs text-muted" title="The XI is picked each gameweek, so a bench player already counts in the weeks he starts. This is how much his points count in the weeks he is benched — cover for a starter who does not play.">
            Auto-sub insurance <span className="text-text">{s.bench_weight.toFixed(2)}</span>
            <input type="range" min={0} max={0.3} step={0.05} value={s.bench_weight}
              onChange={(e) => set({ bench_weight: Number(e.target.value) })} className="accent-[#ff4757]" />
          </label>
        </div>
        <div className="mt-3 text-xs font-semibold text-muted">Player Filters</div>
        <div className="mt-1 grid grid-cols-2 gap-6">
          <label className="flex items-center gap-2" title="Filter out players with injury news or low chance of playing">
            <input type="checkbox" checked={s.exclude_injured} onChange={(e) => set({ exclude_injured: e.target.checked })} /> Exclude injured/doubtful players
          </label>
          <label className="flex flex-col text-xs text-muted" title="Only include players with at least this chance of playing">
            Min chance of playing (%) <span className="text-text">{s.min_chance}</span>
            <input type="range" min={0} max={100} step={25} value={s.min_chance} disabled={!s.exclude_injured}
              onChange={(e) => set({ min_chance: Number(e.target.value) })} className="accent-[#ff4757]" />
          </label>
        </div>
      </details>
      <hr className="border-border" />
      <button onClick={() => setRun({ ...s })} className="rounded-md bg-[#ff4757] px-4 py-2 font-semibold text-white">Calculate Optimal Squad</button>
      {run && <Results s={run} />}
    </>
  );
}

function Results({ s }: { s: Settings }) {
  const params = `budget=${s.budget}&horizon=${s.horizon}&formation=${s.formation}&bench_weight=${s.bench_weight}` +
    `&exclude_injured=${s.exclude_injured}&min_chance=${s.min_chance}`;
  const q = useQuery({ queryKey: ["wildcard", "optimise", params], queryFn: () => get<Result>(`/api/classic/wildcard/optimise?${params}`) });
  if (q.isPending) return <Skeleton label="Loading player data, projections and fixtures, then solving…" />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  const r = q.data;
  const fmt: Record<string, (v: number) => string> = { Total: (v) => v.toFixed(1) };
  for (const c of r.gw_cols ?? []) fmt[c] = (v) => v.toFixed(1);
  const fdrCells: Record<string, (v: Cell) => React.ReactNode> = {};
  for (const c of r.fdr?.columns ?? []) if (c !== "Team") fdrCells[c] = (v) => <FdrCell v={v} />;
  return (
    <div className="space-y-4">
      {r.messages.map((m, i) => <Message key={i} m={m} />)}
      {r.ffp && <Message m={r.ffp} />}
      <Notice kind="info" text={`Player pool: ${r.pool_size} players | Data: ${r.data_sources} | Horizon: GW${r.first_gw}-GW${r.last_gw}`} />
      {r.status === "infeasible" ? (
        <Notice kind="warning" text="Optimization failed. Try increasing your budget or changing the formation. The constraints may be too restrictive." />
      ) : (
        <>
          <Notice kind="success" text="Optimization complete!" />
          <SectionTitle>Projected Score</SectionTitle>
          <div className="grid grid-cols-4 gap-3">
            <Card label="Starting XI Points" value={r.starter_points!.toFixed(1)} />
            <Card label="Captain Bonus" value={`+${r.cap_bonus!.toFixed(1)}`} />
            <Card label="Left on the Bench" value={r.bench_points!.toFixed(1)} color="#e0e0e0" />
            <Card label="Total (with Cap)" value={r.total_with_captain!.toFixed(1)} />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <Card label="Total Cost" value={r.total_cost!} color="#e0e0e0" />
            <Card label="Remaining Budget" value={r.remaining!} color={r.remaining_ok ? "#00ff87" : "#f87171"} />
          </div>
          <SectionTitle>Starting XI</SectionTitle>
          <Caption>{r.gw_cols![0]} — Formation: {r.formation} | Captain: {r.captain_display} · Starts counts the gameweeks of the horizon each player is in the best XI.</Caption>
          <StyledTable table={r.starters!} opts={{ format: fmt, positive: ["Total"] }} />
          <SectionTitle>Bench</SectionTitle>
          <Caption>{r.gw_cols![0]} bench cost: {r.bench_cost}</Caption>
          <StyledTable table={r.bench!} opts={{ format: fmt }} />
          <SectionTitle>Week by Week</SectionTitle>
          <Caption>The XI and captain are chosen afresh each gameweek — this is how the lineup changes from the first week. Points include the captain's extra copy.</Caption>
          <StyledTable table={r.weeks!} opts={{ format: { "XI Pts": (v) => v.toFixed(1) }, left: r.weeks!.columns.filter((c) => c.startsWith("Changes")) }} />
          <SectionTitle>Fixture Difficulty (Squad Teams)</SectionTitle>
          {!r.fdr_available ? <Notice kind="info" text="FDR data not available." />
            : r.fdr ? <StyledTable table={r.fdr} opts={{ cell: fdrCells }} />
            : <Notice kind="warning" text="No FDR data available for the selected horizon." />}
          <details className="rounded-lg border border-border px-3 py-2 text-sm">
            <summary className="cursor-pointer">Team Breakdown</summary>
            <StyledTable table={r.by_team!} />
          </details>
          <details className="rounded-lg border border-border px-3 py-2 text-sm">
            <summary className="cursor-pointer">Position Breakdown</summary>
            <StyledTable table={r.by_position!} />
          </details>
          <Notice kind="info" text={"**Tips:** The XI and captain are picked each gameweek, so a second keeper or a fifth defender is valued only for the weeks his fixture beats a starter's — an elite starter gets a cheap backup, two mid-price keepers only with complementary fixtures · weeks after this one use Fantasy Football Pundit's forecast for each gameweek, so fixtures are priced in · try different horizons to see how fixture swings affect the picks · auto-sub insurance values bench points in weeks a player is benched, for a starter who does not play."} />
        </>
      )}
    </div>
  );
}
