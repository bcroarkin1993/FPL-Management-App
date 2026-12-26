/**
 * The Free Hit Optimizer -- the squad that maximises the starting XI's
 * expected points within your budget, for this gameweek or a later one, with
 * the bench as auto-sub cover. From
 * classic/free_hit_service, the module the legacy page renders from; a later
 * gameweek is priced from the same grid Chip Strategy values a Free Hit with.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

type Msg = { kind: "info" | "warning" | "success" | "caption"; text: string };
interface Context { budget: number; budget_source: string; gameweek: number; formations: string[]; chip_note: Msg | null }
interface Result {
  status: "ok" | "infeasible"; pool_size: number; messages: Msg[]; ffp: Msg | null;
  starter_points?: number; with_captain?: number; total_cost?: string; remaining?: string; remaining_ok?: boolean;
  formation?: string; bench_cost?: string; starters?: Table; bench?: Table; by_team?: Table; by_position?: Table;
}
interface Settings { budget: number; target_gw: number; formation: string; exclude_injured: boolean; min_chance: number }

const PTS = { "Proj Pts": (v: number) => v.toFixed(1) };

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

export default function FreeHit() {
  const q = useQuery({ queryKey: ["freeHit", "context"], queryFn: () => get<Context>("/api/classic/free-hit/context") });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">Free Hit Optimizer</h1>
        <p className="text-sm text-muted">Find the mathematically optimal squad for your Free Hit chip. Maximizes projected points for your starting XI, then picks the best bench cover the rest of the budget buys.</p>
      </div>
      <QueryState q={q} loading="Reading your budget…">{(c) => <Form c={c} />}</QueryState>
    </div>
  );
}

function Form({ c }: { c: Context }) {
  const [s, setS] = useState<Settings>({ budget: c.budget, target_gw: c.gameweek, formation: "auto", exclude_injured: true, min_chance: 75 });
  const [run, setRun] = useState<Settings | null>(null);
  const set = (patch: Partial<Settings>) => setS({ ...s, ...patch });
  return (
    <>
      {c.chip_note && <Message m={c.chip_note} />}
      <SectionTitle>Settings</SectionTitle>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-sm">
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">Total Budget (£m)</span>
          <input type="number" min={80} max={120} step={0.1} value={s.budget} onChange={(e) => set({ budget: Number(e.target.value) })}
            className="rounded border border-border bg-panel px-2 py-1" />
          <Caption>Budget {c.budget_source}</Caption>
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">Target Gameweek</span>
          <input type="number" min={c.gameweek} max={38} value={s.target_gw} onChange={(e) => set({ target_gw: Number(e.target.value) })}
            className="rounded border border-border bg-panel px-2 py-1" />
          <Caption>This gameweek uses the blended projection; a later one, Fantasy Football Pundit's forecast for it.</Caption>
        </label>
        <label className="flex flex-col gap-1" title="Auto lets the optimizer choose the best formation">
          <span className="text-xs text-muted">Formation</span>
          <select value={s.formation} onChange={(e) => set({ formation: e.target.value })} className="rounded border border-border bg-panel px-2 py-1.5">
            {c.formations.map((f) => <option key={f}>{f}</option>)}
          </select>
        </label>
      </div>
      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer">Player Filters</summary>
        <div className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-6">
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
  const params = `budget=${s.budget}&target_gw=${s.target_gw}&formation=${s.formation}&exclude_injured=${s.exclude_injured}&min_chance=${s.min_chance}`;
  const q = useQuery({ queryKey: ["freeHit", "optimise", params], queryFn: () => get<Result>(`/api/classic/free-hit/optimise?${params}`) });
  if (q.isPending) return <Skeleton label="Loading player data and solving…" />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  const r = q.data;
  return (
    <div className="space-y-4">
      {r.messages.map((m, i) => <Message key={i} m={m} />)}
      {r.ffp && <Message m={r.ffp} />}
      <Notice kind="info" text={`Player pool: ${r.pool_size} players available after filtering`} />
      {r.status === "infeasible" ? (
        <Notice kind="warning" text="Optimization failed. Try increasing your budget or changing the formation. The constraints may be too restrictive." />
      ) : (
        <>
          <Notice kind="success" text="Optimization complete!" />
          <SectionTitle>Projected Score</SectionTitle>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Card label="Starting XI Points" value={r.starter_points!.toFixed(1)} />
            <Card label="With Captain Bonus" value={r.with_captain!.toFixed(1)} />
            <Card label="Total Cost" value={r.total_cost!} color="#e0e0e0" />
            <Card label="Remaining Budget" value={r.remaining!} color={r.remaining_ok ? "#00ff87" : "#f87171"} />
          </div>
          <SectionTitle>Starting XI</SectionTitle>
          <Caption>Formation: {r.formation}</Caption>
          <StyledTable table={r.starters!} opts={{ format: PTS, left: ["Fixture"] }} />
          <SectionTitle>Bench</SectionTitle>
          <Caption>Bench cost: {r.bench_cost}</Caption>
          <StyledTable table={r.bench!} opts={{ format: PTS }} />
          <details className="rounded-lg border border-border px-3 py-2 text-sm">
            <summary className="cursor-pointer">Team Breakdown</summary>
            <StyledTable table={r.by_team!} />
          </details>
          <details className="rounded-lg border border-border px-3 py-2 text-sm">
            <summary className="cursor-pointer">Position Breakdown</summary>
            <StyledTable table={r.by_position!} />
          </details>
          <Notice kind="info" text={"**Tips:** The captain (⭐) is the highest projected scorer · bench players are the best auto-sub cover the budget left after the XI buys · try different formations to compare projected scores · check fixtures before committing."} />
        </>
      )}
    </div>
  );
}
