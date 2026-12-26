/**
 * The Initial Squad Optimizer -- the season-opening fifteen, built in
 * expected points per gameweek from the preseason season rankings, the GW1
 * projection and the opening fixtures, with the captain inside the objective.
 * From classic/initial_squad_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { fdrCells } from "../../components/fdr";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

type Msg = { kind: "info" | "warning" | "success" | "caption"; text: string };
interface Defaults {
  budget: number; horizon: number; formations: string[]; w_season: number; w_opening: number;
  bench_weight: number; fixture_tilt: number; captain_multiplier: number; captain_effective_multiplier: number;
  season_url: string; gw1_url: string; ffp_url: string;
}
interface Result {
  status: "ok" | "infeasible"; messages: Msg[]; sources: Table; degraded_warning: string | null;
  after_sources: Msg[]; opening_gw: number;
  xi_exp_pts?: number; captain?: string; total_cost?: string; remaining?: string; remaining_ok?: boolean;
  formation?: string; issues?: string[]; starters?: Table; bench?: Table; fdr?: Table | null;
  by_team?: Table; by_position?: Table;
}
interface Settings {
  budget: number; horizon: number; formation: string; w_season: number; bench_weight: number;
  exclude_dead_weight: boolean; exclude_injured: boolean; min_chance: number; season_url: string; gw1_url: string;
}

const SCORE_FMT: Record<string, (v: number) => string> = {
  Season: (v) => v.toFixed(2), Week1: (v) => v.toFixed(2), Fixture: (v) => v.toFixed(2),
  Score: (v) => v.toFixed(2), "Exp Pts/GW": (v) => v.toFixed(2), "GW1 Proj": (v) => v.toFixed(1),
};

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

/** Coloured by each player's place among his own position across the pool
 *  (the hidden `_ratio`), not among the fifteen shown. */
function SquadTable({ t }: { t: Table }) {
  const ratio = t.columns.includes("_ratio");
  return <StyledTable table={t} opts={{
    format: SCORE_FMT, positive: ["Exp Pts/GW"],
    ...(ratio ? { colourBy: { "Exp Pts/GW": "_ratio" }, range: { "Exp Pts/GW": [0, 1] as [number, number] } } : {}),
  }} />;
}

export default function InitialSquad() {
  const q = useQuery({ queryKey: ["initialSquad", "defaults"], queryFn: () => get<Defaults>("/api/classic/initial-squad/defaults") });
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">🆕 Initial Squad Optimizer</h1>
        <p className="text-sm text-muted">Build your season-opening 15-man squad by trading <b>season-long value</b> against a <b>fast start</b> — the GW1 projection with opening-fixture ease. Players are ranked by expected points per gameweek, so a premium has to out-score its price tag, and captaincy is part of that maths rather than assigned after the fact.</p>
      </div>
      <QueryState q={q} loading="Loading…">{(d) => <Form d={d} />}</QueryState>
    </div>
  );
}

function Form({ d }: { d: Defaults }) {
  const [s, setS] = useState<Settings>({
    budget: d.budget, horizon: d.horizon, formation: "auto", w_season: d.w_season, bench_weight: d.bench_weight,
    exclude_dead_weight: true, exclude_injured: true, min_chance: 75, season_url: d.season_url, gw1_url: d.gw1_url,
  });
  const [run, setRun] = useState<Settings | null>(null);
  const set = (patch: Partial<Settings>) => setS({ ...s, ...patch });
  const input = "rounded border border-border bg-panel px-2 py-1";
  return (
    <>
      <SectionTitle>Settings</SectionTitle>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-sm">
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">Total Budget (£m)</span>
          <input type="number" min={80} max={120} step={0.1} value={s.budget} onChange={(e) => set({ budget: Number(e.target.value) })} className={input} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-muted" title="How many opening gameweeks count toward the Fixture Score">
          Opening Fixture Horizon (GWs) <span className="text-text">{s.horizon}</span>
          <input type="range" min={1} max={5} value={s.horizon} onChange={(e) => set({ horizon: Number(e.target.value) })} className="accent-[#ff4757]" />
        </label>
        <label className="flex flex-col gap-1" title="Auto lets the optimizer choose the best formation">
          <span className="text-xs text-muted">Formation</span>
          <select value={s.formation} onChange={(e) => set({ formation: e.target.value })} className={`${input} py-1.5`}>
            {d.formations.map((f) => <option key={f}>{f}</option>)}
          </select>
        </label>
      </div>

      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer">Advanced — Scoring Weights & Filters</summary>
        <Caption>One trade-off: season-long quality versus a fast start. Defaults to {d.w_season}/{d.w_opening} — a season-opening squad is a hold-for-many-weeks decision, so pedigree should lead.</Caption>
        <div className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-6">
          <label className="flex flex-col text-xs text-muted" title="Rotowire's season-long Top 400 — value over all 38 gameweeks.">
            Season-Long Weight (%) <span className="text-text">{s.w_season}</span>
            <input type="range" min={0} max={100} step={5} value={s.w_season} onChange={(e) => set({ w_season: Number(e.target.value) })} className="accent-[#ff4757]" />
          </label>
          <label className="flex flex-col text-xs text-muted" title="Rotowire's GW1 projection, scaled by how kind the opening fixtures are.">
            Fast Start Weight (%) <span className="text-text">{100 - s.w_season}</span>
            <input type="range" min={0} max={100} step={5} value={100 - s.w_season} onChange={(e) => set({ w_season: 100 - Number(e.target.value) })} className="accent-[#ff4757]" />
          </label>
        </div>
        <Caption>Split: <b>{s.w_season}% season-long / {100 - s.w_season}% fast start</b> — the two always total 100%. Fast start = GW1 projection adjusted by opening fixtures (±{Math.round(d.fixture_tilt * 100)}% per FDR point away from average).</Caption>
        <label className="mt-2 flex flex-col text-xs text-muted" title="How much bench players' score counts toward the objective. Raise it if you want a Bench-Boost-ready squad.">
          Bench Weight <span className="text-text">{s.bench_weight.toFixed(2)}</span>
          <input type="range" min={0} max={0.5} step={0.05} value={s.bench_weight} onChange={(e) => set({ bench_weight: Number(e.target.value) })} className="w-1/2 accent-[#ff4757]" />
        </label>
        <Caption>Captaincy is fixed, not adjustable: your captain scores {d.captain_multiplier}x, so the optimizer values him at {d.captain_effective_multiplier.toFixed(2)}x — slightly above {d.captain_multiplier}x because Triple Captain can be played twice a season.</Caption>
        <div className="mt-3 text-xs font-semibold text-muted">Player Filters</div>
        <label className="mt-1 flex items-center gap-2" title="Skip players in neither the season rankings nor the GW1 table — no evidence they will ever score.">
          <input type="checkbox" checked={s.exclude_dead_weight} onChange={(e) => set({ exclude_dead_weight: e.target.checked })} /> Avoid players with no points appeal
        </label>
        <div className="mt-1 grid grid-cols-1 md:grid-cols-2 gap-6">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={s.exclude_injured} onChange={(e) => set({ exclude_injured: e.target.checked })} /> Exclude injured/doubtful players
          </label>
          <label className="flex flex-col text-xs text-muted">
            Min chance of playing (%) <span className="text-text">{s.min_chance}</span>
            <input type="range" min={0} max={100} step={25} value={s.min_chance} disabled={!s.exclude_injured}
              onChange={(e) => set({ min_chance: Number(e.target.value) })} className="accent-[#ff4757]" />
          </label>
        </div>
      </details>

      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer">Data URLs</summary>
        <Caption>Rotowire's season-long Top 400 and GW1 rankings, plus FFP for start likelihood and its own GW1 projection. The Rotowire article slugs aren't auto-discoverable, so update them here each preseason.</Caption>
        <label className="mt-2 flex flex-col gap-1">
          <span className="text-xs text-muted">Season rankings article URL</span>
          <input value={s.season_url} onChange={(e) => set({ season_url: e.target.value })} className={input} />
        </label>
        <label className="mt-2 flex flex-col gap-1">
          <span className="text-xs text-muted">GW1 rankings article URL</span>
          <input value={s.gw1_url} onChange={(e) => set({ gw1_url: e.target.value })} className={input} />
        </label>
        <p className="mt-2"><b>Fantasy Football Pundit</b> — start likelihood and a second GW1 projection · <a className="text-accent underline" href={d.ffp_url} target="_blank" rel="noreferrer">open the Points Predictor</a></p>
        <Caption>Read from FFP's own site (its published spreadsheet is the fallback), so there is no URL to update here.</Caption>
      </details>

      <hr className="border-border" />
      <button onClick={() => setRun({ ...s })} className="rounded-md bg-[#ff4757] px-4 py-2 font-semibold text-white">Build Optimal Squad</button>
      {run && <Results s={run} />}
    </>
  );
}

function Results({ s }: { s: Settings }) {
  const p = new URLSearchParams({
    budget: String(s.budget), horizon: String(s.horizon), formation: s.formation, w_season: String(s.w_season),
    bench_weight: String(s.bench_weight), exclude_dead_weight: String(s.exclude_dead_weight),
    exclude_injured: String(s.exclude_injured), min_chance: String(s.min_chance),
    season_url: s.season_url, gw1_url: s.gw1_url,
  }).toString();
  const q = useQuery({ queryKey: ["initialSquad", "build", p], queryFn: () => get<Result>(`/api/classic/initial-squad/build?${p}`) });
  if (q.isPending) return <Skeleton label="Loading player data, projections and fixtures, then solving…" />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  const r = q.data;
  return (
    <div className="space-y-4">
      {r.messages.map((m, i) => <Message key={i} m={m} />)}
      <SectionTitle>Data Sources</SectionTitle>
      <StyledTable table={r.sources} opts={{ sortable: false }} />
      {r.degraded_warning && <Notice kind="warning" text={r.degraded_warning} />}
      {r.after_sources.map((m, i) => <Message key={i} m={m} />)}
      {r.status === "infeasible" ? (
        <Notice kind="warning" text="Optimization failed. Try increasing your budget or changing the formation. The constraints may be too restrictive." />
      ) : (
        <>
          <Notice kind="success" text="Squad built!" />
          {(r.issues ?? []).map((t, i) => <Notice key={i} kind="warning" text={t} />)}
          <SectionTitle>Squad Summary</SectionTitle>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Card label="Starting XI" value={`${r.xi_exp_pts!.toFixed(1)} pts/GW`} />
            <Card label="Captain" value={r.captain!} color="#f0c419" />
            <Card label="Total Cost" value={r.total_cost!} color="#e0e0e0" />
            <Card label="Remaining Budget" value={r.remaining!} color={r.remaining_ok ? "#00ff87" : "#f87171"} />
          </div>
          <SectionTitle>Starting XI</SectionTitle>
          <Caption>Formation: {r.formation} | Captain: {r.captain}</Caption>
          <SquadTable t={r.starters!} />
          <SectionTitle>Bench</SectionTitle>
          <SquadTable t={r.bench!} />
          <SectionTitle>Opening Fixture Difficulty (Squad Teams)</SectionTitle>
          <Caption>Difficulty of each squad team's opening fixtures, easiest first. 1 = easiest, 5 = hardest.</Caption>
          {r.fdr ? <StyledTable table={r.fdr} opts={{ cell: fdrCells(r.fdr.columns, ["Avg FDR"]) }} />
            : <Notice kind="info" text="FDR data not available for the selected horizon." />}
          <details className="rounded-lg border border-border px-3 py-2 text-sm">
            <summary className="cursor-pointer">Team Breakdown</summary>
            <StyledTable table={r.by_team!} />
          </details>
          <details className="rounded-lg border border-border px-3 py-2 text-sm">
            <summary className="cursor-pointer">Position Breakdown</summary>
            <StyledTable table={r.by_position!} />
          </details>
          <Notice kind="info" text={"**Tips:** Season/Week1/Fixture scores are positional percentiles (0-1) — 0.85 means top 15% at that position · the captain is chosen by the optimizer itself and counted at his real worth (double, plus the two Triple Captains) — which is what makes one standout premium worth buying · raise the Fast Start weight to lean harder into a strong opening fixture run · treat this as a strong starting point, not a final answer."} />
        </>
      )}
    </div>
  );
}
