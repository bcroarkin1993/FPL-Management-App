/**
 * Classic Transfer Suggestions -- the ILP planner, single-swap suggestions,
 * your squad and the best targets, with a log for transfers FPL has not
 * confirmed yet. From classic/transfers_service, the module the legacy page
 * renders from; the pending log and a stated free-transfer count are the
 * same files the legacy page writes, so the two always agree.
 */
import { useEffect, useMemo, useState } from "react";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { del, get, post, put, type Table } from "../../lib/api";
import StyledTable, { pyFormats } from "../../components/StyledTable";
import { Caption, Md, Notice, SectionTitle, Segmented, Skeleton } from "../../components/ui";

type Msg = { kind: "info" | "warning" | "success" | "caption"; text: string } | null;
interface Leg { position: string; out_player: string; out_price: number; in_player: string; in_price: number; delta: number | null; delta_text: string; hit: number; rationale: string }
interface Move { position: string; out: string; in: string; out_price: number; in_price: number }
interface LookPlan { value: number; now: Move[]; next: Move[]; hits_now: number; hits_next: number; free_next: number }
interface Lookahead {
  kind: "none" | "roll" | "use"; reason?: string; headline?: string; span?: string; margin?: number | null;
  at_cap?: boolean; free_now?: number; chosen?: LookPlan; other?: LookPlan | null;
}
interface PlanView {
  kind: "none" | "baseline" | "hold" | "invalid" | "ok"; horizon?: number; n?: number; hits?: number; gain?: number;
  transfers_sub?: string; bank_before?: number; bank_after?: number; funding?: string; legs?: Leg[]; frontier?: string | null;
  lookahead?: Lookahead; gain_basis?: "vs_roll" | "vs_hold";
}
interface Suggestion {
  position: string; urgency: string; plan_status: [string, string | null] | null; score_diff: number;
  drop_full_name: string; drop_team: string; drop_price: string; drop_form: string; drop_season_pts: number | string; drop_injury: string;
  add_full_name: string; add_team: string; add_price: string; add_proj_pts: string; add_form: string; add_injury: string;
  rationale: string; add_player: string; drop_player: string; ep_next_add: number; ep_next_drop: number; ep_delta: number;
  hit_verdict: { verdict: string; verdict_color: string; display_str: string } | null;
  price_trend: { indicator: string } | null; add_ownership_pct: number;
}
interface Replacement { player: string; name: string; team: string; price: number; form: number; season_pts: number; ownership: number; summary: string[] }
interface CompareRow { player: string; name: string; team: string; position: string; price: number; form: number; season_pts: number; replacements: Replacement[] }
interface Page {
  team_name: string; gameweek: number; fdr_weeks: number; provenance: Msg;
  status: {
    free: { value: string; color: string; sub: string }; ft_source: string; ft_source_label: string; ft_source_note: string;
    ft_max: number; free_transfers: number; bank: string; squad_value: string;
    active_chip: { name: string; color: string } | null;
    chips_now: { name: string; color: string }[]; chips_later: { name: string; opens: number }[];
  };
  messages: Msg[]; ffp: Msg;
  chips: { pills: ({ label: string; state: "now"; color: string } | { label: string; state: "later"; opens: number } | { label: string; state: "used"; when: string })[]; expiry: [string, string] | null; any_available: boolean };
  blank_alert: string | null;
  planner: { w_now: number; extra_hits: number; horizon: number; no_ft: boolean; fallback: unknown[] | null; view: PlanView };
  suggestions: Suggestion[];
  pending: { element_out: number; element_in: number; event: number; out_name: string; in_name: string }[];
  log_options: { out: { id: number; label: string }[]; in: { id: number; label: string }[] };
  stats: { bank: string; squad_value: string; transfers_made: number; transfer_cost: number };
  depth: { position: string; healthy: number; doubtful: number; injured: number; total: number; level: string; count: string }[];
  squad: Table; targets: Table; position_tabs: Record<string, Table | null>; comparison: CompareRow[]; recent: Table | null;
}

const SCORE_FMT = pyFormats({ "Proj Pts": "{:.1f}", Form: "{:.1f}", "Avg FDR": "{:.2f}", "1GW": "{:.3f}", ROS: "{:.3f}", "Keep Score": "{:.3f}", "Transfer Score": "{:.3f}" });
const URGENCY: Record<string, string> = {
  URGENT: "bg-[#dc3545] text-white", "BLANK GW": "bg-[#7c3aed] text-white", "LOW PRIORITY": "bg-[#374151] text-[#9ca3af]",
  "GK CAUTION": "bg-[#b45309] text-white", "LOW DEPTH": "bg-[#ff9800] text-white",
};
const LEVEL: Record<string, string> = { Critical: "#dc3545", Low: "#ff9800", Adequate: "#4ecca3" };

function Message({ m }: { m: Msg }) {
  if (!m) return null;
  return m.kind === "caption" ? <Caption><Md text={m.text} /></Caption> : <Notice kind={m.kind} text={m.text} />;
}

function Stat({ label, value, sub, color = "#00ff87" }: { label: string; value: React.ReactNode; sub?: string; color?: string }) {
  return (
    <div className="card items-center text-center">
      <div className="text-[11px] uppercase tracking-wide text-muted">{label}</div>
      <div className="text-xl font-bold" style={{ color }}>{value}</div>
      {sub && <div className="mt-1 text-[11px] text-[#aaa]">{sub}</div>}
    </div>
  );
}

/** A range input that commits on release, so a drag runs one solve rather than twenty. */
function Slider({ label, value, min, max, step, onCommit, format = String, title }: {
  label: string; value: number; min: number; max: number; step: number; onCommit: (v: number) => void;
  format?: (v: number) => string; title?: string;
}) {
  const [v, setV] = useState(value);
  useEffect(() => setV(value), [value]);
  return (
    <label className="flex flex-col text-xs text-muted" title={title}>
      {label} <span className="text-text">{format(v)}</span>
      <input type="range" min={min} max={max} step={step} value={v} onChange={(e) => setV(Number(e.target.value))}
        onMouseUp={() => onCommit(v)} onKeyUp={() => onCommit(v)} onTouchEnd={() => onCommit(v)} className="accent-[#ff4757]" />
    </label>
  );
}

export default function Transfers() {
  const qc = useQueryClient();
  const [positions, setPositions] = useState(["GK", "DEF", "MID", "FWD"]);
  const [fdr, setFdr] = useState<number | null>(null);
  const [maxPrice, setMaxPrice] = useState(15);
  const [wNow, setWNow] = useState(40);
  const [hits, setHits] = useState(0);
  const params = `positions=${positions.join(",")}&max_price=${maxPrice}&w_now=${wNow}&extra_hits=${hits}${fdr ? `&fdr_weeks=${fdr}` : ""}`;
  const q = useQuery({
    queryKey: ["classicTransfers", params],
    queryFn: () => get<Page>(`/api/classic/transfers/page?${params}`),
    placeholderData: keepPreviousData,
  });
  const refresh = () => qc.invalidateQueries({ queryKey: ["classicTransfers"] });

  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-3xl font-bold">Transfer Suggestions</h1>
          <p className="text-sm text-muted">Find the best transfer targets based on projections, form, fixtures, and price.</p>
        </div>
        <button onClick={refresh} className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-panel" title="Reload from the FPL API">Refresh Data</button>
      </div>
      {q.isPending ? <Skeleton label="Scoring every player for your squad — about 15 seconds cold…" />
        : q.isError ? <Notice kind="warning" text={(q.error as Error).message} />
        : (
          <Body p={q.data} refresh={refresh} fetching={q.isFetching}
            filters={{ positions, setPositions, fdr: q.data.fdr_weeks, setFdr, maxPrice, setMaxPrice, wNow, setWNow, hits, setHits }} />
        )}
    </div>
  );
}

interface Filters {
  positions: string[]; setPositions: (p: string[]) => void; fdr: number; setFdr: (n: number) => void;
  maxPrice: number; setMaxPrice: (n: number) => void; wNow: number; setWNow: (n: number) => void; hits: number; setHits: (n: number) => void;
}

function Body({ p, refresh, fetching, filters: f }: { p: Page; refresh: () => void; fetching: boolean; filters: Filters }) {
  return (
    <div className={`space-y-5 ${fetching ? "opacity-70" : ""}`}>
      <Message m={p.provenance} />
      <StatusPanel p={p} refresh={refresh} />
      <details open className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer font-semibold">Filters</summary>
        <div className="mt-2 grid grid-cols-3 gap-6">
          <div className="flex flex-wrap items-center gap-1">
            <span className="mr-1 text-xs text-muted">Position Filter</span>
            {["GK", "DEF", "MID", "FWD"].map((pos) => (
              <button key={pos} onClick={() => f.setPositions(f.positions.includes(pos) ? f.positions.filter((x) => x !== pos) : [...f.positions, pos])}
                className={`rounded border px-2 py-0.5 text-xs ${f.positions.includes(pos) ? "border-accent-alt text-accent-alt" : "border-border text-muted"}`}>{pos}</button>
            ))}
          </div>
          <Slider label="FDR Lookahead (weeks)" value={f.fdr} min={1} max={8} step={1} onCommit={f.setFdr} />
          <Slider label="Max Price" value={f.maxPrice} min={5} max={15} step={0.5} onCommit={f.setMaxPrice} format={(v) => `£${v.toFixed(1)}m`} />
        </div>
        <Caption>Scores use positional percentiles (0-1) against the full FPL pool. A score of 0.85 = top 15% at this position. Weights auto-adjust by gameweek.</Caption>
      </details>
      {p.messages.map((m, i) => <Message key={i} m={m} />)}
      <Message m={p.ffp} />
      <ChipStrip chips={p.chips} />
      {p.blank_alert && <Notice kind="warning" text={p.blank_alert} />}
      <Planner p={p} f={f} />
      <hr className="border-border" />
      <Suggestions list={p.suggestions} />
      <hr className="border-border" />
      <PendingLog p={p} refresh={refresh} />
      <Squad p={p} />
      <Targets p={p} />
      <Comparison rows={p.comparison} />
      <SectionTitle>Your Recent Transfers</SectionTitle>
      {p.recent ? <StyledTable table={p.recent} opts={{ left: ["Out", "In"] }} /> : <Notice kind="info" text="No transfers found for this season." />}
    </div>
  );
}

function StatusPanel({ p, refresh }: { p: Page; refresh: () => void }) {
  const s = p.status;
  const [stated, setStated] = useState(s.free_transfers);
  useEffect(() => setStated(s.free_transfers), [s.free_transfers]);
  const save = useMutation({
    mutationFn: (count: number | null) => put("/api/classic/transfers/free-transfers", { count }),
    onSuccess: refresh,
  });
  return (
    <>
      <div className="grid grid-cols-5 gap-3">
        <Stat label="Free Transfers" value={s.free.value} color={s.free.color} sub={s.free.sub} />
        <Stat label="In the Bank" value={s.bank} />
        <Stat label="Squad Value" value={s.squad_value} />
        <Stat label="Active Chip" value={s.active_chip?.name ?? "None Active"} color={s.active_chip?.color ?? "#6b7280"} sub={s.active_chip ? "Currently active!" : undefined} />
        <div className="card items-center text-center">
          <div className="mb-2 text-[11px] uppercase tracking-wide text-muted">Chips Available</div>
          {s.chips_now.length || s.chips_later.length ? (
            <div className="flex flex-wrap justify-center gap-1">
              {s.chips_now.map((c) => <span key={c.name} className="rounded-full px-2 py-0.5 text-[11px] font-bold text-white" style={{ background: c.color }}>{c.name}</span>)}
              {s.chips_later.map((c) => <span key={c.name} className="rounded-full border border-dashed border-[#4b5563] bg-[#2d2d2d] px-2 py-0.5 text-[11px] text-[#9ca3af]">{c.name} · GW{c.opens}</span>)}
            </div>
          ) : <div className="text-xl font-bold text-[#6b7280]">All Used</div>}
        </div>
      </div>
      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer">Free transfers: {s.ft_source_label}</summary>
        <Caption>{s.ft_source_note}</Caption>
        <div className="mt-2 flex items-end gap-3">
          <label className="flex flex-col gap-1 text-xs text-muted" title="Read the number off FPL's own Transfers page and enter it here if it disagrees.">
            FPL says I have
            <input type="number" min={0} max={s.ft_max} value={stated} onChange={(e) => setStated(Number(e.target.value))}
              className="w-20 rounded border border-border bg-panel px-2 py-1 text-text" />
          </label>
          <button onClick={() => save.mutate(stated)} disabled={save.isPending} className="rounded-md border border-border px-3 py-1 hover:bg-panel">Use this number</button>
          {s.ft_source === "manual" && <button onClick={() => save.mutate(null)} disabled={save.isPending} className="rounded-md border border-border px-3 py-1 hover:bg-panel">Clear override</button>}
        </div>
      </details>
    </>
  );
}

function ChipStrip({ chips }: { chips: Page["chips"] }) {
  return (
    <details className="rounded-lg border border-border px-3 py-2 text-sm">
      <summary className="cursor-pointer">Chip Strategy</summary>
      <div className="my-2 flex flex-wrap gap-1.5">
        {chips.pills.map((c) => c.state === "now"
          ? <span key={c.label} className="rounded-full px-2.5 py-0.5 text-xs font-bold text-white" style={{ background: c.color }}>{c.label}</span>
          : c.state === "later"
            ? <span key={c.label} className="rounded-full border border-dashed border-[#4b5563] bg-[#2d2d2d] px-2.5 py-0.5 text-xs text-[#9ca3af]">{c.label} · GW{c.opens}</span>
            : <span key={c.label} className="rounded-full bg-[#2d2d2d] px-2.5 py-0.5 text-xs text-[#666]">{c.label} ({c.when})</span>)}
      </div>
      {chips.expiry && (chips.expiry[0] === "warning" ? <Notice kind="warning" text={chips.expiry[1]} /> : <Caption><Md text={chips.expiry[1]} /></Caption>)}
      {chips.any_available ? <Caption><Md text="See **🃏 Chip Strategy** for what each of these is worth in expected points, gameweek by gameweek." /></Caption>
        : <Notice kind="success" text="No chip is playable this gameweek — focus on optimizing weekly transfers." />}
    </details>
  );
}

function NextWeek({ plan, span }: { plan: LookPlan; span?: string }) {
  if (!plan.next.length) return <Caption>Nothing pencilled in for next week: the squad holds through {span}.</Caption>;
  return (
    <div className="card">
      <div className="mb-1 text-[11px] uppercase tracking-wide text-muted">
        Pencilled in for next week · {plan.free_next} free transfer{plan.free_next !== 1 ? "s" : ""}
        {plan.hits_next > 0 && <span className="ml-2 rounded-full bg-[#7f1d1d] px-2 py-0.5 text-[10px] font-bold text-[#fecaca]">HIT −{4 * plan.hits_next}</span>}
      </div>
      {plan.next.map((m, i) => (
        <div key={i} className="text-sm">
          <span className="text-muted">{m.position}</span>{"  "}
          <span className="text-[#f87171]">{m.out}</span> <span className="text-muted">£{m.out_price.toFixed(1)}m</span>
          {"  →  "}<span className="text-accent">{m.in}</span> <span className="text-muted">£{m.in_price.toFixed(1)}m</span>
        </div>
      ))}
      <div className="mt-1 text-xs text-[#aaa]">Provisional: re-solved next week on fresh projections and team news.</div>
    </div>
  );
}

function Planner({ p, f }: { p: Page; f: Filters }) {
  const v = p.planner.view;
  const free = p.status.free_transfers;
  return (
    <section className="space-y-3">
      <SectionTitle>Transfer Planner</SectionTitle>
      <Caption><Md text="The best squad reachable from yours, maximising **expected points** over this gameweek and the next two, with a fresh XI and captain each week. It plans next week too, so it knows a free transfer you do not use is banked (up to 5): holding is chosen only when it beats every move this week." /></Caption>
      <div className="grid grid-cols-3 gap-6">
        <Slider label="This Gameweek %" value={f.wNow} min={0} max={100} step={5} onCommit={f.setWNow} format={(x) => `${x}%`} />
        <Slider label="Next 3 Gameweeks % (incl. this one)" value={100 - f.wNow} min={0} max={100} step={5} onCommit={(x) => f.setWNow(100 - x)} format={(x) => `${x}%`} />
        <Slider label="Allow extra transfers (−4 each)" value={f.hits} min={0} max={2} step={1} onCommit={f.setHits}
          title="A hit is only ever proposed when it wins on points after the 4 is subtracted." />
      </div>
      <Caption><Md text={`Split: **${f.wNow}% this gameweek / ${100 - f.wNow}% next 3 gameweeks**. The two-week plan reads each gameweek's own forecast, so the split only shapes the "worth per number of transfers" line and the one-week plan used when next week's forecasts are missing (a −4 hit pays back over **${p.planner.horizon.toFixed(1)} gameweeks** there).`} /></Caption>
      {v.lookahead?.kind === "none" && <Caption>One-week plan: {v.lookahead.reason}</Caption>}
      {p.planner.fallback && <Caption>⚠️ The optimizer was unavailable, so the older percentile-based pair is used instead of the points-optimal plan.</Caption>}
      {p.planner.no_ft && <Notice kind="info" text="You have no free transfers this gameweek. Raise the slider above to see what a −4 hit would buy." />}
      {v.kind === "baseline" && <Notice kind="warning" text="Could not price your current squad, so there is nothing to compare a plan against. That usually means the squad is illegal as loaded — more than three players from one club, or a duplicated pick. Check the squad source above, or use Refresh." />}
      {v.kind === "hold" && (v.lookahead?.kind === "roll" ? (
        <>
          <Notice kind="success" text={`**Roll your transfer${free !== 1 ? "s" : ""}.** ${v.lookahead.headline}`} />
          {v.lookahead.chosen && <NextWeek plan={v.lookahead.chosen} span={v.lookahead.span} />}
        </>
      ) : <Notice kind="success" text={`**Hold your transfer${free !== 1 ? "s" : ""}.** No move improves this squad over the next ${v.horizon!.toFixed(1)} gameweeks at the current split — banking gives you a wider choice next week.`} />)}
      {v.kind === "invalid" && <Notice kind="warning" text="A transfer plan was found but did not pass its own sanity checks, so it is not being shown. The single-transfer suggestions below are unaffected." />}
      {v.kind === "ok" && (
        <>
          <div className="grid grid-cols-4 gap-3">
            <Stat label="Transfers" value={String(v.n)} color="#4ecca3" sub={v.transfers_sub} />
            {v.gain_basis === "vs_roll"
              ? <Stat label="Beats Rolling By" value={`${v.gain! >= 0 ? "+" : ""}${v.gain!.toFixed(1)} pts`} color={v.gain! > 0 ? "#00ff87" : "#f87171"} sub={`over ${v.lookahead?.span ?? `${v.horizon} GWs`}, after any hit`} />
              : <Stat label="Net Gain" value={`${v.gain! >= 0 ? "+" : ""}${v.gain!.toFixed(1)} pts`} color={v.gain! > 0 ? "#00ff87" : "#f87171"} sub={`over ${v.horizon!.toFixed(1)} GWs, after any hit`} />}
            <Stat label="Bank After" value={`£${v.bank_after!.toFixed(1)}m`} color="#e0e0e0" sub={`from £${v.bank_before!.toFixed(1)}m`} />
            <Stat label="Points Hit" value={v.hits ? `−${4 * v.hits} pts` : "None"} color={v.hits ? "#f87171" : "#6b7280"} sub={v.hits ? "already netted off above" : "within your free transfers"} />
          </div>
          <Caption><Md text={v.funding!} /></Caption>
          {v.legs!.map((leg, i) => (
            <div key={i} className="card">
              <div className="text-[11px] uppercase tracking-wide text-muted">
                Leg {i + 1} of {v.legs!.length} · {leg.position}
                {leg.hit > 0 && <span className="ml-2 rounded-full bg-[#7f1d1d] px-2 py-0.5 text-[10px] font-bold text-[#fecaca]">HIT −{4 * leg.hit}</span>}
              </div>
              <div className="flex items-center justify-between text-base font-semibold">
                <span><span className="text-[#f87171]">{leg.out_player}</span> <span className="text-muted">£{leg.out_price.toFixed(1)}m</span>
                  {"  →  "}<span className="text-accent">{leg.in_player}</span> <span className="text-muted">£{leg.in_price.toFixed(1)}m</span></span>
                <span style={{ color: (leg.delta ?? 0) >= 0 ? "#00ff87" : "#f87171" }}>{leg.delta_text}</span>
              </div>
              <div className="mt-1 text-xs text-[#aaa]">{leg.rationale}</div>
            </div>
          ))}
          {v.lookahead?.kind === "use" && v.lookahead.chosen && <NextWeek plan={v.lookahead.chosen} span={v.lookahead.span} />}
          {v.frontier && <Caption><Md text={`One-week view. ${v.frontier}`} /></Caption>}
        </>
      )}
    </section>
  );
}

function Suggestions({ list }: { list: Suggestion[] }) {
  return (
    <section className="space-y-3">
      <Caption>Individual swaps, ranked by positional percentile and filtered by the sanity veto. They answer "what single move is worth making"; the planner above answers "what set of moves".</Caption>
      <SectionTitle>Transfer Suggestions</SectionTitle>
      {!list.length ? <Notice kind="info" text="No beneficial transfers found. Your squad looks strong at all positions." /> : (
        <>
          <Caption>FPL xPts compares the two players over this gameweek alone, using FPL's own expected points. Suggestions weigh rest-of-season value too, so a move can be worth making even when it projects fewer points this week.</Caption>
          {list.map((s, i) => (
            <div key={i} className="card">
              <div className="mb-2 flex items-center justify-between">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-full bg-[#0f3460] px-3 py-0.5 text-xs font-bold">{s.position}</span>
                  {s.urgency && <span className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${URGENCY[s.urgency] ?? ""}`}>{s.urgency}</span>}
                  {s.plan_status && (s.plan_status[1]
                    ? <span className="rounded-full bg-[#1e3a5f] px-2.5 py-0.5 text-xs font-bold text-[#93c5fd]">{s.plan_status[0]}: {s.plan_status[1]}</span>
                    : <span className="rounded-full bg-[#1a472a] px-2.5 py-0.5 text-xs font-bold text-accent-alt">{s.plan_status[0]}</span>)}
                </div>
                <span className="rounded-full bg-[#1a472a] px-3 py-0.5 text-xs font-bold text-accent-alt">+{s.score_diff.toFixed(3)}</span>
              </div>
              <div className="flex items-center gap-4">
                <div className="flex-1">
                  <div className="text-xs font-bold text-[#e74c3c]">DROP</div>
                  <div className="font-bold">{s.drop_full_name} ({s.drop_team})</div>
                  <div className="text-xs text-[#999]">Price: {s.drop_price} • Form: {s.drop_form} (healthy) • Season: {s.drop_season_pts} • {s.drop_injury}</div>
                </div>
                <div className="text-2xl text-dim">→</div>
                <div className="flex-1 text-right">
                  <div className="text-xs font-bold text-accent-alt">ADD</div>
                  <div className="font-bold">{s.add_full_name} ({s.add_team})</div>
                  <div className="text-xs text-[#999]">Price: {s.add_price} • Proj: {s.add_proj_pts} • Form: {s.add_form} (healthy) • {s.add_injury}</div>
                </div>
              </div>
              <div className="mt-2 border-t border-border pt-1.5 text-xs italic text-[#aaa]">{s.rationale}</div>
              {s.hit_verdict && (
                <div className="mt-1.5 flex items-center justify-between border-t border-[#2d2d2d] pt-1.5 text-xs">
                  <span className="text-muted">FPL xPts: {s.add_player} {s.ep_next_add.toFixed(1)} vs {s.drop_player} {s.ep_next_drop.toFixed(1)} →{" "}
                    <b className={s.ep_delta >= 0 ? "text-accent-alt" : "text-[#f87171]"}>{s.ep_delta >= 0 ? "+" : "−"}{Math.abs(s.ep_delta).toFixed(1)} xPts</b> this GW</span>
                  <span className="rounded-full px-2.5 py-0.5 font-bold text-[#0d1117]" style={{ background: s.hit_verdict.verdict_color }}>
                    {s.hit_verdict.verdict}{s.hit_verdict.display_str ? `  ${s.hit_verdict.display_str}` : ""}</span>
                </div>
              )}
              <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted">
                {s.price_trend && s.price_trend.indicator !== "Stable" && <span>{s.price_trend.indicator}</span>}
                {s.add_ownership_pct > 0 && <span>Own: {s.add_ownership_pct.toFixed(1)}%</span>}
                {s.add_ownership_pct >= 20 && <span className="rounded-full bg-[#7c3aed] px-2 py-0.5 font-bold text-white">Template</span>}
                {s.add_ownership_pct > 0 && s.add_ownership_pct <= 5 && <span className="rounded-full bg-[#0891b2] px-2 py-0.5 font-bold text-white">Differential</span>}
              </div>
            </div>
          ))}
        </>
      )}
    </section>
  );
}

function PendingLog({ p, refresh }: { p: Page; refresh: () => void }) {
  const [out, setOut] = useState(p.log_options.out[0]?.id ?? 0);
  const [inn, setInn] = useState(p.log_options.in[0]?.id ?? 0);
  const [filter, setFilter] = useState("");
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);
  const log = useMutation({
    mutationFn: () => post<{ message: string }>("/api/classic/transfers/pending", { element_out: out, element_in: inn }),
    onSuccess: (r) => { setResult({ ok: true, text: r.message }); refresh(); },
    onError: (e) => setResult({ ok: false, text: (e as Error).message }),
  });
  const remove = useMutation({
    mutationFn: (id: number) => del(`/api/classic/transfers/pending/${id}`),
    onSuccess: refresh,
  });
  const ins = useMemo(() => {
    const n = filter.trim().toLowerCase();
    return n ? p.log_options.in.filter((o) => o.label.toLowerCase().includes(n)) : p.log_options.in;
  }, [p.log_options.in, filter]);
  useEffect(() => { if (ins.length && !ins.some((o) => o.id === inn)) setInn(ins[0]!.id); }, [ins, inn]);
  return (
    <section className="space-y-2">
      {p.pending.map((t) => (
        <div key={t.element_out} className="flex items-center gap-3">
          <div className="flex-1"><Notice kind="info" text={`⏳ Pending transfer applied: **${t.out_name} → ${t.in_name}** (GW${t.event}) — auto-clears once FPL confirms it after the deadline.`} /></div>
          <button onClick={() => remove.mutate(t.element_out)} className="rounded-md border border-border px-3 py-1 text-sm hover:bg-panel">Remove</button>
        </div>
      ))}
      {result && <Notice kind={result.ok ? "success" : "warning"} text={result.text} />}
      <details open={!p.pending.length} className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer font-semibold">Log a Pending Transfer</summary>
        <Caption>FPL only exposes confirmed transfers via its API (after the GW deadline). Log a transfer you've already made so the squad and suggestions update immediately.</Caption>
        <div className="mt-2 grid grid-cols-2 gap-4">
          <label className="flex flex-col gap-1 text-xs text-muted">Player Out (sorted worst → best xPts)
            <select value={out} onChange={(e) => setOut(Number(e.target.value))} className="rounded border border-border bg-panel px-2 py-1.5 text-sm text-text">
              {p.log_options.out.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">Player In (must match the position above)
            <input placeholder="Search…" value={filter} onChange={(e) => setFilter(e.target.value)} className="rounded border border-border bg-panel px-2 py-1 text-sm text-text" />
            <select value={inn} onChange={(e) => setInn(Number(e.target.value))} className="rounded border border-border bg-panel px-2 py-1.5 text-sm text-text">
              {ins.slice(0, 300).map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
            </select>
          </label>
        </div>
        <button onClick={() => log.mutate()} disabled={log.isPending || !ins.length}
          className="mt-3 rounded-md bg-[#ff4757] px-4 py-1.5 font-semibold text-white disabled:opacity-50">✅ Confirm &amp; Apply Transfer</button>
      </details>
    </section>
  );
}

function Squad({ p }: { p: Page }) {
  return (
    <section className="space-y-3">
      <h2 className="text-2xl font-bold">Your Squad — {p.team_name}</h2>
      <div className="grid grid-cols-4 gap-3">
        <Stat label="Bank" value={p.stats.bank} />
        <Stat label="Squad Value" value={p.stats.squad_value} />
        <Stat label="Transfers Made" value={String(p.stats.transfers_made)} />
        <Stat label="Transfer Cost" value={p.stats.transfer_cost ? `-${p.stats.transfer_cost} pts` : "0 pts"} color={p.stats.transfer_cost ? "#f87171" : "#00ff87"} />
      </div>
      {p.depth.length > 0 && (
        <div className="flex flex-wrap items-center gap-6 rounded-xl border border-border bg-gradient-to-br from-[#1a1a2e] to-[#16213e] px-4 py-2.5">
          <span className="text-sm font-bold text-[#aaa]">Squad Depth</span>
          {p.depth.map((d) => (
            <span key={d.position} className="flex items-center gap-1.5 text-sm">
              <b>{d.position}</b><span className="text-xs text-[#aaa]">{d.count}</span>
              {[...Array(d.healthy)].map((_, i) => <span key={`h${i}`} className="inline-block h-2 w-2 rounded-full" style={{ background: LEVEL[d.level] }} />)}
              {[...Array(d.doubtful)].map((_, i) => <span key={`d${i}`} className="inline-block h-2 w-2 rounded-full border" style={{ borderColor: LEVEL[d.level], background: `linear-gradient(90deg, ${LEVEL[d.level]} 50%, transparent 50%)` }} />)}
              {[...Array(d.injured)].map((_, i) => <span key={`i${i}`} className="inline-block h-2 w-2 rounded-full border" style={{ borderColor: LEVEL[d.level] }} />)}
              {d.level !== "Adequate" && <b className="text-xs" style={{ color: LEVEL[d.level] }}>{d.level}</b>}
            </span>
          ))}
        </div>
      )}
      <StyledTable table={p.squad} opts={{ positive: ["1GW", "ROS", "Keep Score"], format: SCORE_FMT }} />
    </section>
  );
}

function Targets({ p }: { p: Page }) {
  const tabs = Object.keys(p.position_tabs);
  const [tab, setTab] = useState(tabs[0] ?? "Goalkeepers");
  const t = p.position_tabs[tab];
  return (
    <section className="space-y-3">
      <h2 className="text-2xl font-bold">Transfer Targets</h2>
      <SectionTitle>Top Transfer Targets (All Positions)</SectionTitle>
      <StyledTable table={p.targets} opts={{ positive: ["1GW", "ROS", "Transfer Score"], format: SCORE_FMT, maxHeight: 500 }} />
      <SectionTitle>Position-Specific Targets</SectionTitle>
      <Segmented options={tabs} value={tab} onChange={setTab} />
      {t ? <StyledTable table={t} opts={{ positive: ["1GW", "ROS", "Transfer Score"], format: SCORE_FMT }} />
        : <Notice kind="info" text={`No ${tab.toLowerCase()} match your filter criteria.`} />}
    </section>
  );
}

function Comparison({ rows }: { rows: CompareRow[] }) {
  const [outKey, setOutKey] = useState(rows[0]?.player ?? "");
  const out = rows.find((r) => r.player === outKey) ?? rows[0];
  const [inKey, setInKey] = useState("");
  const inn = out?.replacements.find((r) => r.player === inKey) ?? out?.replacements[0];
  if (!out) return null;
  return (
    <section className="space-y-3">
      <h2 className="text-2xl font-bold">Transfer Comparison</h2>
      <Caption>Compare a player from your squad with potential replacements.</Caption>
      <div className="grid grid-cols-2 gap-6">
        <div className="space-y-1">
          <SectionTitle>Transfer Out</SectionTitle>
          <select value={out.player} onChange={(e) => { setOutKey(e.target.value); setInKey(""); }} className="w-full rounded border border-border bg-panel px-2 py-1.5 text-sm">
            {rows.map((r) => <option key={r.player} value={r.player}>{r.name}</option>)}
          </select>
          <div className="pt-1 font-bold">{out.name} ({out.team})</div>
          <Caption>Position: {out.position} | Price: £{out.price.toFixed(1)}m</Caption>
          <Caption>Form: {Number(out.form).toFixed(1)} | Season Pts: {out.season_pts}</Caption>
        </div>
        <div className="space-y-1">
          <SectionTitle>Transfer In</SectionTitle>
          {!out.replacements.length ? <Notice kind="warning" text="No affordable replacements found." /> : inn && (
            <>
              <select value={inn.player} onChange={(e) => setInKey(e.target.value)} className="w-full rounded border border-border bg-panel px-2 py-1.5 text-sm">
                {out.replacements.map((r) => <option key={r.player} value={r.player}>{r.name}</option>)}
              </select>
              <div className="pt-1 font-bold">{inn.name} ({inn.team})</div>
              <Caption>Position: {out.position} | Price: £{inn.price.toFixed(1)}m</Caption>
              <Caption>Form: {Number(inn.form).toFixed(1)} | Season Pts: {inn.season_pts}</Caption>
              <Caption>Ownership: {Number(inn.ownership).toFixed(1)}%</Caption>
              <div className="pt-2 text-sm font-semibold">Transfer Summary:</div>
              {inn.summary.map((l) => <Caption key={l}>{l}</Caption>)}
            </>
          )}
        </div>
      </div>
    </section>
  );
}
