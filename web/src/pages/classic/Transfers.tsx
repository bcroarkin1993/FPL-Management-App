/**
 * Classic Transfers -- verdict first. The top panel is the two-period plan
 * (this week's moves, next week's pencilled in, the gain over rolling); the
 * single swaps, your squad, targets, a comparison and the pending log sit in
 * tabs below it. Everything comes from classic/transfers_service, the module
 * the legacy page renders from; the pending log and a stated free-transfer
 * count are the same files the legacy page writes, so the two always agree.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { del, get, post, put, type Table } from "../../lib/api";
import { fold } from "../../lib/search";
import StyledTable, { pyFormats } from "../../components/StyledTable";
import { Caption, Md, Notice, SectionTitle, Segmented, Skeleton } from "../../components/ui";
import {
  BigFigure, Chip, Choice, GHOST_BTN, Gain, MoveLine, PageHeader, PRIMARY_BTN, QUIET_BTN,
  StatPair, StatusStrip, Stepper, Tabs, VerdictPanel, type Note, type Tone,
} from "../../components/decision";

type Msg = { kind: "info" | "warning" | "success" | "caption"; text: string } | null;
interface Leg {
  position: string; out_player: string; out_price: number; in_player: string; in_price: number;
  delta: number | null; delta_text: string; hit: number; rationale: string; out_id: number | null; in_id: number | null;
  outlook: LegOutlook | null;
}
/** What a move adds to the team's points in each gameweek of the plan's window. */
interface Outlook {
  weeks: { gw: number; gain: number; bench_boost: boolean; weight: number }[]; total: number; weighted: number;
  now_without_bb?: number; total_without_bb?: number; weighted_without_bb?: number;
}
interface LegOutlook extends Outlook { in_points: number[]; out_points: number[] }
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
  outlook?: { gameweeks: number[]; bench_boost_now: boolean; plan: Outlook } | null;
}
interface Suggestion {
  position: string; urgency: string; plan_status: [string, string | null] | null; score_diff: number;
  drop_full_name: string; drop_team: string; drop_price: string; drop_form: string; drop_season_pts: number | string; drop_injury: string;
  add_full_name: string; add_team: string; add_price: string; add_proj_pts: string; add_form: string; add_injury: string;
  rationale: string; add_player: string; drop_player: string; ep_next_add: number; ep_next_drop: number; ep_delta: number;
  drop_id: number | null; add_id: number | null;
  hit_verdict: { verdict: string; verdict_color: string; display_str: string } | null;
  price_trend: { indicator: string } | null; add_ownership_pct: number;
}
interface Replacement { id: number | null; player: string; name: string; team: string; price: number; form: number; season_pts: number; ownership: number; summary: string[] }
interface CompareRow { id: number | null; player: string; name: string; team: string; position: string; price: number; form: number; season_pts: number; replacements: Replacement[] }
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
  planner: { w_now: number; extra_hits: number; chip: Planned | null; horizon: number; no_ft: boolean; fallback: unknown[] | null; view: PlanView };
  suggestions: Suggestion[];
  pending: { element_out: number; element_in: number; event: number; out_name: string; in_name: string }[];
  log_options: { out: LogOut[]; in: LogIn[]; bank: number };
  stats: { bank: string; squad_value: string; transfers_made: number; transfer_cost: number };
  depth: { position: string; healthy: number; doubtful: number; injured: number; total: number; level: string; count: string }[];
  squad: Table; targets: Table; position_tabs: Record<string, Table | null>; comparison: CompareRow[]; recent: Table | null;
}

interface LogOption { id: number; label: string; position: string; team: string; full_name: string; now_cost: number; proj: number }
interface LogOut extends LogOption { selling_price: number }
interface LogIn extends LogOption { available: boolean }
/** The chip this gameweek is planned for: FPL's active chip, or the one you said you are playing. */
interface Planned { chip: string; source: "fpl" | "stated" }
interface ChipRow {
  chip: string; label: string; color: string; playable: boolean; reason: string | null; now: number | null;
  best_gw: number | null; best: number | null; gws_left: number | null; expires_after: number | null; h2h_now: number | null;
}
interface BenchSlot {
  id: number; name: string; team: string; position: string; points: number; reason: string;
  replacement: { id: number; name: string; team: string; price: number; points: number; gain: number } | null;
}
interface ChipWeek {
  status: "ok" | "unknown"; reason?: string; gameweek: number; planned: Planned | null;
  rows?: ChipRow[]; bench?: BenchSlot[]; verdict?: string; cancel_note?: string;
  h2h?: { opponent: string; mine: number; theirs: number; margin: number; p_win: number } | null;
  h2h_note?: string | null; horizon_warning?: string | null; stale_note?: string | null;
}

const SCORE_FMT = pyFormats({ "Proj Pts": "{:.1f}", Form: "{:.1f}", "Avg FDR": "{:.2f}", "1GW": "{:.3f}", ROS: "{:.3f}", "Keep Score": "{:.3f}", "Transfer Score": "{:.3f}" });
const URGENCY_TONE: Record<string, Tone> = { URGENT: "bad", "BLANK GW": "plan", "LOW PRIORITY": "dim", "GK CAUTION": "warn", "LOW DEPTH": "warn" };
const LEVEL: Record<string, string> = { Critical: "#dc3545", Low: "#ff9800", Adequate: "#4ecca3" };
/** The planner split, in words. Each preset is a `w_now` the API takes as is. */
const WEIGHTS = [
  { value: 70, label: "This week", title: "70% this gameweek / 30% the next three" },
  { value: 40, label: "Balanced", title: "40% this gameweek / 60% the next three (the default)" },
  { value: 15, label: "Long view", title: "15% this gameweek / 85% the next three" },
];
const TABS = ["Other moves", "Your squad", "Targets", "Compare", "Pending & history"] as const;
type TabName = (typeof TABS)[number];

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
  // Prefix match: also refetches the chip panel ("classicTransfers", "chips").
  const refresh = () => qc.invalidateQueries({ queryKey: ["classicTransfers"] });

  return (
    <div className="mx-auto max-w-[1216px] space-y-5">
      <PageHeader context={`Classic · Gameweek ${q.data?.gameweek ?? "…"}${q.data ? ` · ${q.data.team_name}` : ""}`} title="Transfers">
        <button onClick={refresh} className={QUIET_BTN} title="Reload from the FPL API">Refresh</button>
      </PageHeader>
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
/** A pair the Compare tab opens on, and a pair the log form is pre-filled with. */
interface Pair { out: number | null; in: number | null }

function Body({ p, refresh, fetching, filters: f }: { p: Page; refresh: () => void; fetching: boolean; filters: Filters }) {
  const [tab, setTab] = useState<TabName>("Other moves");
  const [compare, setCompare] = useState<Pair>({ out: null, in: null });
  const [prefill, setPrefill] = useState<Pair | null>(null);
  const openCompare = (pair: Pair) => { setCompare(pair); setTab("Compare"); };
  const openLog = (pair: Pair) => { setPrefill(pair); setTab("Pending & history"); };
  const chipNotes: Note[] = [];
  if (p.chips.expiry) chipNotes.push({ kind: p.chips.expiry[0] === "warning" ? "warning" : "caption", text: p.chips.expiry[1] });

  return (
    <div className={`space-y-5 transition-opacity ${fetching ? "opacity-70" : ""}`}>
      <Status p={p} refresh={refresh} notes={[p.provenance, ...p.messages, p.ffp, p.blank_alert ? { kind: "warning", text: p.blank_alert } : null, ...chipNotes]} />
      <ChipsWeek refresh={refresh} onLog={openLog} />
      <Verdict p={p} f={f} onLog={openLog} onCompare={openCompare} />
      <Tabs tabs={TABS} value={tab} onChange={setTab} counts={{ "Other moves": p.suggestions.length, "Pending & history": p.pending.length || undefined }} />
      {tab === "Other moves" && <OtherMoves p={p} f={f} onCompare={openCompare} onLog={openLog} />}
      {tab === "Your squad" && <Squad p={p} />}
      {tab === "Targets" && <Targets p={p} f={f} />}
      {tab === "Compare" && <Comparison rows={p.comparison} pair={compare} setPair={setCompare} />}
      {tab === "Pending & history" && (
        <>
          <PendingLog p={p} refresh={refresh} prefill={prefill} />
          <SectionTitle>Your recent transfers</SectionTitle>
          {p.recent ? <StyledTable table={p.recent} opts={{ left: ["Out", "In"] }} /> : <Notice kind="info" text="No transfers found for this season." />}
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Status strip
// ---------------------------------------------------------------------------
function Status({ p, refresh, notes }: { p: Page; refresh: () => void; notes: (Note | null)[] }) {
  const s = p.status;
  const [edit, setEdit] = useState(false);
  const [stated, setStated] = useState(s.free_transfers);
  useEffect(() => setStated(s.free_transfers), [s.free_transfers]);
  const save = useMutation({
    mutationFn: (count: number | null) => put("/api/classic/transfers/free-transfers", { count }),
    onSuccess: () => { setEdit(false); refresh(); },
  });
  const chips = (
    <div className="flex flex-wrap items-center gap-1.5 border-r border-border px-4 py-2.5">
      <span className="mr-1 text-muted">Chips</span>
      {s.active_chip && <Chip style={{ background: s.active_chip.color, color: "#fff" }}>{s.active_chip.name} · active</Chip>}
      {s.chips_now.map((c) => <Chip key={c.name} tone="gain">{c.name}</Chip>)}
      {s.chips_later.map((c) => <Chip key={c.name} tone="later">{c.name} · GW{c.opens}</Chip>)}
      {!s.active_chip && !s.chips_now.length && !s.chips_later.length && <span className="text-dim">All used</span>}
    </div>
  );
  return (
    <div className="space-y-2">
      <StatusStrip
        cells={[
          { label: "Free transfers", value: (
            <button onClick={() => setEdit(!edit)} className="underline decoration-dotted underline-offset-4" style={{ color: s.free.color }}
              title={`${s.ft_source_label}. ${s.free.sub} Click to correct it.`}>{s.free.value}</button>
          ) },
          { label: "Bank", value: s.bank },
          { label: "Squad value", value: s.squad_value },
        ]}
        extra={chips}
        notes={notes}
      />
      {edit && (
        <div className="rounded-xl border border-border bg-strip px-4 py-3 text-sm">
          <div className="text-muted">Free transfers: {s.ft_source_label}</div>
          <Caption>{s.ft_source_note}</Caption>
          <div className="mt-2 flex flex-wrap items-end gap-3">
            <label className="flex flex-col gap-1 text-xs text-muted" title="Read the number off FPL's own Transfers page and enter it here if it disagrees.">
              FPL says I have
              <input type="number" min={0} max={s.ft_max} value={stated} onChange={(e) => setStated(Number(e.target.value))}
                className="w-20 rounded border border-border bg-panel px-2 py-1.5 text-base text-text" />
            </label>
            <button onClick={() => save.mutate(stated)} disabled={save.isPending} className={QUIET_BTN}>Use this number</button>
            {s.ft_source === "manual" && <button onClick={() => save.mutate(null)} disabled={save.isPending} className={QUIET_BTN}>Clear override</button>}
          </div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// The verdict
// ---------------------------------------------------------------------------
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

function headlineFor(v: PlanView, free: number): string {
  const n = v.n ?? 0, hits = v.hits ?? 0;
  const make = n === 1 ? "Make one transfer" : `Make ${n} transfers`;
  const hit = hits ? ` with ${hits === 1 ? "a −4 hit" : `${hits} hits (−${4 * hits})`}` : "";
  const left = free - (n - hits);
  const bank = !hits && left > 0 ? `, bank ${left === 1 ? (free === 2 ? "the other" : "one") : left}` : "";
  return make + hit + bank;
}

function Verdict({ p, f, onLog, onCompare }: { p: Page; f: Filters; onLog: (x: Pair) => void; onCompare: (x: Pair) => void }) {
  const v = p.planner.view;
  const free = p.status.free_transfers;
  const look = v.lookahead;
  const next = (look?.kind === "use" || look?.kind === "roll") ? look.chosen : undefined;

  const bb = p.planner.chip?.chip === "bboost";
  const controls = <>
    {bb && <div className="text-[13px] text-gain-text"><Chip tone="gain">Bench Boost week</Chip> This gameweek's bench counts in full, so bench upgrades are worth as much as XI ones.</div>}
    <PlanControls p={p} f={f} />
  </>;
  const methodology = <Method p={p} f={f} />;

  if (v.kind === "baseline" || v.kind === "invalid") {
    return (
      <VerdictPanel tone="warn" eyebrow="This week's plan"
        headline={v.kind === "baseline" ? "Could not price your squad" : "The plan failed its own checks"}
        side={<>{controls}{methodology}</>}>
        <div className="text-[15px] leading-relaxed text-[#e9dcb8]">
          {v.kind === "baseline"
            ? "There is nothing to compare a plan against. That usually means the squad is illegal as loaded — more than three players from one club, or a duplicated pick. Check the squad source (notes above), or use Refresh."
            : "A transfer plan was found but did not pass its own sanity checks, so it is not shown. The single moves below are unaffected."}
        </div>
      </VerdictPanel>
    );
  }
  if (v.kind === "none") {
    return (
      <VerdictPanel tone="neutral" eyebrow="This week's plan" headline="No plan this week" side={<>{controls}{methodology}</>}>
        <div className="text-[15px] text-[#c9d0dc]">{look?.reason ?? "The planner had nothing to work with. The single moves below still apply."}</div>
      </VerdictPanel>
    );
  }
  if (v.kind === "hold") {
    const roll = look?.kind === "roll";
    return (
      <VerdictPanel eyebrow="This week's plan"
        headline={`${roll ? "Roll" : "Hold"} your transfer${free !== 1 ? "s" : ""}`}
        side={<>
          {roll && look?.margin != null && <BigFigure value={`+${look.margin.toFixed(1)}`} caption={`weighted points better than using them now, over ${look.span}`} />}
          <div className="grid grid-cols-2 gap-3"><StatPair label="Free transfers now" value={free} />{next && <StatPair label="Free next GW" value={next.free_next} />}</div>
          {controls}{methodology}
        </>}>
        <div className="text-[15px] leading-relaxed text-[#c9d0dc]">
          {roll ? <Md text={look?.headline ?? ""} /> : `No move improves this squad over the next ${v.horizon!.toFixed(1)} gameweeks at this split. Banking gives you a wider choice next week.`}
        </div>
        {next && <NextWeek plan={next} span={look?.span} />}
        {p.planner.no_ft && <NoFt />}
      </VerdictPanel>
    );
  }
  // ok
  const first = v.legs?.[0];
  const basisRoll = v.gain_basis === "vs_roll";
  return (
    <VerdictPanel eyebrow="This week's plan" headline={headlineFor(v, free)}
      side={<>
        <BigFigure value={`${v.gain! >= 0 ? "+" : "−"}${Math.abs(v.gain!).toFixed(1)}`}
          color={v.gain! > 0 ? undefined : "var(--color-out)"}
          caption={basisRoll ? `weighted points better than rolling, over ${look?.span ?? `${v.horizon} GWs`}, after any hit` : `points net gain over ${v.horizon!.toFixed(1)} GWs, after any hit`} />
        <div className="grid grid-cols-2 gap-3">
          <StatPair label="Bank after" value={`£${v.bank_after!.toFixed(1)}m`} />
          <StatPair label="Points hit" value={v.hits ? `−${4 * v.hits}` : "None"} color={v.hits ? "var(--color-out)" : undefined} />
          {next && <StatPair label="Free transfers next GW" value={next.free_next} />}
          <StatPair label="Transfers" value={v.transfers_sub || plural(v.n ?? 0, "move")} />
        </div>
        {controls}{methodology}
      </>}>
      <div className="flex flex-col gap-2.5">
        {v.legs!.map((leg, i) => (
          <div key={i} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4 rounded-xl border border-gain-line bg-gain-deep px-4 py-3.5 sm:grid-cols-[92px_minmax(0,1fr)_auto]">
            <div className="hidden sm:block">
              <div className="text-xs font-semibold text-gain-text">GW{p.gameweek} · now</div>
              <div className="text-xs text-muted">{leg.hit ? <span className="text-out">−{4 * leg.hit} hit</span> : "free"}</div>
            </div>
            <div className="min-w-0">
              <MoveLine position={leg.position} out={leg.out_player} outSub={`£${leg.out_price.toFixed(1)}m`} into={leg.in_player} intoSub={`£${leg.in_price.toFixed(1)}m`} />
              <div className="mt-1 text-[13px] text-muted">{leg.rationale}</div>
              {leg.outlook && <LegWeeks o={leg.outlook} outName={leg.out_player} inName={leg.in_player} />}
            </div>
            <div className="text-right">
              <div className="font-display text-xl font-bold" style={{ color: (leg.delta ?? 0) >= 0 ? "var(--color-accent)" : "var(--color-out)" }}>
                {leg.delta == null ? "—" : `${leg.delta >= 0 ? "+" : "−"}${Math.abs(leg.delta).toFixed(1)}`}
              </div>
              <div className="text-xs text-muted">pts / GW</div>
            </div>
          </div>
        ))}
        {look?.kind === "use" && next && <NextWeek plan={next} span={look.span} />}
      </div>
      {p.planner.fallback && <Caption>The optimizer was unavailable, so the older percentile-based pair is used instead of the points-optimal plan.</Caption>}
      <div className="flex flex-wrap gap-2.5">
        {first && first.out_id != null && first.in_id != null && (
          <button className={PRIMARY_BTN} onClick={() => onLog({ out: first.out_id, in: first.in_id })}
            title="Made it on FPL? Log it so the squad and suggestions update before the deadline.">
            {v.legs!.length > 1 ? "Log the first transfer" : "Log this transfer"}
          </button>
        )}
        {first && <button className={GHOST_BTN} onClick={() => onCompare({ out: first.out_id, in: first.in_id })}>Compare {first.out_player} and {first.in_player}</button>}
      </div>
    </VerdictPanel>
  );
}

const signed = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(1)}`;

/** A move gameweek by gameweek: what it adds to the team (the bench scores
 *  only in a Bench Boost week), each player's own forecast, and, in a Bench
 *  Boost week, what the move is worth without the chip. */
function LegWeeks({ o, outName, inName }: { o: LegOutlook; outName: string; inName: string }) {
  const bb = o.now_without_bb != null;
  return (
    <div className="mt-2 rounded-lg border border-[#ffffff14] px-3 py-2 text-[13px]">
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead><tr className="text-left text-xs text-muted">
            <th className="pr-3 font-medium" />
            {o.weeks.map((w) => <th key={w.gw} className="pr-3 text-right font-medium">GW{w.gw}{w.bench_boost ? " · BB" : ""}</th>)}
            <th className="pr-3 text-right font-medium">{o.weeks.length} GWs</th>
            <th className="text-right font-medium" title="Each week counted by its weight: near weeks more">Weighted</th>
          </tr></thead>
          <tbody>
            <tr><td className="pr-3 text-muted">{inName}</td>{o.in_points.map((x, i) => <td key={i} className="pr-3 text-right">{x.toFixed(1)}</td>)}<td className="pr-3 text-right">{o.in_points.reduce((a, b) => a + b, 0).toFixed(1)}</td><td /></tr>
            <tr><td className="pr-3 text-muted">{outName}</td>{o.out_points.map((x, i) => <td key={i} className="pr-3 text-right">{x.toFixed(1)}</td>)}<td className="pr-3 text-right">{o.out_points.reduce((a, b) => a + b, 0).toFixed(1)}</td><td /></tr>
            <tr className="font-semibold"><td className="pr-3">Your team</td>
              {o.weeks.map((w) => <td key={w.gw} className="pr-3 text-right" style={{ color: w.gain > 0.05 ? "var(--color-accent)" : w.gain < -0.05 ? "var(--color-out)" : undefined }}>{signed(w.gain)}</td>)}
              <td className="pr-3 text-right">{signed(o.total)}</td><td className="text-right">{signed(o.weighted)}</td></tr>
          </tbody>
        </table>
      </div>
      <div className="mt-1 text-xs text-muted">
        "Your team" is what the move adds to your best XI and captain each week, so a player who would sit on the bench adds nothing{bb ? ", except this week, when Bench Boost makes the bench score" : ""}.
        {" "}The plan ranks moves on the weighted total (this week 1.0, falling to 0.29 by the sixth).
        {bb && <> Without Bench Boost this week it would add <b className="text-text">{signed(o.now_without_bb!)}</b> now, <b className="text-text">{signed(o.total_without_bb!)}</b> over {o.weeks.length} GWs (<b className="text-text">{signed(o.weighted_without_bb!)}</b> weighted).</>}
      </div>
    </div>
  );
}

function NoFt() {
  return <div className="text-sm text-[#ffcc66]">You have no free transfers this gameweek. Allow a paid transfer to see what a −4 hit would buy.</div>;
}

function NextWeek({ plan, span }: { plan: LookPlan; span?: string }) {
  if (!plan.next.length) return <div className="text-sm text-muted">Nothing pencilled in for next week: the squad holds through {span}.</div>;
  return (
    <>
      {plan.next.map((m, i) => (
        <div key={i} className="grid grid-cols-[minmax(0,1fr)] items-center gap-4 rounded-xl border border-dashed border-[#2f6b52] px-4 py-3.5 sm:grid-cols-[92px_minmax(0,1fr)]">
          <div className="hidden sm:block">
            <div className="text-xs font-semibold text-muted">Next GW</div>
            <div className="text-xs text-muted">{plan.hits_next ? <span className="text-out">−{4 * plan.hits_next} hit</span> : "pencilled in"}</div>
          </div>
          <div>
            <MoveLine dim position={m.position} out={m.out} outSub={`£${m.out_price.toFixed(1)}m`} into={m.in} intoSub={`£${m.in_price.toFixed(1)}m`} />
            <div className="mt-1 text-[13px] text-muted">Provisional: re-solved next week on fresh projections and team news.</div>
          </div>
        </div>
      ))}
    </>
  );
}

function PlanControls({ p, f }: { p: Page; f: Filters }) {
  const preset = WEIGHTS.find((w) => w.value === f.wNow)?.value ?? null;
  return (
    <div className="flex flex-col gap-3 border-t border-[#ffffff14] pt-4">
      <div className="text-[13px] font-semibold text-gain-text">Weigh the plan towards</div>
      <Choice options={WEIGHTS} value={preset} onChange={f.setWNow} />
      {preset == null && <div className="text-xs text-muted">Custom split: {f.wNow}% this gameweek.</div>}
      <Stepper label="Allow paid transfers (−4 each)" value={f.hits} min={0} max={2} onChange={f.setHits} />
      {p.planner.no_ft && p.planner.view.kind === "ok" && <NoFt />}
    </div>
  );
}

function Method({ p, f }: { p: Page; f: Filters }) {
  const v = p.planner.view;
  return (
    <details className="text-[13px] text-[#c9d0dc]">
      <summary className="cursor-pointer text-[#9cc0ff]">How the plan is worked out</summary>
      <div className="mt-2 space-y-2 leading-relaxed">
        <p><Md text="The best squad reachable from yours, maximising **expected points** over this gameweek and the next five, with a fresh XI and captain each week. **Near weeks count more**: this week 1.0, then 0.92, 0.69, 0.52, 0.39, 0.29, following how fast a forecast loses accuracy with lead time, so a player who is better for the long run still counts without far-off guesses deciding the plan. It plans next week too, so it knows a free transfer you do not use is banked (up to 5): holding is chosen only when it beats every move this week." /></p>
        <p><Md text={`The split shapes only the "worth per number of transfers" line and the one-week plan used when next week's forecasts are missing (a −4 hit pays back over **${p.planner.horizon.toFixed(1)} gameweeks** there).`} /></p>
        {v.lookahead?.kind === "none" && v.lookahead.reason && <p>One-week plan: {v.lookahead.reason}</p>}
        {v.funding && <p><Md text={v.funding} /></p>}
        {v.frontier && <p><Md text={`One-week view. ${v.frontier}`} /></p>}
        <label className="flex flex-col gap-1 pt-1 text-xs text-muted">
          Custom split: {f.wNow}% this gameweek / {100 - f.wNow}% the next three
          <CommitRange value={f.wNow} min={0} max={100} step={5} onCommit={f.setWNow} />
        </label>
      </div>
    </details>
  );
}

/** A range input that commits on release, so a drag runs one solve rather than twenty. */
function CommitRange({ value, min, max, step, onCommit }: { value: number; min: number; max: number; step: number; onCommit: (v: number) => void }) {
  const [v, setV] = useState(value);
  useEffect(() => setV(value), [value]);
  return (
    <input type="range" min={min} max={max} step={step} value={v} onChange={(e) => setV(Number(e.target.value))}
      onMouseUp={() => onCommit(v)} onKeyUp={() => onCommit(v)} onTouchEnd={() => onCommit(v)} className="accent-[#00ff87]" />
  );
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------
function FilterBar({ f }: { f: Filters }) {
  return (
    <div className="flex flex-wrap items-end gap-x-6 gap-y-3 text-sm">
      <div className="flex flex-wrap items-center gap-1.5">
        {["GK", "DEF", "MID", "FWD"].map((pos) => {
          const on = f.positions.includes(pos);
          return (
            <button key={pos} aria-pressed={on} onClick={() => f.setPositions(on ? f.positions.filter((x) => x !== pos) : [...f.positions, pos])}
              className={`min-h-9 rounded-full px-3.5 text-[13px] font-semibold ${on ? "bg-[#1f2a3d] text-[#f4f6fa]" : "border border-border text-muted"}`}>{pos}</button>
          );
        })}
      </div>
      <label className="flex min-w-40 flex-col text-xs text-muted">Max price <span className="text-text">£{f.maxPrice.toFixed(1)}m</span>
        <CommitRange value={f.maxPrice} min={5} max={15} step={0.5} onCommit={f.setMaxPrice} /></label>
      <label className="flex min-w-40 flex-col text-xs text-muted">Fixture lookahead <span className="text-text">{f.fdr} weeks</span>
        <CommitRange value={f.fdr} min={1} max={8} step={1} onCommit={f.setFdr} /></label>
    </div>
  );
}

function suggestionChips(s: Suggestion) {
  const out: React.ReactNode[] = [];
  if (s.plan_status) out.push(s.plan_status[1]
    ? <Chip key="plan" tone="plan">{s.plan_status[0]}: {s.plan_status[1]}</Chip>
    : <Chip key="plan" tone="gain">{s.plan_status[0]}</Chip>);
  if (s.urgency) out.push(<Chip key="urg" tone={URGENCY_TONE[s.urgency] ?? "muted"}>{s.urgency.toLowerCase().replace(/^\w/, (c) => c.toUpperCase())}</Chip>);
  if (s.add_ownership_pct > 0 && s.add_ownership_pct <= 5) out.push(<Chip key="diff" tone="plan">Differential · {s.add_ownership_pct.toFixed(1)}%</Chip>);
  else if (s.add_ownership_pct >= 20) out.push(<Chip key="tmpl" tone="dim">Template · {s.add_ownership_pct.toFixed(0)}%</Chip>);
  if (s.price_trend && s.price_trend.indicator !== "Stable") out.push(<Chip key="price" tone="warn">{s.price_trend.indicator}</Chip>);
  return out;
}

function OtherMoves({ p, f, onCompare, onLog }: { p: Page; f: Filters; onCompare: (x: Pair) => void; onLog: (x: Pair) => void }) {
  const [sel, setSel] = useState(0);
  const list = p.suggestions;
  const s = list[Math.min(sel, list.length - 1)];
  return (
    <section className="space-y-4">
      <FilterBar f={f} />
      {!list.length ? <Notice kind="info" text="No beneficial transfers found. Your squad looks strong at all positions." /> : (
        <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1.7fr)_minmax(0,1fr)]">
          <div className="min-w-0">
            <div className="overflow-x-auto rounded-xl border border-border">
              <table className="w-full border-separate border-spacing-0 text-sm">
                <thead>
                  <tr className="bg-strip text-left text-xs text-muted">
                    <th scope="col" className="border-b border-border px-3.5 py-2.5 font-semibold">Pos</th>
                    <th scope="col" className="border-b border-border px-3.5 py-2.5 font-semibold">Move</th>
                    <th scope="col" className="border-b border-border px-3.5 py-2.5 text-right font-semibold" title="FPL's own expected points, this gameweek only">This GW</th>
                    <th scope="col" className="border-b border-border px-3.5 py-2.5 text-right font-semibold" title="Positional percentile gain, weighing rest-of-season value too">Score</th>
                    <th scope="col" className="border-b border-border px-3.5 py-2.5 font-semibold">Why it shows</th>
                  </tr>
                </thead>
                <tbody>
                  {list.map((row, i) => (
                    <tr key={i} onClick={() => setSel(i)} aria-selected={i === sel}
                      className={`cursor-pointer ${i === sel ? "bg-gain-bg" : "hover:bg-[#151b27]"}`}>
                      <td className="border-b border-[#1f2430] px-3.5 py-3 text-muted">{row.position}</td>
                      <td className="border-b border-[#1f2430] px-3.5 py-3">
                        <span className="text-out">{row.drop_player}</span> <span className="text-dim">→</span> <b>{row.add_player}</b>
                      </td>
                      <td className="border-b border-[#1f2430] px-3.5 py-3 text-right"><Gain value={row.ep_delta} /></td>
                      <td className="border-b border-[#1f2430] px-3.5 py-3 text-right text-muted">+{row.score_diff.toFixed(3)}</td>
                      <td className="border-b border-[#1f2430] px-3.5 py-3"><div className="flex flex-wrap gap-1">{suggestionChips(row).slice(0, 2)}</div></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Caption>Single swaps, each worth making on its own, ranked by positional percentile and filtered by the sanity veto. The plan above is the best set of moves together. "This GW" is FPL's own expected points, so a move can rank high on rest-of-season value while projecting fewer points this week.</Caption>
          </div>
          {s && <SuggestionDetail s={s} onCompare={onCompare} onLog={onLog} />}
        </div>
      )}
    </section>
  );
}

function SuggestionDetail({ s, onCompare, onLog }: { s: Suggestion; onCompare: (x: Pair) => void; onLog: (x: Pair) => void }) {
  return (
    <aside className="flex flex-col gap-3.5 rounded-xl border border-border bg-strip p-5">
      <MoveLine position={s.position} out={s.drop_player} into={s.add_player} />
      <div className="grid grid-cols-2 gap-3 text-[13px]">
        <div>
          <div className="text-xs font-semibold text-out">Out</div>
          <div className="font-semibold">{s.drop_full_name} <span className="text-muted">{s.drop_team}</span></div>
          <div className="text-muted">{s.drop_price} · form {s.drop_form} · {s.drop_season_pts} pts</div>
          <div className="text-muted">{s.drop_injury}</div>
        </div>
        <div>
          <div className="text-xs font-semibold text-accent">In</div>
          <div className="font-semibold">{s.add_full_name} <span className="text-muted">{s.add_team}</span></div>
          <div className="text-muted">{s.add_price} · proj {s.add_proj_pts} · form {s.add_form}</div>
          <div className="text-muted">{s.add_injury}</div>
        </div>
      </div>
      <div className="flex flex-col gap-1.5 text-[13px]">
        <div className="flex items-center gap-2"><span className="w-16 text-muted">This GW</span>
          <div className="h-2 flex-1 rounded bg-[#262c3a]"><div className="h-2 rounded bg-out" style={{ width: `${Math.min(100, (s.ep_next_drop / Math.max(s.ep_next_add, s.ep_next_drop, 1)) * 100)}%` }} /></div>
          <span className="w-9 text-right">{s.ep_next_drop.toFixed(1)}</span></div>
        <div className="flex items-center gap-2"><span className="w-16 text-muted" />
          <div className="h-2 flex-1 rounded bg-[#262c3a]"><div className="h-2 rounded bg-accent" style={{ width: `${Math.min(100, (s.ep_next_add / Math.max(s.ep_next_add, s.ep_next_drop, 1)) * 100)}%` }} /></div>
          <span className="w-9 text-right">{s.ep_next_add.toFixed(1)}</span></div>
      </div>
      <div className="flex flex-wrap gap-1.5">{suggestionChips(s)}
        {s.hit_verdict && <Chip style={{ background: s.hit_verdict.verdict_color, color: "#0d1117" }}>{s.hit_verdict.verdict}{s.hit_verdict.display_str ? ` ${s.hit_verdict.display_str}` : ""}</Chip>}
      </div>
      <div className="border-t border-border pt-3 text-sm leading-relaxed text-[#c9d0dc]">{s.rationale}</div>
      <div className="flex flex-wrap gap-2">
        {s.drop_id != null && s.add_id != null && <button className={QUIET_BTN} onClick={() => onLog({ out: s.drop_id, in: s.add_id })}>Log this move</button>}
        <button className={QUIET_BTN} onClick={() => onCompare({ out: s.drop_id, in: s.add_id })}>Compare in full</button>
      </div>
    </aside>
  );
}

/** A move the page already recommends, ready to log in one click. */
interface QuickMove { out: number; in: number; text: string; source: string }

function quickMoves(p: Page): QuickMove[] {
  const logged = new Set(p.pending.map((t) => `${t.element_out}-${t.element_in}`));
  const seen = new Set<string>();
  const out: QuickMove[] = [];
  const add = (o: number | null, i: number | null, text: string, source: string) => {
    if (o == null || i == null) return;
    const k = `${o}-${i}`;
    if (logged.has(k) || seen.has(k)) return;
    seen.add(k);
    out.push({ out: o, in: i, text, source });
  };
  for (const l of p.planner.view.legs ?? []) add(l.out_id, l.in_id, `${l.out_player} → ${l.in_player}`, "This week's plan");
  for (const s of p.suggestions) add(s.drop_id, s.add_id, `${s.drop_player} → ${s.add_player}`, "Other moves");
  return out;
}

function PendingLog({ p, refresh, prefill }: { p: Page; refresh: () => void; prefill: Pair | null }) {
  const opts = p.log_options;
  const [out, setOut] = useState(prefill?.out ?? opts.out[0]?.id ?? 0);
  const [inn, setInn] = useState(prefill?.in ?? 0);
  const [filter, setFilter] = useState("");
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);
  const formRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (prefill?.out != null) setOut(prefill.out);
    if (prefill?.in != null) { setInn(prefill.in); setFilter(""); }
    if (prefill) formRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [prefill]);
  const log = useMutation({
    mutationFn: (pair: { out: number; in: number }) => post<{ message: string }>("/api/classic/transfers/pending", { element_out: pair.out, element_in: pair.in }),
    onSuccess: (r) => { setResult({ ok: true, text: r.message }); refresh(); },
    onError: (e) => setResult({ ok: false, text: (e as Error).message }),
  });
  const remove = useMutation({
    mutationFn: (id: number) => del(`/api/classic/transfers/pending/${id}`),
    onSuccess: refresh,
  });
  const outOpt = opts.out.find((o) => o.id === out);
  // Only players who can replace the one going out: same position. The list
  // was every position sorted GK, DEF, MID, FWD and cut at 300 -- exactly the
  // 77 goalkeepers and 223 defenders, so no midfielder could ever be logged.
  const funds = opts.bank + (outOpt?.selling_price ?? 0);
  const ins = useMemo(() => {
    const n = fold(filter.trim());
    return opts.in.filter((o) => o.position === outOpt?.position
      && (!n || fold(o.label).includes(n) || fold(o.full_name).includes(n)));
  }, [opts.in, outOpt?.position, filter]);
  // Keep the selection one of the rendered options, so the select never shows
  // one player while another is posted.
  useEffect(() => {
    if (ins.length && !ins.some((o) => o.id === inn)) setInn((ins.find((o) => o.now_cost <= funds) ?? ins[0]!).id);
  }, [ins, inn, funds]);
  const chosen = ins.find((o) => o.id === inn);
  const quick = quickMoves(p);
  const select = "min-h-11 rounded-lg border border-border bg-panel px-2 text-base text-text";
  return (
    <section className="space-y-3">
      {p.pending.map((t) => (
        <div key={t.element_out} className="flex items-center gap-3">
          <div className="flex-1"><Notice kind="info" text={`Pending: **${t.out_name} → ${t.in_name}** (GW${t.event}). Clears itself once FPL confirms it after the deadline.`} /></div>
          <button onClick={() => remove.mutate(t.element_out)} className={QUIET_BTN}>Remove</button>
        </div>
      ))}
      {result && <Notice kind={result.ok ? "success" : "warning"} text={result.text} />}
      {quick.length > 0 && (
        <div className="rounded-xl border border-border bg-strip p-5">
          <div className="font-semibold">Made one of these on FPL?</div>
          <Caption>The moves this page recommends. Log one in a click once you have made it on FPL.</Caption>
          <div className="mt-3 flex flex-col gap-2">
            {quick.map((m) => (
              <div key={`${m.out}-${m.in}`} className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1f2430] px-3 py-2">
                <span className="text-sm"><b>{m.text}</b> <span className="text-xs text-muted">· {m.source}</span></span>
                <button className={QUIET_BTN} disabled={log.isPending} onClick={() => log.mutate({ out: m.out, in: m.in })}>Log it</button>
              </div>
            ))}
          </div>
        </div>
      )}
      <div ref={formRef} className="rounded-xl border border-border bg-strip p-5">
        <div className="font-semibold">Log a transfer you've made on FPL</div>
        <Caption>FPL only shows confirmed transfers after the deadline. Logging one here updates your squad and every suggestion straight away.</Caption>
        <div className="mt-3 grid gap-4 md:grid-cols-2">
          <label className="flex flex-col gap-1 text-xs text-muted">Player out (lowest projection first)
            <select value={out} onChange={(e) => { setOut(Number(e.target.value)); setFilter(""); }} className={select}>
              {opts.out.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">Player in ({outOpt?.position ?? "same position"}, best projection first; up to £{(funds / 10).toFixed(1)}m)
            <input placeholder="Search by name or club…" value={filter} onChange={(e) => setFilter(e.target.value)} className="min-h-10 rounded-lg border border-border bg-panel px-2 text-base text-text" />
            <select value={inn} onChange={(e) => setInn(Number(e.target.value))} className={select}>
              {ins.map((o) => (
                <option key={o.id} value={o.id} disabled={o.now_cost > funds}>
                  {o.label}{o.now_cost > funds ? " — over budget" : !o.available ? " — flagged" : ""}
                </option>
              ))}
            </select>
          </label>
        </div>
        {!ins.length && <Caption>No {outOpt?.position ?? ""} player matches that search.</Caption>}
        <button onClick={() => log.mutate({ out, in: inn })} disabled={log.isPending || !chosen || chosen.now_cost > funds} className={`${PRIMARY_BTN} mt-4`}>Confirm and apply</button>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// Chips this week
// ---------------------------------------------------------------------------
const pct = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(0)}`;

function ChipsWeek({ refresh, onLog }: { refresh: () => void; onLog: (x: Pair) => void }) {
  const q = useQuery({ queryKey: ["classicTransfers", "chips"], queryFn: () => get<ChipWeek>("/api/classic/transfers/chips") });
  const intent = useMutation({
    mutationFn: (chip: string | null) => put("/api/classic/transfers/chip-intent", { chip }),
    onSuccess: refresh,
  });
  if (q.isPending) return <Skeleton label="Valuing your chips for this gameweek…" />;
  if (q.isError) return <Notice kind="warning" text={`Chips could not be valued: ${(q.error as Error).message}`} />;
  const w = q.data;
  if (w.status !== "ok") return <Notice kind="warning" text={`Chips this week: ${w.reason ?? "could not be checked."}`} />;
  const playable = (w.rows ?? []).filter((r) => r.playable);
  const planned = w.planned;
  return (
    <section className="space-y-3 rounded-xl border border-border bg-strip p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="font-semibold">Chips this week · GW{w.gameweek}</div>
        {planned?.source === "fpl"
          ? <Chip tone="gain">{(w.rows ?? []).find((r) => r.chip === planned.chip)?.label ?? planned.chip} is active on FPL</Chip>
          : (
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <span className="text-muted">I'm playing</span>
              {playable.map((r) => (
                <button key={r.chip} aria-pressed={planned?.chip === r.chip} disabled={intent.isPending}
                  onClick={() => intent.mutate(planned?.chip === r.chip ? null : r.chip)}
                  className={`min-h-9 rounded-full px-3.5 text-[13px] font-semibold ${planned?.chip === r.chip ? "text-white" : "border border-border text-muted"}`}
                  style={planned?.chip === r.chip ? { background: r.color } : undefined}>{r.label}</button>
              ))}
              {!playable.length && <span className="text-dim">no chip playable</span>}
            </div>
          )}
      </div>
      {w.verdict && <div className="text-[15px] leading-relaxed text-[#c9d0dc]"><Md text={w.verdict} /></div>}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead><tr className="text-left text-xs text-muted">
            <th className="py-1.5 pr-3 font-medium">Chip</th><th className="py-1.5 pr-3 text-right font-medium">GW{w.gameweek}</th>
            <th className="py-1.5 pr-3 text-right font-medium">Best week left</th><th className="py-1.5 pr-3 text-right font-medium">Expires after</th>
            {w.h2h && <th className="py-1.5 text-right font-medium">Win chance vs {w.h2h.opponent}</th>}
          </tr></thead>
          <tbody>
            {(w.rows ?? []).map((r) => (
              <tr key={r.chip} className={`border-t border-[#1f2430] ${r.playable ? "" : "text-dim"}`}>
                <td className="py-2 pr-3 font-semibold">{r.label}{!r.playable && r.reason && <span className="ml-2 text-xs font-normal"><Md text={`(${r.reason})`} /></span>}</td>
                <td className="py-2 pr-3 text-right">{r.now == null ? "—" : `+${r.now.toFixed(1)}`}</td>
                <td className="py-2 pr-3 text-right">{r.best_gw == null || r.best == null ? "—" : `GW${r.best_gw} · +${r.best.toFixed(1)}`}</td>
                <td className="py-2 pr-3 text-right">{r.expires_after ? `GW${r.expires_after}${r.gws_left != null ? ` (${r.gws_left} left)` : ""}` : "—"}</td>
                {w.h2h && <td className="py-2 text-right">{r.h2h_now == null ? "—" : `${pct(r.h2h_now)} pts`}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {w.h2h && <Caption>{`Head-to-head: you ${w.h2h.mine.toFixed(1)} vs ${w.h2h.theirs.toFixed(1)} projected (${w.h2h.margin >= 0 ? "+" : ""}${w.h2h.margin.toFixed(1)}), ${(w.h2h.p_win * 100).toFixed(0)}% to win before any chip.`}</Caption>}
      {(w.bench ?? []).map((b) => (
        <div key={b.id} className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#5c4a1a] bg-[#2a2210] px-3 py-2 text-sm text-[#ffcc66]">
          <span>
            <b>{b.name}</b> ({b.team}) would sit on a Bench Boost bench ({b.reason}).
            {b.replacement && <> Best affordable swap: <b>{b.replacement.name}</b> ({b.replacement.team}, £{b.replacement.price.toFixed(1)}m, {b.replacement.points.toFixed(1)} pts), worth +{b.replacement.gain.toFixed(1)} under Bench Boost.</>}
          </span>
          {b.replacement && <button className={QUIET_BTN} onClick={() => onLog({ out: b.id, in: b.replacement!.id })}>Log this swap</button>}
        </div>
      ))}
      {[w.horizon_warning, w.stale_note, w.h2h_note].filter(Boolean).map((t) => <Caption key={t!}>{t}</Caption>)}
      <Caption>{`Expected points the chip adds (all fifteen score, minus your best XI). ${w.cancel_note ?? ""} Marking a chip here only changes how this page plans; play it on FPL itself.`}</Caption>
    </section>
  );
}

function Squad({ p }: { p: Page }) {
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap gap-x-6 gap-y-1 text-sm">
        <span><span className="text-muted">Transfers made</span> <b>{p.stats.transfers_made}</b></span>
        <span><span className="text-muted">Transfer cost</span> <b className={p.stats.transfer_cost ? "text-out" : ""}>{p.stats.transfer_cost ? `−${p.stats.transfer_cost} pts` : "0 pts"}</b></span>
      </div>
      {p.depth.length > 0 && (
        <div className="flex flex-wrap items-center gap-6 rounded-xl border border-border bg-strip px-4 py-2.5">
          <span className="text-sm font-semibold text-muted">Squad depth</span>
          {p.depth.map((d) => (
            <span key={d.position} className="flex items-center gap-1.5 text-sm">
              <b>{d.position}</b><span className="text-xs text-muted">{d.count}</span>
              {[...Array(d.healthy)].map((_, i) => <span key={`h${i}`} className="inline-block h-2 w-2 rounded-full" style={{ background: LEVEL[d.level] }} />)}
              {[...Array(d.doubtful)].map((_, i) => <span key={`d${i}`} className="inline-block h-2 w-2 rounded-full border" style={{ borderColor: LEVEL[d.level], background: `linear-gradient(90deg, ${LEVEL[d.level]} 50%, transparent 50%)` }} />)}
              {[...Array(d.injured)].map((_, i) => <span key={`i${i}`} className="inline-block h-2 w-2 rounded-full border" style={{ borderColor: LEVEL[d.level] }} />)}
              {d.level !== "Adequate" && <b className="text-xs" style={{ color: LEVEL[d.level] }}>{d.level}</b>}
            </span>
          ))}
        </div>
      )}
      <StyledTable table={p.squad} opts={{ positive: ["1GW", "ROS", "Keep Score"], format: SCORE_FMT }} />
      <Caption>Scores are positional percentiles (0–1) against the full FPL pool: 0.85 is the top 15% at the position. Weights shift with the gameweek.</Caption>
    </section>
  );
}

function Targets({ p, f }: { p: Page; f: Filters }) {
  const tabs = ["All positions", ...Object.keys(p.position_tabs)];
  const [tab, setTab] = useState(tabs[0]!);
  const t = tab === "All positions" ? p.targets : p.position_tabs[tab];
  return (
    <section className="space-y-4">
      <FilterBar f={f} />
      <Segmented options={tabs} value={tab} onChange={setTab} />
      {t ? <StyledTable table={t} opts={{ positive: ["1GW", "ROS", "Transfer Score"], format: SCORE_FMT, maxHeight: 560 }} />
        : <Notice kind="info" text={`No ${tab.toLowerCase()} match your filter criteria.`} />}
    </section>
  );
}

function Comparison({ rows, pair, setPair }: { rows: CompareRow[]; pair: Pair; setPair: (p: Pair) => void }) {
  const out = rows.find((r) => r.id != null && r.id === pair.out) ?? rows[0];
  const inn = out?.replacements.find((r) => r.id != null && r.id === pair.in) ?? out?.replacements[0];
  if (!out) return <Notice kind="info" text="No squad to compare." />;
  const missing = pair.in != null && inn?.id !== pair.in;
  const select = "min-h-11 w-full rounded-lg border border-border bg-panel px-2 text-base";
  return (
    <section className="space-y-3">
      <Caption>Compare a player from your squad with an affordable replacement.</Caption>
      {missing && <Notice kind="info" text="That player is not among the affordable replacements at the current price filter, so the best one is shown." />}
      <div className="grid gap-5 md:grid-cols-2">
        <div className="space-y-1.5 rounded-xl border border-border bg-strip p-5">
          <div className="text-xs font-semibold text-out">Out</div>
          <select value={out.id ?? ""} onChange={(e) => setPair({ out: Number(e.target.value), in: null })} className={select}>
            {rows.map((r) => <option key={r.player} value={r.id ?? ""}>{r.name}</option>)}
          </select>
          <div className="pt-1 font-semibold">{out.name} <span className="text-muted">{out.team}</span></div>
          <div className="text-sm text-muted">{out.position} · £{out.price.toFixed(1)}m · form {Number(out.form).toFixed(1)} · {out.season_pts} pts</div>
        </div>
        <div className="space-y-1.5 rounded-xl border border-gain-line bg-gain-bg p-5">
          <div className="text-xs font-semibold text-accent">In</div>
          {!out.replacements.length ? <Notice kind="warning" text="No affordable replacements found." /> : inn && (
            <>
              <select value={inn.id ?? ""} onChange={(e) => setPair({ out: out.id, in: Number(e.target.value) })} className={select}>
                {out.replacements.map((r) => <option key={r.player} value={r.id ?? ""}>{r.name}</option>)}
              </select>
              <div className="pt-1 font-semibold">{inn.name} <span className="text-muted">{inn.team}</span></div>
              <div className="text-sm text-muted">{out.position} · £{inn.price.toFixed(1)}m · form {Number(inn.form).toFixed(1)} · {inn.season_pts} pts · {Number(inn.ownership).toFixed(1)}% owned</div>
              <ul className="list-disc space-y-1 pl-5 pt-2 text-sm text-[#c9d0dc]">{inn.summary.map((l) => <li key={l}>{l}</li>)}</ul>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
