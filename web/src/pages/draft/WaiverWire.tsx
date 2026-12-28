/**
 * The Draft Waiver Wire -- which claim is worth making, and whether you can
 * win it. The claim engine (waiver_core) and every card's wording
 * (waiver_service) are the same Python the legacy page renders from.
 *
 * The board is built once (~15s cold, cached two minutes server-side); the
 * suggestion controls re-search it, so changing a position or the horizon is
 * instant.
 */
import { useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import type { Data } from "plotly.js";
import { get, type Row, type Table } from "../../lib/api";
import { nameMatches, uniqueSorted } from "../../lib/search";
import StyledTable, { pyFormats } from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";
import {
  Chip, CopyButton, MoveCard, MoveLine, PageHeader, QUIET_BTN, StatusStrip, type Note, type Tone,
} from "../../components/decision";
import { WaiverAckButton } from "../../components/waiverAck";

type Msg = { kind: string; text: string };
interface Context {
  ownership_error: string | null;
  window_cards: { icon: string; value: string; label: string; note: string; tone: string }[] | null;
  queue: { title: string; rows: { pick: number; team: string; mine: boolean }[]; caption: string; stats_line: string | null } | null;
  free_agency: boolean;
  waiver_gw: number | null;
  teams: { id: number; label: string }[];
  default_team: number | null;
  owned_names: number;
  views: string[];
  default_view: string;
  positions: string[];
  defaults: { lookahead: number; form_weeks: number };
}
interface Side { player: string; team: string; proj: number | null; mgw: number | null; injury: string; value: unknown; season_pts: unknown; form?: unknown }
type Kind = "hold" | "rent" | "both" | "wait";
type SortKey = "window" | "gw";
interface Card {
  lane: string; kind: Kind; gain_gw: number | null; gain_window: number | null; rank_window: number; rank_gw: number;
  position: string; badge: string; badge_title: string; urgency: string | null;
  outlook: { band: string; label: string } | null; outlook_reason: string | null;
  drop: Side; add: Side; mgw_label: string; rationale: string;
  blocker: { firm: boolean; text: string } | null; thin: string | null; release: { cost: number; text: string } | null;
  timing: { text: string | null; p_gone: number | null; wait_value: number | null } | null;
  weeks: { drop: number; add: number; gain: number }[] | null; horizon_flat: string | null;
}
type Suggestions =
  | { status: string; notes: Msg[] }
  | {
      status: "ok"; note: string | null; total_found: number; cards: Card[];
      debug: { locked_excluded: number; unavailable_excluded: number; sections: { label: string; skipped: string | null; lines: string[] }[] } | null;
    };
type Board =
  | { status: string; notes: Msg[] }
  | {
      status: "ok"; team_id: number; current_gw: number; notes: Msg[]; ffp: Msg | null; team_name: string;
      roster: Table | null; roster_formats: Record<string, string>;
      depth: Record<string, { healthy: number; doubtful: number; injured: number; total: number; level: string }>;
      available: Table; available_formats: Record<string, string>;
      returning: { notes: Msg[]; cards: ReturnCard[]; min_role_pct: string | null };
    };
interface ReturnCard { player: string; team: string; position: string; band: string; band_label: string; top_pct: number; urgency: string; urgency_tone: string; detail: string[] }
type Activity = { available: false } | { available: true; summary: Table; totals: { free: number; accepted: number; failed: number }; history: Table };

const BAND: Record<string, [string, string]> = { cleared: ["#1a472a", "#4ecca3"], imminent: ["#4a3a12", "#f0c040"], watch: ["#2a2a3e", "#9aa0b4"] };
const URGENCY: Record<string, string> = { overdue: "#ff8080", now: "#f0c040", later: "#4ecca3" };
const LEVEL: Record<string, string> = { Critical: "#dc3545", Low: "#ff9800", Adequate: "#4ecca3" };
const LABEL_TO_CODE: Record<string, string> = { GK: "G", DEF: "D", MID: "M", FWD: "F" };

export default function WaiverWire() {
  const ctxQ = useQuery({ queryKey: ["waivers", "context"], queryFn: () => get<Context>("/api/draft/waivers/context") });
  return (
    <div className="mx-auto max-w-[1216px] space-y-5">
      <QueryState q={ctxQ} loading="Reading the league's waiver state…">
        {(ctx) => <Page ctx={ctx} />}
      </QueryState>
    </div>
  );
}

function Page({ ctx }: { ctx: Context }) {
  const [team, setTeam] = useState<number | null>(ctx.default_team);
  const [view, setView] = useState(ctx.default_view);
  const [positions, setPositions] = useState<string[]>(ctx.positions);
  const [lookahead, setLookahead] = useState(ctx.defaults.lookahead);
  const [formWeeks, setFormWeeks] = useState(ctx.defaults.form_weeks);
  const [hideLocked, setHideLocked] = useState(false);
  const [settings, setSettings] = useState(false);
  const base = `team_id=${team ?? ""}&lookahead=${lookahead}&form_weeks=${formWeeks}`;
  const codes = positions.map((p) => LABEL_TO_CODE[p]).filter(Boolean).join(",");

  const boardQ = useQuery({
    queryKey: ["waivers", "board", team, lookahead, formWeeks, hideLocked],
    queryFn: () => get<Board>(`/api/draft/waivers/board?${base}&hide_locked=${hideLocked}`),
    staleTime: 120_000,
    placeholderData: keepPreviousData,
  });
  const suggQ = useQuery({
    queryKey: ["waivers", "suggestions", team, lookahead, formWeeks, codes, view],
    queryFn: () => get<Suggestions>(`/api/draft/waivers/suggestions?${base}&positions=${codes}&view=${encodeURIComponent(view)}`),
    staleTime: 120_000,
    enabled: boardQ.isSuccess,
    placeholderData: keepPreviousData,
  });
  const board = boardQ.data?.status === "ok" ? (boardQ.data as Extract<Board, { status: "ok" }>) : null;
  const sugg = suggQ.data && suggQ.data.status === "ok" && "cards" in suggQ.data ? suggQ.data : null;
  const notes: Note[] = [];
  if (ctx.ownership_error) notes.push({ kind: "warning", text: `Unable to load league ownership: ${ctx.ownership_error}` });
  if (boardQ.data) for (const n of boardQ.data.notes) notes.push({ kind: n.kind === "error" ? "warning" : "info", text: n.text });
  if (board?.ffp) notes.push({ kind: board.ffp.kind === "warning" ? "warning" : "caption", text: board.ffp.text });
  if (sugg?.note) notes.push({ kind: "caption", text: sugg.note });
  if (ctx.queue) {
    notes.push({ kind: "caption", text: ctx.queue.caption });
    if (ctx.queue.stats_line) notes.push({ kind: "caption", text: ctx.queue.stats_line });
  }

  return (
    <>
      <PageHeader context={`Draft · Gameweek ${board?.current_gw ?? ctx.waiver_gw ?? "…"}${board ? ` · ${board.team_name}` : ""}`} title="Waiver Wire">
        <label className="flex flex-col gap-1 text-xs text-muted">Team
          <select value={String(team ?? "")} onChange={(e) => setTeam(Number(e.target.value))} className="min-h-11 rounded-lg border border-border bg-strip px-3 text-base text-text">
            {ctx.teams.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
          </select>
        </label>
        <button onClick={() => setSettings(!settings)} aria-expanded={settings} className={QUIET_BTN + " min-h-11"}>Settings</button>
        <WaiverAckButton />
      </PageHeader>

      {settings && (
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3 rounded-xl border border-border bg-strip px-4 py-3 text-sm">
          <Select label="Show" value={view} onChange={setView} options={ctx.views.map((v) => [v, v])} />
          <label className="flex flex-col gap-1 text-xs text-muted">Fixture lookahead (GWs)
            <input type="number" min={1} max={8} value={lookahead} onChange={(e) => setLookahead(Number(e.target.value))} className="min-h-10 w-20 rounded-lg border border-border bg-panel px-2 text-base text-text" />
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">Form lookback (GWs)
            <input type="number" min={1} max={5} value={formWeeks} onChange={(e) => setFormWeeks(Number(e.target.value))} className="min-h-10 w-20 rounded-lg border border-border bg-panel px-2 text-base text-text" />
          </label>
          <label className="flex min-h-10 items-center gap-2" title="Locked players cannot be picked up until the next waiver deadline. They are never suggested as transfers.">
            <input type="checkbox" checked={hideLocked} onChange={(e) => setHideLocked(e.target.checked)} /> Hide locked players
          </label>
          <div>
            <div className="mb-1 text-xs text-muted">Suggest for positions</div>
            <Chips options={ctx.positions} value={positions} onChange={setPositions} />
          </div>
          <Caption>Hold and Rent claims are always searched together. Scores are positional percentiles (0–1) against the full FPL pool.</Caption>
        </div>
      )}

      <WindowBand ctx={ctx} cards={sugg ? sugg.cards : null} notes={notes} />

      {boardQ.isPending ? (
        <Skeleton label="Building the claim board — about fifteen seconds cold, instant after that…" />
      ) : boardQ.isError ? (
        <Notice kind="warning" text={(boardQ.error as Error).message} />
      ) : !board ? null : !positions.length ? (
        <Notice kind="info" text="Select at least one position under Settings to see claim suggestions." />
      ) : (
        <QueryState q={suggQ} loading="Searching the pool…">{(s) => <Claims s={s} freeAgency={ctx.free_agency} />}</QueryState>
      )}

      {board && <BoardSections b={board} />}
      <ActivitySection />
    </>
  );
}

/** Deadline, your place in the queue, and how many claims are ready. */
function WindowBand({ ctx, cards, notes }: { ctx: Context; cards: Card[] | null; notes: Note[] }) {
  const claims = cards ? cards.filter((c) => c.kind !== "wait").length : null;
  const mix = cards && cards.length
    ? (["hold", "rent", "both", "wait"] as Kind[]).map((k) => [k, cards.filter((c) => c.kind === k).length] as const)
      .filter(([, n]) => n > 0).map(([k, n]) => k === "wait" ? `${n} for next round` : `${n} ${KIND[k].label.toLowerCase()}`).join(" · ")
    : null;
  const deadline = ctx.window_cards?.find((c) => c.label === "Next deadline");
  const rows = ctx.queue?.rows ?? [];
  const mine = rows.find((r) => r.mine);
  return (
    <div className="space-y-2">
      <div className="grid overflow-hidden rounded-2xl border border-border bg-strip md:grid-cols-3">
        <div className="border-b border-border px-5 py-4 md:border-b-0 md:border-r">
          <div className="text-xs text-muted">{ctx.free_agency ? "Free agency open · next deadline" : "Waivers process"}</div>
          <div className="mt-0.5 font-display text-[22px] font-bold">{deadline?.value ?? "—"}</div>
          <div className="text-[13px] text-[#ffcc66]">{deadline?.note ?? "Deadline unavailable"}</div>
        </div>
        <div className="border-b border-border px-5 py-4 md:border-b-0 md:border-r" title={ctx.queue?.caption}>
          <div className="text-xs text-muted">{ctx.free_agency ? "Next round's waiver order" : "Your place in the queue"}</div>
          {rows.length ? (
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              {rows.map((r) => r.mine
                ? <span key={r.pick} className="flex h-7 w-7 items-center justify-center rounded-full bg-accent text-[13px] font-bold text-[#062a19]" title="You">{r.pick}</span>
                : <span key={r.pick} title={`${r.pick}. ${r.team}`} className={`h-[22px] w-[22px] rounded-full ${mine && r.pick < mine.pick ? "bg-[#3a4356]" : "border border-[#2a3142] bg-[#1c2230]"}`} />)}
              <span className="ml-1.5 text-[13px] text-muted">of {rows.length}</span>
            </div>
          ) : <div className="mt-1 text-sm text-muted">Waiver order unavailable</div>}
        </div>
        <div className="px-5 py-4">
          <div className="text-xs text-muted">Ready to claim</div>
          <div className="mt-0.5 font-display text-[22px] font-bold">{claims == null ? "…" : claims === 0 ? "Nothing worth it" : `${claims} claim${claims !== 1 ? "s" : ""}`}</div>
          {mix && <div className="text-[13px] text-muted">{mix}</div>}
        </div>
      </div>
      <StatusStrip cells={[]} notes={notes} />
    </div>
  );
}

function outlookChip(c: Card) {
  if (!c.outlook) return null;
  const tone: Tone = c.outlook.band === "likely" ? "gain" : c.outlook.band === "contested" ? "warn" : "bad";
  return <Chip tone={tone} title={c.outlook_reason ?? undefined}>{c.outlook.label}</Chip>;
}

const KIND: Record<Kind, { label: string; tone: Tone; title: string }> = {
  hold: { label: "Hold", tone: "gain", title: "Keeper: worth holding past this week" },
  rent: { label: "Rent", tone: "plan", title: "One-week rental: expect to swap him next week" },
  both: { label: "Hold + Rent", tone: "both", title: "Good as a keeper and as a one-week rental" },
  wait: { label: "Wait", tone: "later", title: "Worth making, but better next round: it loses points this week and he is unlikely to be taken meanwhile" },
};
const SORTS: [SortKey, string][] = [["window", "Window"], ["gw", "This GW"]];

function Claims({ s, freeAgency }: { s: Suggestions; freeAgency: boolean }) {
  const [sort, setSort] = useState<SortKey>("window");
  if (s.status !== "ok" || !("cards" in s)) return <>{(s as { notes: Msg[] }).notes?.map((n, i) => <Notice key={i} kind="info" text={n.text} />)}</>;
  if (!s.cards.length)
    return <Notice kind="success" text="No claim is worth making: your roster beats everything claimable at the selected positions." />;
  const rank = sort === "window" ? "rank_window" : "rank_gw";
  const sorted = [...s.cards].sort((a, b) => a[rank] - b[rank]);
  const cards = sorted.filter((c) => c.kind !== "wait");
  const waits = sorted.filter((c) => c.kind === "wait");
  const copyText = cards.map((c) => `${c[rank]}. Claim ${c.add.player} (${c.add.team}), drop ${c.drop.player}`).join("\n");
  return (
    <div className="space-y-3">
      <section className="flex min-w-0 flex-col gap-3">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h2 className="font-display text-[22px] font-bold">This week's claims</h2>
              <div className="text-[13px] text-muted">One list. The badge says whether you'd keep him or rent him for a week.</div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
            <div role="group" aria-label="Sort claims by" className="flex items-center gap-1 rounded-full border border-border bg-strip p-1">
              <span className="px-2 text-xs text-muted">Sort by</span>
              {SORTS.map(([k, l]) => (
                <button key={k} aria-pressed={sort === k} onClick={() => setSort(k)}
                  className={`min-h-9 rounded-full px-3.5 text-[13px] font-semibold ${sort === k ? "bg-accent text-[#062a19]" : "text-muted hover:text-text"}`}>{l}</button>
              ))}
            </div>
            <CopyButton text={copyText} label="Copy claim order" className={QUIET_BTN + " min-h-11"} />
            </div>
          </div>
          {cards.length
            ? cards.map((c) => <SuggestionCard key={`${c.drop.player}>${c.add.player}`} c={c} n={c[rank]} sort={sort} />)
            : <Notice kind="success" text="No claim is worth making this round." />}
          <Caption>{freeAgency
            ? "Free agency is open: each pickup processes immediately, so work down the list in this order."
            : "Enter the claims on FPL in this order. A failed claim costs nothing (only a success moves you to the back of the queue), so long shots stay near the top."}
            {" "}Both figures are expected points gained. A keeper's window is the next six gameweeks, nearer weeks counting more; a rental's is three, already charged for the player you release.</Caption>
      </section>
      {waits.length > 0 && (
        <section className="flex min-w-0 flex-col gap-3">
          <div>
            <h2 className="font-display text-[22px] font-bold">Better next round</h2>
            <div className="text-[13px] text-muted">Worth making, but they lose points this week and the player is unlikely to be taken meanwhile. Not part of this round's claim order.</div>
          </div>
          {waits.map((c) => <SuggestionCard key={`${c.drop.player}>${c.add.player}`} c={c} n={null} sort={sort} />)}
        </section>
      )}
      {s.debug && (
        <Details title="How each position was judged">
          <Caption>Gain = expected points over the next six gameweeks (nearer weeks counting more), add minus drop; a lasting claim must clear the bar. Pairs with no projection on one side fall back to the score gap (adj. score = raw score × injury multiplier). 🚫 = cleared the bar but vetoed (the add is clearly worse rest-of-season, or worse on raw metrics).</Caption>
          {s.debug.locked_excluded > 0 && <Caption>{s.debug.locked_excluded} locked player(s) were excluded: recently dropped or added, claimable only at the next waiver deadline.</Caption>}
          {s.debug.unavailable_excluded > 0 && <Caption>{s.debug.unavailable_excluded} player(s) were excluded as unable to play: injured, suspended or unavailable.</Caption>}
          <Caption><Md text="A player missing from the lists below was **never evaluated**, which is not the same as rejected." /></Caption>
          {s.debug.sections.map((sec) => (
            <div key={sec.label}>
              <b>{sec.label}</b>
              {sec.skipped != null ? ` — skipped (${sec.skipped})` : !sec.lines.length ? " — no comparisons evaluated" : null}
              {sec.lines.map((l, i) => <div key={i} className="ml-2 text-xs"><Md text={l} /></div>)}
            </div>
          ))}
        </Details>
      )}
    </div>
  );
}

function gainText(v: number | null) {
  return v == null ? "—" : `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;
}

function weeksText(w: Card["weeks"]) {
  if (!w || w.length < 2) return null;
  return "Week by week, this one first: " + w.map((x) => gainText(x.gain).replace(/(\.\d)\d$/, "$1")).join(" · ");
}

function SuggestionCard({ c, n, sort }: { c: Card; n: number | null; sort: SortKey }) {
  const k = KIND[c.kind] ?? KIND.hold;
  const rent = c.kind === "rent";
  const weeks = rent ? null : weeksText(c.weeks);
  const windowLabel = rent ? "Next 3 GW" : "Next 6 GW";
  const fig = (on: boolean) => `text-base font-bold ${on ? "text-accent" : "text-text"}`;
  return (
    <MoveCard
      chips={<>
        {n != null && <span className="w-6 text-[13px] font-bold text-muted">#{n}</span>}
        <Chip tone="muted">{c.position}</Chip>
        <Chip tone={k.tone} title={k.title}>{k.label}</Chip>
        {c.urgency && <Chip tone={c.urgency === "URGENT" ? "bad" : "warn"}>{c.urgency.toLowerCase().replace(/^\w/, (x) => x.toUpperCase())}</Chip>}
      </>}
      right={outlookChip(c)}
      move={<MoveLine out={c.drop.player} outSub={c.drop.team} into={c.add.player} intoSub={c.add.team} />}
      figures={<>
        <span title={c.badge_title}>{windowLabel} <b className={fig(sort === "window")}>{gainText(c.gain_window)}</b></span>
        <span>This GW <b className={fig(sort === "gw")}>{gainText(c.gain_gw)}</b></span>
      </>}
      reason={c.rationale}
      notes={(c.blocker || c.thin || c.outlook_reason || (rent && c.release) || c.timing?.text || weeks || c.horizon_flat) && (
        <div className="space-y-1 border-t border-border pt-2 text-xs">
          {c.timing?.text && <div className={c.kind === "wait" ? "text-[#ffcc66]" : "text-muted"}>{c.timing.text}</div>}
          {weeks && <div className="text-muted">{weeks}</div>}
          {c.horizon_flat && <div className="text-[#e0a33e]">{c.horizon_flat}</div>}
          {c.blocker && <div style={{ color: c.blocker.firm ? "#8ab4f8" : "#e0a33e" }}>{c.blocker.text}</div>}
          {c.thin && <div className="text-[#e0a33e]">{c.thin}</div>}
          {rent && c.release && <div className="text-[#8ab4f8]">{c.release.text}</div>}
          {c.outlook_reason && <div className="text-muted">{c.outlook ? `${c.outlook.label}: ` : ""}{c.outlook_reason}</div>}
        </div>
      )}
    />
  );
}

function Select({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: [string, string][] }) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-xs text-muted">{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} className="min-h-10 rounded-lg border border-border bg-panel px-2 text-base">
        {options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select>
    </label>
  );
}

function Chips({ options, value, onChange }: { options: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {options.map((o) => {
        const on = value.includes(o);
        return (
          <button key={o} aria-pressed={on} onClick={() => onChange(on ? value.filter((x) => x !== o) : [...value, o])}
            className={`min-h-9 rounded-full px-3.5 text-[13px] font-semibold ${on ? "bg-[#1f2a3d] text-[#f4f6fa]" : "border border-border text-muted hover:text-text"}`}>
            {o}
          </button>
        );
      })}
    </div>
  );
}

function Details({ title, children, open }: { title: string; children: React.ReactNode; open?: boolean }) {
  return (
    <details open={open} className="rounded-xl border border-border bg-strip px-4 py-3 text-sm">
      <summary className="cursor-pointer font-semibold">{title}</summary>
      <div className="mt-3 space-y-2">{children}</div>
    </details>
  );
}

function BoardSections({ b }: { b: Extract<Board, { status: "ok" }> }) {
  const [avPos, setAvPos] = useState(["GK", "DEF", "MID", "FWD"]);
  const [search, setSearch] = useState("");
  const avail = b.available.rows;
  const shown = useMemo(() => {
    const codes = new Set(avPos.map((p) => LABEL_TO_CODE[p]));
    return avail.filter((r) => codes.has(LABEL_TO_CODE[String(r.Position).toUpperCase()] ?? String(r.Position)) && nameMatches(r, search, ["Player"]));
  }, [avail, avPos, search]);
  const nLocked = shown.filter((r) => String(r.Status ?? "").startsWith("🔒")).length;
  return (
    <>
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-[22px] font-bold">Available players</h2>
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <Chips options={["GK", "DEF", "MID", "FWD"]} value={avPos} onChange={setAvPos} />
            <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search" aria-label="Search available players"
              className="min-h-9 w-48 rounded-full border border-border bg-strip px-3.5 text-base" />
          </div>
        </div>
        {!shown.length ? (
          <Notice kind="info" text={avPos.length ? "No available players at the selected positions." : "Select at least one position to see the board."} />
        ) : (
          <>
            <StyledTable table={{ columns: b.available.columns, rows: shown }} opts={{ positive: ["1GW", "ROS", "Transfer Score"], keyColumns: ["Position", "Proj Pts", "Transfer Score"], maxHeight: 500, format: pyFormats(b.available_formats) }} />
            <Caption>
              {shown.length !== avail.length ? `Showing ${shown.length} of ${avail.length} available players.` : `${avail.length} available players.`}
              {nLocked > 0 && ` 🔒 ${nLocked} are locked: recently dropped or added, so they cannot be picked up until the next waiver deadline. They are ranked here for planning but never proposed.`}
            </Caption>
          </>
        )}
      </section>
      <Details title={`Your squad · ${b.team_name}`}>
        {Object.keys(b.depth).length > 0 && (
          <div className="flex flex-wrap items-center gap-6 text-sm">
            <b className="text-muted">Squad depth</b>
            {(["G", "D", "M", "F"] as const).map((p) => {
              const d = b.depth[p];
              if (!d || !d.total) return null;
              const colour = LEVEL[d.level] ?? "#888";
              return (
                <span key={p} className="flex items-center gap-1.5">
                  <b>{{ G: "GK", D: "DEF", M: "MID", F: "FWD" }[p]}</b>
                  <span className="text-muted">{d.healthy + d.doubtful * 0.5}/{d.total}</span>
                  {d.level !== "Adequate" && <b style={{ color: colour }}>{d.level}</b>}
                </span>
              );
            })}
          </div>
        )}
        {b.roster ? (
          <StyledTable table={b.roster} opts={{ positive: ["1GW", "ROS", "Keep Score"], keyColumns: ["Position", "Proj Pts", "Keep Score"], format: pyFormats(b.roster_formats) }} />
        ) : (
          <Notice kind="info" text="No roster data available for this team." />
        )}
      </Details>
      <Details title={`Returning from injury${b.returning.cards.length ? ` · ${b.returning.cards.length}` : ""}`}>
        <Returning r={b.returning} />
      </Details>
    </>
  );
}

function Returning({ r }: { r: Extract<Board, { status: "ok" }>["returning"] }) {
  return (
    <section className="space-y-2">
      <Caption><Md text="Players who are **not playing now** but were productive regulars in their last full season -- and who you could still claim. Nothing else on this page can see them: the board above is built from Rotowire's weekly projections, and a player who has not featured is not in it. Ordered by **when you have to claim**, not by when he returns — the better a player is, the earlier the rest of the league takes him." /></Caption>
      {r.notes.map((n, i) => (n.kind === "warning" ? <Notice key={i} kind="warning" text={n.text} /> : <Caption key={i}>{n.text}</Caption>))}
      {!r.cards.length ? (
        !r.notes.length && <Notice kind="info" text="No claimable player is returning from a spell out with the pedigree to be worth a claim." />
      ) : (
        <div className="overflow-hidden rounded-xl border border-border bg-panel">
          {r.cards.map((c) => (
            <div key={c.player} className="border-b border-rule px-3 py-2">
              <div className="flex items-center justify-between gap-3">
                <div><b>{c.player}</b> <span className="text-[#9aa0b4]">{c.team} · {c.position}</span></div>
                <div className="flex items-center gap-2 whitespace-nowrap text-sm">
                  <span className="rounded-full px-2 py-0.5 text-xs" style={{ background: BAND[c.band]?.[0], color: BAND[c.band]?.[1] }}>{c.band_label}</span>
                  <span className="text-[#9aa0b4]">top {c.top_pct}%</span>
                  <span className="font-semibold" style={{ color: URGENCY[c.urgency_tone] }}>{c.urgency}</span>
                </div>
              </div>
              <div className="mt-1 text-sm text-[#9aa0b4]"><Md text={c.detail.join(" · ")} /></div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function ActivitySection() {
  const q = useQuery({ queryKey: ["waivers", "activity"], queryFn: () => get<Activity>("/api/draft/waivers/activity") });
  const [team, setTeam] = useState("All");
  const [type, setType] = useState("All");
  const [result, setResult] = useState("All");
  return (
    <Details title="League transfer activity">
      <QueryState q={q} loading="Loading transactions…">
        {(a) => {
          if (!a.available) return <Notice kind="info" text="No transaction data available for this league." />;
          const rows = a.history.rows.filter((r: Row) =>
            (team === "All" || r.Team === team) && (type === "All" || r.Type === type) && (result === "All" || r.Result === result));
          const data: Data[] = [
            { type: "bar", name: "Free Transfers", x: a.summary.rows.map((r) => String(r.Team)), y: a.summary.rows.map((r) => Number(r["Free Transfers"])), marker: { color: "#4ecca3" }, text: a.summary.rows.map((r) => String(r["Free Transfers"])), textposition: "inside" },
            { type: "bar", name: "Accepted Waivers", x: a.summary.rows.map((r) => String(r.Team)), y: a.summary.rows.map((r) => Number(r["Accepted Waivers"])), marker: { color: "#0f3460" }, text: a.summary.rows.map((r) => String(r["Accepted Waivers"])), textposition: "inside" },
          ];
          return (
            <>
              <div className="grid grid-cols-3 gap-3">
                {([["🔄", a.totals.free, "Free Transfers", "#4ecca3"], ["✅", a.totals.accepted, "Accepted Waivers", "#3498db"], ["❌", a.totals.failed, "Failed Waivers", "#e74c3c"]] as const).map(([icon, v, l, c]) => (
                  <div key={l} className="card items-center text-center">
                    <div className="text-xl">{icon}</div>
                    <div className="text-3xl font-bold" style={{ color: c }}>{v}</div>
                    <div className="text-sm text-muted">{l}</div>
                  </div>
                ))}
              </div>
              <Chart data={data} layout={{ barmode: "stack", title: { text: "Transfer Activity by Team" }, xaxis: { title: { text: "Team" }, tickangle: a.summary.rows.length > 6 ? 45 : 0 }, yaxis: { title: { text: "Number of Transfers" } }, legend: { orientation: "h", y: 1.08, x: 1, xanchor: "right" } }} height={400} />
              <SectionTitle>Transfer History</SectionTitle>
              <div className="flex flex-wrap gap-4 text-sm">
                <Select label="Team" value={team} onChange={setTeam} options={["All", ...uniqueSorted(a.history.rows, "Team")].map((v) => [v, v])} />
                <Select label="Type" value={type} onChange={setType} options={["All", ...uniqueSorted(a.history.rows, "Type")].map((v) => [v, v])} />
                <Select label="Result" value={result} onChange={setResult} options={["All", ...uniqueSorted(a.history.rows, "Result")].map((v) => [v, v])} />
              </div>
              <StyledTable table={{ columns: a.history.columns, rows }} opts={{ maxHeight: 400, left: ["Player In", "Player Out"], keyColumns: ["Team", "Player In", "Player Out"] }} />
            </>
          );
        }}
      </QueryState>
    </Details>
  );
}
