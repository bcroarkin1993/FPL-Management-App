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
  holds: string[];
  default_hold: string;
  positions: string[];
  defaults: { lookahead: number; form_weeks: number };
}
interface Side { player: string; team: string; proj: number | null; mgw: number | null; injury: string; value: unknown; season_pts: unknown; form?: unknown }
interface Card {
  lane: string; position: string; badge: string; badge_title: string; urgency: string | null;
  outlook: { band: string; label: string } | null; outlook_reason: string | null;
  drop: Side; add: Side; mgw_label: string; rationale: string;
  blocker: { firm: boolean; text: string } | null; thin: string | null; release: { text: string } | null;
}
interface Plan { title: string; caption: string; rows: { priority: number; drop: string; add: string; add_team: string; outlook: string }[] }
type Suggestions =
  | { status: string; notes: Msg[] }
  | {
      status: "ok"; note: string | null; total_found: number; hold: Card[]; rent: Card[]; plans: Plan[];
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

const TONES: Record<string, string> = { green: "#4ecca3", blue: "#3498db", orange: "#ff9800", purple: "#9b7fd4" };
const OUTLOOK: Record<string, [string, string]> = { likely: ["#1a472a", "#4ecca3"], contested: ["#4a3a12", "#f0c040"], long_shot: ["#4a1f1f", "#ff8080"] };
const BAND: Record<string, [string, string]> = { cleared: ["#1a472a", "#4ecca3"], imminent: ["#4a3a12", "#f0c040"], watch: ["#2a2a3e", "#9aa0b4"] };
const URGENCY: Record<string, string> = { overdue: "#ff8080", now: "#f0c040", later: "#4ecca3" };
const LEVEL: Record<string, string> = { Critical: "#dc3545", Low: "#ff9800", Adequate: "#4ecca3" };
const LABEL_TO_CODE: Record<string, string> = { GK: "G", DEF: "D", MID: "M", FWD: "F" };

export default function WaiverWire() {
  const ctxQ = useQuery({ queryKey: ["waivers", "context"], queryFn: () => get<Context>("/api/draft/waivers/context") });
  return (
    <div className="mx-auto max-w-[1400px] space-y-5">
      <div>
        <h1 className="text-3xl font-bold">🔁 Waiver Wire Assistant</h1>
        <p className="text-sm text-muted">Blends weekly projections, recent form, fixture difficulty, and injury status to suggest transfers.</p>
      </div>
      <QueryState q={ctxQ} loading="Reading the league's waiver state…">
        {(ctx) => <Page ctx={ctx} />}
      </QueryState>
    </div>
  );
}

function Page({ ctx }: { ctx: Context }) {
  const [team, setTeam] = useState<number | null>(ctx.default_team);
  const [view, setView] = useState(ctx.default_view);
  const [hold, setHold] = useState(ctx.default_hold);
  const [positions, setPositions] = useState<string[]>(ctx.positions);
  const [lookahead, setLookahead] = useState(ctx.defaults.lookahead);
  const [formWeeks, setFormWeeks] = useState(ctx.defaults.form_weeks);
  const [hideLocked, setHideLocked] = useState(false);
  const base = `team_id=${team ?? ""}&lookahead=${lookahead}&form_weeks=${formWeeks}`;
  const codes = positions.map((p) => LABEL_TO_CODE[p]).filter(Boolean).join(",");

  const boardQ = useQuery({
    queryKey: ["waivers", "board", team, lookahead, formWeeks, hideLocked],
    queryFn: () => get<Board>(`/api/draft/waivers/board?${base}&hide_locked=${hideLocked}`),
    staleTime: 120_000,
    placeholderData: keepPreviousData,
  });
  const suggQ = useQuery({
    queryKey: ["waivers", "suggestions", team, lookahead, formWeeks, codes, hold, view],
    queryFn: () => get<Suggestions>(`/api/draft/waivers/suggestions?${base}&positions=${codes}&hold=${encodeURIComponent(hold)}&view=${encodeURIComponent(view)}`),
    staleTime: 120_000,
    enabled: boardQ.isSuccess,
    placeholderData: keepPreviousData,
  });

  return (
    <>
      {ctx.ownership_error && <Notice kind="warning" text={`Unable to load league ownership: ${ctx.ownership_error}`} />}
      {ctx.window_cards && (
        <div className="grid grid-cols-4 gap-3">
          {ctx.window_cards.map((c) => (
            <div key={c.label} className="card items-center text-center">
              <div className="text-xl">{c.icon}</div>
              <div className="font-bold" style={{ color: TONES[c.tone] }}>{c.value}</div>
              <div className="text-sm">{c.label}</div>
              <div className="text-xs text-dim">{c.note}</div>
            </div>
          ))}
        </div>
      )}
      {ctx.queue && <Queue q={ctx.queue} />}

      <section className="space-y-3">
        <SectionTitle>Transfer Suggestions</SectionTitle>
        <div className="flex flex-wrap items-end gap-4 text-sm">
          <Select label="Your Team" value={String(team ?? "")} onChange={(v) => setTeam(Number(v))} options={ctx.teams.map((t) => [String(t.id), t.label])} />
          <Select label="Show" value={view} onChange={setView} options={ctx.views.map((v) => [v, v])} />
          <Select label="Hold for" value={hold} onChange={setHold} options={ctx.holds.map((v) => [v, v])} />
          <div>
            <div className="mb-1 text-xs text-muted">Suggest for positions</div>
            <Chips options={ctx.positions} value={positions} onChange={setPositions} />
          </div>
        </div>
        <details className="rounded-lg border border-border px-3 py-2 text-sm">
          <summary className="cursor-pointer font-semibold">Filters</summary>
          <div className="mt-2 flex flex-wrap items-center gap-5">
            <label className="flex items-center gap-2">Upcoming GWs to average FDR
              <input type="number" min={1} max={8} value={lookahead} onChange={(e) => setLookahead(Number(e.target.value))} className="w-14 rounded border border-border bg-panel px-1" />
            </label>
            <label className="flex items-center gap-2">Form lookback GWs
              <input type="number" min={1} max={5} value={formWeeks} onChange={(e) => setFormWeeks(Number(e.target.value))} className="w-14 rounded border border-border bg-panel px-1" />
            </label>
            <label className="flex items-center gap-2" title="Locked players cannot be picked up until the next waiver deadline. They are never suggested as transfers.">
              <input type="checkbox" checked={hideLocked} onChange={(e) => setHideLocked(e.target.checked)} /> Hide locked players
            </label>
          </div>
          <Caption>Scores use positional percentiles (0-1) against the full FPL pool. A score of 0.85 = top 15% at this position. Weights auto-adjust by gameweek.</Caption>
        </details>
        <Caption>Ownership snapshot: {ctx.owned_names} owned player names found.</Caption>

        {boardQ.isPending ? (
          <Skeleton label="Building the claim board — about fifteen seconds cold, instant after that…" />
        ) : boardQ.isError ? (
          <Notice kind="warning" text={(boardQ.error as Error).message} />
        ) : boardQ.data.status !== "ok" ? (
          <>{boardQ.data.notes.map((n, i) => <Notice key={i} kind={n.kind === "error" ? "warning" : "info"} text={n.text} />)}</>
        ) : (
          <>
            {boardQ.data.notes.map((n, i) => <Notice key={i} kind={n.kind === "error" ? "warning" : "info"} text={n.text} />)}
            {"ffp" in boardQ.data && boardQ.data.ffp && (boardQ.data.ffp.kind === "warning" ? <Notice kind="warning" text={boardQ.data.ffp.text} /> : <Caption><Md text={boardQ.data.ffp.text} /></Caption>)}
            {!positions.length ? (
              <Notice kind="info" text="Select at least one position above to see transfer suggestions." />
            ) : (
              <QueryState q={suggQ} loading="Searching the pool…">{(s) => <SuggestionsView s={s} />}</QueryState>
            )}
          </>
        )}
      </section>

      {boardQ.data?.status === "ok" && <BoardSections b={boardQ.data as Extract<Board, { status: "ok" }>} />}
      <ActivitySection />
    </>
  );
}

function Select({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: [string, string][] }) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-xs text-muted">{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} className="rounded-md border border-border bg-panel px-2 py-1.5">
        {options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select>
    </label>
  );
}

function Chips({ options, value, onChange }: { options: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <div className="flex flex-wrap gap-1">
      {options.map((o) => {
        const on = value.includes(o);
        return (
          <button key={o} onClick={() => onChange(on ? value.filter((x) => x !== o) : [...value, o])}
            className={`rounded border px-2 py-0.5 text-xs ${on ? "border-accent-alt text-accent-alt" : "border-border text-muted hover:text-text"}`}>
            {o}
          </button>
        );
      })}
    </div>
  );
}

function Details({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <details className="rounded-lg border border-border px-3 py-2 text-sm">
      <summary className="cursor-pointer font-semibold">{title}</summary>
      <div className="mt-2 space-y-2">{children}</div>
    </details>
  );
}

function Queue({ q }: { q: NonNullable<Context["queue"]> }) {
  return (
    <Details title={q.title}>
      <div className="card !p-2">
        {q.rows.map((r) => (
          <div key={r.pick} className="px-2 py-1" style={{ color: r.mine ? "#4ecca3" : undefined }}>
            <b>{r.pick}.</b> {r.team}{r.mine ? " ← you" : ""}
          </div>
        ))}
      </div>
      <Caption><Md text={q.caption} /></Caption>
      {q.stats_line && <Caption><Md text={q.stats_line} /></Caption>}
    </Details>
  );
}

function SuggestionsView({ s }: { s: Suggestions }) {
  if (s.status !== "ok" || !("hold" in s)) return <>{(s as { notes: Msg[] }).notes?.map((n, i) => <Notice key={i} kind="info" text={n.text} />)}</>;
  const both = s.hold.length > 0 && s.rent.length > 0;
  if (!s.hold.length && !s.rent.length)
    return <Notice kind="info" text="No beneficial transfers found. Your roster looks strong at all positions." />;
  return (
    <div className="space-y-3">
      {s.note && <Caption><Md text={s.note} /></Caption>}
      {s.hold.length > 0 && (
        <>
          {both && (
            <>
              <h5 className="font-semibold">📌 Hold — rest-of-season upgrades</h5>
              <Caption>Ranked on durable value, so a player with a thin season behind him ranks low here even when he is this week's best play. That is what the rental lane below is for.</Caption>
            </>
          )}
          {s.hold.map((c, i) => <SuggestionCard key={`h${i}`} c={c} />)}
        </>
      )}
      {s.rent.length > 0 && (
        <>
          {both && (
            <>
              <h5 className="font-semibold">⚡ Rent — just this week</h5>
              <Caption><Md text="Ranked on **this gameweek's** projection, and charged only for the player you release: the one you claim goes back on the wire next week, so his own future never enters. **Release cost** is what dropping your player actually costs once the wire's replacement is counted — at or near zero means someone of his standard is claimable at that position, so the rental is close to free. The two lanes can want the same roster slot, so treat them as alternatives rather than a combined plan." /></Caption>
            </>
          )}
          {s.rent.map((c, i) => <SuggestionCard key={`r${i}`} c={c} />)}
        </>
      )}
      {s.plans.map((p) => (
        <Details key={p.title} title={p.title}>
          <Caption><Md text={p.caption} /></Caption>
          <div className="card !p-2">
            {p.rows.map((r) => (
              <div key={r.priority} className="px-2 py-1">
                <b>{r.priority}.</b> Drop {r.drop} → claim <b>{r.add}</b> ({r.add_team}){r.outlook && <span className="text-dim"> ({r.outlook})</span>}
              </div>
            ))}
          </div>
        </Details>
      ))}
      {s.debug && (
        <Details title="Transfer Analysis">
          <Caption>Shows how each position was evaluated. Gap = best available adj. score − worst roster adj. score. Adj. score = raw score × injury multiplier. 🚫 = passed score threshold but vetoed by sanity check (ADD worse on raw metrics).</Caption>
          {s.debug.locked_excluded > 0 && <Caption>🔒 {s.debug.locked_excluded} locked player(s) were excluded from consideration — they were recently dropped or added and only become claimable at the next waiver deadline.</Caption>}
          {s.debug.unavailable_excluded > 0 && <Caption>🚑 {s.debug.unavailable_excluded} player(s) were excluded as unable to play — injured, suspended or unavailable.</Caption>}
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

function SuggestionCard({ c }: { c: Card }) {
  const side = (s: Side, label: string, colour: string, right = false) => (
    <div className={`flex-1 ${right ? "text-right" : ""}`}>
      <div className="text-xs font-bold" style={{ color: colour }}>{label}</div>
      <div className="font-bold">{s.player} ({s.team})</div>
      <div className="text-sm text-[#999]">
        {label === "DROP" ? `Keep: ${s.value}` : `Score: ${s.value}`} • GW:{" "}
        {s.proj != null ? `${s.proj.toFixed(1)} pts` : <span className="text-[#e67e22]">No proj</span>}
        {s.mgw != null && ` • ${c.mgw_label}: ${s.mgw.toFixed(1)}`} • Season: {String(s.season_pts)} pts
        {label === "ADD" && ` • Form: ${String(s.form)}`} • {s.injury}
      </div>
    </div>
  );
  return (
    <div className="card">
      <div className="mb-2 flex justify-between">
        <div className="flex flex-wrap gap-2">
          <span className="rounded-full bg-[#0f3460] px-3 py-0.5 text-sm font-bold">{c.position}</span>
          {c.urgency && <span className="rounded-full px-3 py-0.5 text-sm font-bold text-white" style={{ background: c.urgency === "URGENT" ? "#dc3545" : "#ff9800" }}>{c.urgency}</span>}
          {c.outlook && <span className="rounded-full px-3 py-0.5 text-sm font-bold" style={{ background: OUTLOOK[c.outlook.band]?.[0], color: OUTLOOK[c.outlook.band]?.[1] }}>{c.outlook.label}</span>}
        </div>
        <span title={c.badge_title} className="rounded-full bg-[#1a472a] px-3 py-0.5 text-sm font-bold text-accent-alt">{c.badge}</span>
      </div>
      <div className="flex items-center gap-4">
        {side(c.drop, "DROP", "#e74c3c")}
        <div className="text-2xl text-dim">→</div>
        {side(c.add, "ADD", "#4ecca3", true)}
      </div>
      <div className="mt-2 border-t border-border pt-1.5 text-sm italic text-[#aaa]">{c.rationale}</div>
      {c.blocker && <div className="mt-1 text-xs" style={{ color: c.blocker.firm ? "#8ab4f8" : "#e0a33e" }}>{c.blocker.text}</div>}
      {c.thin && <div className="mt-1 text-xs text-[#e0a33e]">⚠ {c.thin}</div>}
      {c.release && <div className="mt-1 text-xs text-[#8ab4f8]">{c.release.text}</div>}
      {c.outlook_reason && <div className="mt-1 text-xs text-dim">{c.outlook_reason}</div>}
    </div>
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
      <hr className="border-border" />
      <Returning r={b.returning} />
      <hr className="border-border" />
      <section className="space-y-2">
        <SectionTitle>Your Squad — {b.team_name}</SectionTitle>
        {Object.keys(b.depth).length > 0 && (
          <div className="card flex-row flex-wrap items-center gap-6 !py-2 text-sm">
            <b className="text-muted">Squad Depth</b>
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
          <StyledTable table={b.roster} opts={{ positive: ["1GW", "ROS", "Keep Score"], format: pyFormats(b.roster_formats) }} />
        ) : (
          <Notice kind="info" text="No roster data available for this team." />
        )}
      </section>
      <hr className="border-border" />
      <section className="space-y-2">
        <SectionTitle>Available Players (ranked)</SectionTitle>
        <div className="flex flex-wrap items-center gap-4 text-sm">
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search player" className="w-52 rounded-md border border-border bg-panel px-2 py-1.5" />
          <Chips options={["GK", "DEF", "MID", "FWD"]} value={avPos} onChange={setAvPos} />
        </div>
        {!shown.length ? (
          <Notice kind="info" text={avPos.length ? "No available players at the selected positions." : "Select at least one position to see the board."} />
        ) : (
          <>
            <Caption>
              {shown.length !== avail.length ? `Showing ${shown.length} of ${avail.length} available players.` : `${avail.length} available players.`}
              {nLocked > 0 && ` 🔒 ${nLocked} are locked — recently dropped or added, so they cannot be picked up until the next waiver deadline. They are ranked here for waiver planning but are never proposed as transfers.`}
            </Caption>
            <StyledTable table={{ columns: b.available.columns, rows: shown }} opts={{ positive: ["1GW", "ROS", "Transfer Score"], maxHeight: 500, format: pyFormats(b.available_formats) }} />
          </>
        )}
      </section>
    </>
  );
}

function Returning({ r }: { r: Extract<Board, { status: "ok" }>["returning"] }) {
  return (
    <section className="space-y-2">
      <SectionTitle>Returning from injury</SectionTitle>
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
    <section className="space-y-3">
      <hr className="border-border" />
      <h2 className="text-2xl font-bold">📊 League Transfer Activity</h2>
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
              <StyledTable table={{ columns: a.history.columns, rows }} opts={{ maxHeight: 400, left: ["Player In", "Player Out"] }} />
            </>
          );
        }}
      </QueryState>
    </section>
  );
}
