/**
 * Season decisions -- the decision ledger (fpl/decisions_service). For every
 * finished gameweek: what your lineup scored, what the app's own pre-deadline
 * projections would have picked from the same fifteen, and the best XI in
 * hindsight. Then every transfer or claim, scored over the four gameweeks
 * from the one it was made for.
 */
import { useQuery } from "@tanstack/react-query";
import { get } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Notice, QueryState, SectionTitle } from "../../components/ui";

interface Week {
  gw: number; chip: string | null; yours: number; app: number | null; best: number;
  app_gain: number | null; same_xi: boolean | null; same_captain: boolean | null; app_note: string | null;
}
interface Move { gw: number; in_name: string; out_name: string; in_pts: number; out_pts: number; net: number; gws: number; complete: boolean }
interface Ledger {
  available: boolean; reason?: string; weeks: Week[]; transfers: Move[]; skipped: number[];
  summary: { weeks: number; yours: number; best: number; left_behind: number; app_weeks: number;
    app_gain: number; diverged_weeks: number; diverged_gain: number; missing_app_weeks: number[] };
  transfer_summary: { count: number; complete: number; net: number; hits: number; window: number };
}
interface Decisions { classic: Ledger | null; draft: Ledger | null }

const GREEN = "#00ff87";
const RED = "#ff4757";
const signed = (n: number) => (n > 0 ? `+${n}` : String(n));
const tone = (n: number) => (n > 0 ? GREEN : n < 0 ? RED : "#e0e0e0");

function Stat({ label, value, colour = "#e0e0e0", hint }: { label: string; value: string | number; colour?: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel px-3 py-2.5 text-center">
      <div className="text-[11px] uppercase tracking-wide text-muted">{label}</div>
      <div className="text-xl font-bold" style={{ color: colour }}>{value}</div>
      {hint && <div className="text-[11px] text-muted">{hint}</div>}
    </div>
  );
}

function verdict(s: Ledger["summary"]): string {
  if (s.app_weeks === 0) return "No gameweek has a snapshot of the app's projections yet, so its lineups cannot be scored.";
  if (s.diverged_weeks === 0) return `You played the app's lineup in all ${s.app_weeks} gameweeks it can be scored.`;
  const who = s.diverged_gain > 0 ? "The app's picks would have scored" : s.diverged_gain < 0 ? "Your picks scored" : "The two scored the same";
  const n = Math.abs(s.diverged_gain);
  return `You and the app differed in ${s.diverged_weeks} of ${s.app_weeks} gameweeks. ${who}${n ? ` ${n} more in those weeks` : ""}.`;
}

function FormatLedger({ title, led, classic }: { title: string; led: Ledger; classic: boolean }) {
  if (!led.available) return (
    <div className="space-y-2"><SectionTitle>{title}</SectionTitle><Notice kind="warning" text={led.reason ?? "The ledger could not be built."} /></div>
  );
  const s = led.summary, t = led.transfer_summary;
  const rows = led.weeks.map((w) => ({
    GW: w.gw, Chip: w.chip ?? "", You: w.yours, App: w.app ?? "—", Best: w.best,
    "App − you": w.app_gain ?? "—",
    "Same XI": w.same_xi == null ? "—" : w.same_xi ? "✓" : "✗",
    ...(classic ? { "Same C": w.same_captain == null ? "—" : w.same_captain ? "✓" : "✗" } : {}),
  }));
  const moves = led.transfers.slice().reverse().map((m) => ({
    GW: m.gw, Out: m.out_name, In: m.in_name, "Out pts": m.out_pts, "In pts": m.in_pts,
    Net: m.net, Window: m.complete ? `${m.gws} GWs` : `${m.gws} of ${t.window} so far`,
  }));
  return (
    <div className="space-y-3">
      <SectionTitle>{title}</SectionTitle>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="You scored" value={s.yours} hint={`${s.weeks} gameweeks`} />
        <Stat label="Best possible" value={s.best} hint="same fifteen, hindsight" />
        <Stat label="Left behind" value={s.left_behind} colour={s.left_behind > 0 ? RED : GREEN} />
        <Stat label="App's lineups vs yours" value={signed(s.app_gain)} colour={tone(s.app_gain)}
              hint={`${s.app_weeks} scored gameweeks`} />
      </div>
      <Notice kind="info" text={verdict(s)} />
      <StyledTable table={{ columns: Object.keys(rows[0] ?? {}), rows: rows as never }}
        opts={{ sortable: false, cell: { "App − you": (v) => typeof v === "number"
          ? <span style={{ color: tone(v), fontWeight: 600 }}>{signed(v)}</span> : String(v ?? "—") } }} />
      {s.missing_app_weeks.length > 0 && (
        <Caption>No snapshot of the app's projections for GW{s.missing_app_weeks.join(", GW")}, so only your lineup and the best are shown there.</Caption>
      )}
      <Caption>
        App = the XI from the app's archived pre-deadline projections, bench ordered by points-if-he-plays
        {classic ? ", armband on the top projection" : ""}, with FPL's auto-subs. The snapshot can be a few hours
        older than what My Week showed you at the deadline. Best = the best legal XI{classic ? " and armband" : ""} knowing the scores.
      </Caption>

      <div className="pt-2">
        <div className="mb-1 text-sm font-semibold">{classic ? "Transfers" : "Waiver and free-agent claims"}</div>
        <div className="mb-2 grid grid-cols-3 gap-2">
          <Stat label={classic ? "Transfers" : "Claims"} value={t.count} />
          <Stat label={`Net over ${t.window} GWs`} value={signed(t.net)} colour={tone(t.net)} hint={`${t.complete} with a full window`} />
          {classic ? <Stat label="Hits taken" value={t.hits ? `−${t.hits}` : 0} /> : <Stat label="Per claim" value={t.complete ? (t.net / t.complete).toFixed(1) : "—"} />}
        </div>
        {moves.length === 0 ? <Caption>None made yet.</Caption> : (
          <StyledTable table={{ columns: Object.keys(moves[0] ?? {}), rows: moves as never }}
            opts={{ sortable: false, left: ["Out", "In"], maxHeight: 420, cell: {
              Net: (v) => <span style={{ color: tone(Number(v)), fontWeight: 600 }}>{signed(Number(v))}</span> } }} />
        )}
        <Caption>Points the player brought in scored against the player sent out, from the gameweek of the move, whether or not either started for you. The net counts only moves whose window has finished.</Caption>
      </div>
    </div>
  );
}

export default function Decisions() {
  const q = useQuery({ queryKey: ["review", "decisions"], queryFn: () => get<Decisions>("/api/fpl/review/decisions"),
    staleTime: 10 * 60 * 1000 });
  return (
    <QueryState q={q} loading="Scoring every finished gameweek…">{(d) => (
      (d.classic || d.draft) ? (
        <div className={`grid gap-6 ${d.classic && d.draft ? "xl:grid-cols-2" : ""}`}>
          {d.classic && <FormatLedger title="🏆 Classic" led={d.classic} classic />}
          {d.draft && <FormatLedger title="📋 Draft" led={d.draft} classic={false} />}
        </div>
      ) : <Notice kind="info" text="Set your Classic or Draft team on League Setup to see your decisions." />
    )}</QueryState>
  );
}
