/**
 * League Setup -- which Draft and Classic leagues and teams the app works
 * from, past seasons for Season Wrapped, and the optional FPL credential.
 * Saved to league_settings.json / .fpl_auth.json on this machine (never
 * committed). Every save re-resolves against the live FPL APIs.
 * From fpl/league_setup_service, which the legacy page reads too.
 */
import { useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiFetch, get } from "../../lib/api";
import { Caption, Md, Notice, QueryState, SectionTitle } from "../../components/ui";

interface League { id: number; name: string }
interface Manual { rank?: number; total_points?: number; wins?: number; draws?: number; losses?: number }
interface DraftRow { season: string; league_id: number | null; team_id: number | null; team_name: string | null; manual_stats: Manual | null; _env_only?: boolean }
interface ClassicRow { season: string; league_id: number | null; league_name: string | null; manual_stats: Manual | null; _env_only?: boolean }
interface Page {
  season: string;
  stale_sections: string[];
  draft: { league_id: number | null; team_id: number | null; team_name: string; locked: boolean; reachable: boolean; archived_as: string | null };
  classic: { leagues: League[]; ok_leagues: League[]; stale_leagues: League[]; archived_as: string | null; team_id: number | null; team_name: string; locked: boolean };
  draft_history: DraftRow[];
  classic_history: ClassicRow[];
  auth: { connected: boolean; cookie_chars: number; has_bearer: boolean; saved_at: string | null };
}
type Auth = Page["auth"];

class HttpError extends Error { constructor(public status: number, msg: string) { super(msg); } }
async function post<T>(url: string, body?: unknown): Promise<T> {
  const r = await apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!r.ok) {
    const t = await r.text(); let m = t;
    try { const d = JSON.parse(t).detail; m = typeof d === "string" ? d : Array.isArray(d) ? d.map((x: { msg: string }) => x.msg).join("; ") : t; } catch { /* plain text */ }
    throw new HttpError(r.status, m);
  }
  return r.json() as Promise<T>;
}

const input = "mt-1 rounded border border-border bg-panel-2 px-2 py-1.5 text-sm text-text";
const btn = "rounded-md border border-border px-3 py-1.5 text-sm hover:text-text disabled:opacity-40";
const primary = "rounded-md bg-[#ff4757] px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50";
const digits = (s: string) => /^\d+$/.test(s.trim());
const SEASON = /^\d{4}\/\d{2}$/;

function usePageWrite<B>(url: string, onDone?: () => void) {
  const qc = useQueryClient();
  return useMutation({ mutationFn: (b: B) => post<Page>(url, b), onSuccess: (d) => { qc.setQueryData(["setup", "page"], d); onDone?.(); } });
}

function Panel({ title, children }: { title: ReactNode; children: ReactNode }) {
  return <div className="space-y-3 rounded-lg border border-border bg-panel p-4"><div className="text-lg font-bold">{title}</div>{children}</div>;
}
function Err({ e }: { e: unknown }) { return e ? <Notice kind="warning" text={(e as Error).message} /> : null; }
function Locked({ children }: { children: ReactNode }) { return <div className="space-y-1 rounded-md border border-accent/30 bg-accent/5 px-3 py-2 text-sm">{children}</div>; }

/** Unlock asks first: these IDs drive every page in the app. */
function UnlockGate({ what, onUnlock }: { what: string; onUnlock: () => void }) {
  const [asking, setAsking] = useState(false);
  if (!asking) return <button className={btn} onClick={() => setAsking(true)}>Unlock to edit</button>;
  return (
    <div className="space-y-2">
      <Notice kind="warning" text={`Unlocking lets you change ${what}. This changes live data across the app. Are you sure?`} />
      <div className="flex gap-2"><button className={primary} onClick={onUnlock}>Yes, unlock</button><button className={btn} onClick={() => setAsking(false)}>Cancel</button></div>
    </div>
  );
}

// ------------------------------------------------------------------ Draft
function DraftSection({ p }: { p: Page }) {
  const d = p.draft;
  const [editing, setEditing] = useState(!d.locked);
  const [leagueId, setLeagueId] = useState(String(d.league_id ?? ""));
  const [found, setFound] = useState<{ league_id: number; entries: League[] } | null>(null);
  const [team, setTeam] = useState<number | null>(null);
  const lookup = useMutation({
    mutationFn: () => post<{ league_id: number; entries: League[] }>("/api/setup/draft/lookup", { league_id: Number(leagueId) }),
    onSuccess: (r) => { setFound(r); setTeam(r.entries.find((e) => e.name === d.team_name)?.id ?? r.entries[0]?.id ?? null); },
  });
  const save = usePageWrite<{ league_id: number; team_id: number }>("/api/setup/draft/save", () => { setEditing(false); setFound(null); });

  return (
    <Panel title="📋 Draft">
      {!editing ? (
        <>
          {!d.reachable ? <Notice kind="warning" text={`**League ID ${d.league_id} no longer resolves.** It's been archived under ${d.archived_as} in Draft League History below. Draft leagues don't carry over between seasons: create this season's at draft.premierleague.com, then unlock to enter its ID.`} />
            : <Locked><div><b>League ID:</b> {d.league_id}</div><div><b>Your team:</b> {d.team_name} (ID {d.team_id})</div></Locked>}
          <UnlockGate what="the Draft league and team (Waiver Wire, Team Analysis, League Analysis…)" onUnlock={() => setEditing(true)} />
        </>
      ) : (
        <div className="space-y-3">
          <Caption>Enter your Draft league ID and look it up, then pick your team from the list. You don't need your entry ID.</Caption>
          <div className="flex items-end gap-2">
            <label className="flex flex-col text-xs text-muted">Draft league ID
              <input className={input} value={leagueId} inputMode="numeric" onChange={(e) => { setLeagueId(e.target.value); setFound(null); }} /></label>
            <button className={btn} disabled={!digits(leagueId) || lookup.isPending} onClick={() => lookup.mutate()}>{lookup.isPending ? "Looking up…" : "Look up league"}</button>
          </div>
          {leagueId.trim() && !digits(leagueId) && <Caption>A league ID is a number.</Caption>}
          <Err e={lookup.error} />
          {found && (
            <>
              <Caption>Found {found.entries.length} teams.</Caption>
              <label className="flex flex-col text-xs text-muted">Which team is yours?
                <select className={input} value={team ?? ""} onChange={(e) => setTeam(Number(e.target.value))}>
                  {found.entries.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}
                </select></label>
              <Caption>Entry ID {team}</Caption>
            </>
          )}
          <Err e={save.error} />
          <div className="flex gap-2">
            <button className={primary} disabled={!found || !team || save.isPending} onClick={() => save.mutate({ league_id: found!.league_id, team_id: team! })}>{save.isPending ? "Saving…" : "Save & lock"}</button>
            {d.locked && <button className={btn} onClick={() => { setEditing(false); setFound(null); setLeagueId(String(d.league_id ?? "")); }}>Cancel</button>}
          </div>
        </div>
      )}
    </Panel>
  );
}

/** One history row's Remove, asked once. */
function RowActions({ envOnly, onKeep, onRemove, busy }: { envOnly?: boolean; onKeep: () => void; onRemove: () => void; busy: boolean }) {
  const [asking, setAsking] = useState(false);
  if (envOnly) return <button className={btn} disabled={busy} onClick={onKeep} title="Copy this .env season into league_settings.json">Save here</button>;
  if (!asking) return <button className="text-xs text-muted hover:text-[#f87171]" onClick={() => setAsking(true)}>Remove</button>;
  return <span className="inline-flex gap-2 text-xs"><button className="text-[#f87171]" disabled={busy} onClick={onRemove}>Remove it</button><button className="text-muted" onClick={() => setAsking(false)}>Keep</button></span>;
}

function Num({ label, value, onChange, min }: { label: string; value: number; onChange: (n: number) => void; min: number }) {
  return <label className="flex flex-col text-xs text-muted">{label}<input type="number" min={min} className={input} value={value} onChange={(e) => onChange(Math.max(min, Number(e.target.value) || min))} /></label>;
}

function DraftHistory({ p }: { p: Page }) {
  const keep = usePageWrite<{ season: string }>("/api/setup/draft/history/keep");
  const remove = usePageWrite<{ season: string }>("/api/setup/draft/history/remove");
  const [open, setOpen] = useState(false);
  const blank = { season: "", team_name: "", rank: 1, total_points: 0, wins: 0, draws: 0, losses: 0 };
  const [f, setF] = useState(blank);
  const add = usePageWrite<typeof blank & { overwrite: boolean }>("/api/setup/draft/history/manual", () => { setF(blank); setOpen(false); });
  const conflict = add.error instanceof HttpError && add.error.status === 409;
  const valid = SEASON.test(f.season.trim()) && f.team_name.trim() !== "";
  return (
    <Panel title="📜 Draft league history">
      <Caption>Draft leagues are recreated each season, so old league IDs are easy to lose. Saved seasons keep Season Wrapped's "Looking Back" and career chart working.</Caption>
      {p.draft_history.length === 0 ? <Caption>No past seasons saved yet.</Caption> : (
        <div className="divide-y divide-border/60 rounded-md border border-border">
          {p.draft_history.map((h) => (
            <div key={h.season} className="flex items-center justify-between gap-3 px-3 py-2 text-sm">
              <div>
                <b>{h.season}</b> · {h.team_name || "Unresolved team"}{" "}
                {h.manual_stats ? <span className="text-muted">· #{h.manual_stats.rank ?? "?"}{h.manual_stats.total_points != null ? `, ${h.manual_stats.total_points} pts` : ""} ({h.manual_stats.wins ?? 0}-{h.manual_stats.draws ?? 0}-{h.manual_stats.losses ?? 0}) · <i>entered by hand</i></span>
                  : <span className="text-muted">· league {h.league_id}</span>}
                {h._env_only && <div className="text-xs text-warn">From .env, not saved here yet</div>}
              </div>
              <RowActions envOnly={h._env_only} busy={keep.isPending || remove.isPending}
                onKeep={() => keep.mutate({ season: h.season })} onRemove={() => remove.mutate({ season: h.season })} />
            </div>
          ))}
        </div>
      )}
      <Err e={keep.error ?? remove.error} />
      {!open ? <button className={btn} onClick={() => setOpen(true)}>+ Add a past season</button> : (
        <div className="space-y-2 rounded-md border border-border p-3">
          <Caption>Live lookup can't recover a league once its season ends, so enter the final standing by hand (from a saved Season Wrapped export, say).</Caption>
          <div className="grid gap-2 sm:grid-cols-2">
            <label className="flex flex-col text-xs text-muted">Season<input className={input} placeholder="2024/25" value={f.season} onChange={(e) => { setF({ ...f, season: e.target.value }); add.reset(); }} /></label>
            <label className="flex flex-col text-xs text-muted">Team name<input className={input} value={f.team_name} onChange={(e) => setF({ ...f, team_name: e.target.value })} /></label>
          </div>
          {f.season.trim() && !SEASON.test(f.season.trim()) && <Caption>Season must look like 2024/25.</Caption>}
          <div className="grid grid-cols-5 gap-2">
            <Num label="Final rank" min={1} value={f.rank} onChange={(n) => setF({ ...f, rank: n })} />
            <Num label="Points" min={0} value={f.total_points} onChange={(n) => setF({ ...f, total_points: n })} />
            <Num label="Wins" min={0} value={f.wins} onChange={(n) => setF({ ...f, wins: n })} />
            <Num label="Draws" min={0} value={f.draws} onChange={(n) => setF({ ...f, draws: n })} />
            <Num label="Losses" min={0} value={f.losses} onChange={(n) => setF({ ...f, losses: n })} />
          </div>
          {conflict ? (
            <div className="flex flex-wrap items-center gap-2"><span className="text-sm text-warn">{(add.error as Error).message}</span>
              <button className={primary} onClick={() => add.mutate({ ...f, overwrite: true })}>Overwrite</button></div>
          ) : <Err e={add.error} />}
          <div className="flex gap-2">
            {!conflict && <button className={primary} disabled={!valid || add.isPending} onClick={() => add.mutate({ ...f, overwrite: false })}>{add.isPending ? "Saving…" : "Add to history"}</button>}
            <button className={btn} onClick={() => { setOpen(false); add.reset(); }}>Cancel</button>
          </div>
        </div>
      )}
    </Panel>
  );
}

// ---------------------------------------------------------------- Classic
function ClassicSection({ p }: { p: Page }) {
  const c = p.classic;
  const [editing, setEditing] = useState(!c.locked);
  const [leagues, setLeagues] = useState<League[]>(c.leagues);
  const [newLeague, setNewLeague] = useState("");
  const [teamId, setTeamId] = useState(String(c.team_id ?? ""));
  const [team, setTeam] = useState<{ id: number; team_name: string; manager_name: string } | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const addLeague = useMutation({
    mutationFn: () => post<League>("/api/setup/classic/league-lookup", { league_id: Number(newLeague) }),
    onSuccess: (l) => { if (leagues.some((x) => x.id === l.id)) setNote(`"${l.name}" is already in your list.`); else { setLeagues([...leagues, l]); setNote(`Added "${l.name}".`); } setNewLeague(""); },
  });
  const lookTeam = useMutation({ mutationFn: () => post<{ id: number; team_name: string; manager_name: string }>("/api/setup/classic/team-lookup", { team_id: Number(teamId) }), onSuccess: setTeam });
  const save = usePageWrite<{ leagues: League[]; team_id: number }>("/api/setup/classic/save", () => { setEditing(false); setTeam(null); setNote(null); });
  const cancel = () => { setEditing(false); setLeagues(c.leagues); setTeam(null); setNote(null); setTeamId(String(c.team_id ?? "")); };

  return (
    <Panel title="🏆 Classic">
      {!editing ? (
        <>
          {c.stale_leagues.length > 0 && <Notice kind="warning" text={`**No longer resolves:** ${c.stale_leagues.map((l) => `${l.name || "Unnamed"} (ID ${l.id})`).join(", ")}. Archived under ${c.archived_as} in Classic League History below. Private mini-leagues are sometimes recreated with a new ID each season; unlock to update it.`} />}
          <Locked>
            {c.ok_leagues.length === 0 && c.stale_leagues.length === 0 && <div className="text-muted">No leagues set.</div>}
            {c.ok_leagues.length === 1 && <div><b>League ID:</b> {c.ok_leagues[0]!.id}</div>}
            {c.ok_leagues.length > 1 && <div><b>Leagues:</b><ul className="ml-4 list-disc">{c.ok_leagues.map((l) => <li key={l.id}>{l.name || "Unnamed"} (ID {l.id})</li>)}</ul></div>}
            <div><b>Your team:</b> {c.team_name} (ID {c.team_id})</div>
          </Locked>
          <UnlockGate what="your Classic leagues and team (Transfers, Team Analysis, League Analysis…)" onUnlock={() => setEditing(true)} />
        </>
      ) : (
        <div className="space-y-3">
          <SectionTitle>Leagues</SectionTitle>
          {leagues.length === 0 ? <Caption>No leagues added yet.</Caption> : (
            <div className="divide-y divide-border/60 rounded-md border border-border">
              {leagues.map((l) => <div key={l.id} className="flex items-center justify-between px-3 py-1.5 text-sm"><span>{l.name || "Unnamed"} <span className="text-muted">(ID {l.id})</span></span>
                <button className="text-xs text-muted hover:text-[#f87171]" onClick={() => setLeagues(leagues.filter((x) => x.id !== l.id))}>Remove</button></div>)}
            </div>
          )}
          <div className="flex items-end gap-2">
            <label className="flex flex-col text-xs text-muted">Add a league by ID<input className={input} inputMode="numeric" value={newLeague} onChange={(e) => { setNewLeague(e.target.value); setNote(null); addLeague.reset(); }} /></label>
            <button className={btn} disabled={!digits(newLeague) || addLeague.isPending} onClick={() => addLeague.mutate()}>{addLeague.isPending ? "Looking up…" : "Look up & add"}</button>
          </div>
          {note && <Caption>{note}</Caption>}
          <Err e={addLeague.error} />
          <SectionTitle>Your team</SectionTitle>
          <div className="flex items-end gap-2">
            <label className="flex flex-col text-xs text-muted">Classic team ID<input className={input} inputMode="numeric" value={teamId} onChange={(e) => { setTeamId(e.target.value); setTeam(null); lookTeam.reset(); }} /></label>
            <button className={btn} disabled={!digits(teamId) || lookTeam.isPending} onClick={() => lookTeam.mutate()}>{lookTeam.isPending ? "Looking up…" : "Look up team"}</button>
          </div>
          {team && <Caption>Found <b>{team.team_name}</b> (manager: {team.manager_name}).</Caption>}
          <Err e={lookTeam.error} />
          <Err e={save.error} />
          <div className="flex gap-2">
            <button className={primary} disabled={!leagues.length || !team || save.isPending} onClick={() => save.mutate({ leagues, team_id: team!.id })}>{save.isPending ? "Saving…" : "Save & lock"}</button>
            {c.locked && <button className={btn} onClick={cancel}>Cancel</button>}
          </div>
          {(!leagues.length || !team) && <Caption>{!leagues.length ? "Add at least one league" : "Look up your team"} to save.</Caption>}
        </div>
      )}
    </Panel>
  );
}

function ClassicHistory({ p }: { p: Page }) {
  const keep = usePageWrite<{ league_id: number }>("/api/setup/classic/history/keep");
  const remove = usePageWrite<{ season: string; league_id: number | null }>("/api/setup/classic/history/remove");
  const [open, setOpen] = useState(false);
  const blank = { season: "", league_name: "", league_id: "", rank: 1, total_points: 0 };
  const [f, setF] = useState(blank);
  const add = usePageWrite<{ season: string; league_name: string; league_id: number | null; rank: number; total_points: number; overwrite: boolean }>(
    "/api/setup/classic/history/manual", () => { setF(blank); setOpen(false); });
  const conflict = add.error instanceof HttpError && add.error.status === 409;
  const valid = SEASON.test(f.season.trim()) && f.league_name.trim() !== "" && (!f.league_id.trim() || digits(f.league_id));
  const body = (overwrite: boolean) => ({ season: f.season, league_name: f.league_name, league_id: f.league_id.trim() ? Number(f.league_id) : null, rank: f.rank, total_points: f.total_points, overwrite });
  return (
    <Panel title="📜 Classic league history">
      <Caption>Private mini-leagues are sometimes recreated with a new ID each season. Leagues are archived automatically when they stop resolving; add older seasons by hand here.</Caption>
      {p.classic_history.length === 0 ? <Caption>No past seasons saved yet.</Caption> : (
        <div className="divide-y divide-border/60 rounded-md border border-border">
          {p.classic_history.map((h) => (
            <div key={`${h.season}-${h.league_id}`} className="flex items-center justify-between gap-3 px-3 py-2 text-sm">
              <div>
                <b>{h.season}</b> · {h.league_name || "Unnamed league"}{" "}
                {h.manual_stats ? <span className="text-muted">· #{h.manual_stats.rank ?? "?"}{h.manual_stats.total_points != null ? `, ${h.manual_stats.total_points} pts` : ""} · <i>entered by hand</i></span>
                  : <span className="text-muted">· league {h.league_id}</span>}
                {h._env_only && <div className="text-xs text-warn">From .env, not saved here yet</div>}
              </div>
              <RowActions envOnly={h._env_only} busy={keep.isPending || remove.isPending}
                onKeep={() => keep.mutate({ league_id: h.league_id! })} onRemove={() => remove.mutate({ season: h.season, league_id: h.league_id })} />
            </div>
          ))}
        </div>
      )}
      <Err e={keep.error ?? remove.error} />
      {!open ? <button className={btn} onClick={() => setOpen(true)}>+ Add a past season</button> : (
        <div className="space-y-2 rounded-md border border-border p-3">
          <div className="grid gap-2 sm:grid-cols-3">
            <label className="flex flex-col text-xs text-muted">Season<input className={input} placeholder="2024/25" value={f.season} onChange={(e) => { setF({ ...f, season: e.target.value }); add.reset(); }} /></label>
            <label className="flex flex-col text-xs text-muted">League name<input className={input} value={f.league_name} onChange={(e) => setF({ ...f, league_name: e.target.value })} /></label>
            <label className="flex flex-col text-xs text-muted">League ID (optional)<input className={input} inputMode="numeric" value={f.league_id} onChange={(e) => { setF({ ...f, league_id: e.target.value }); add.reset(); }} /></label>
          </div>
          {f.season.trim() && !SEASON.test(f.season.trim()) && <Caption>Season must look like 2024/25.</Caption>}
          <div className="grid max-w-sm grid-cols-2 gap-2">
            <Num label="Final rank" min={1} value={f.rank} onChange={(n) => setF({ ...f, rank: n })} />
            <Num label="Points" min={0} value={f.total_points} onChange={(n) => setF({ ...f, total_points: n })} />
          </div>
          <Caption>No % finish here: Team Analysis reads that live from FPL for every season.</Caption>
          {conflict ? (
            <div className="flex flex-wrap items-center gap-2"><span className="text-sm text-warn">{(add.error as Error).message}</span>
              <button className={primary} onClick={() => add.mutate(body(true))}>Overwrite</button></div>
          ) : <Err e={add.error} />}
          <div className="flex gap-2">
            {!conflict && <button className={primary} disabled={!valid || add.isPending} onClick={() => add.mutate(body(false))}>{add.isPending ? "Saving…" : "Add to history"}</button>}
            <button className={btn} onClick={() => { setOpen(false); add.reset(); }}>Cancel</button>
          </div>
        </div>
      )}
    </Panel>
  );
}

// ------------------------------------------------------------- FPL account
type TestResult = { ok: boolean; status: string; message: string };
function Account({ p }: { p: Page }) {
  const qc = useQueryClient();
  const a = p.auth;
  const [editing, setEditing] = useState(!a.connected);
  const [cookie, setCookie] = useState("");
  const [bearer, setBearer] = useState("");
  const [confirmOff, setConfirmOff] = useState(false);
  const setAuth = (s: Auth) => qc.setQueryData<Page>(["setup", "page"], (old) => old && { ...old, auth: s });
  const test = useMutation({ mutationFn: (stored: boolean) => post<TestResult>("/api/setup/auth/test", stored ? {} : { cookie, bearer }) });
  const save = useMutation({ mutationFn: () => post<Auth>("/api/setup/auth/save", { cookie, bearer }), onSuccess: (s) => { setAuth(s); setEditing(false); setCookie(""); setBearer(""); test.reset(); } });
  const off = useMutation({ mutationFn: () => post<Auth>("/api/setup/auth/disconnect"), onSuccess: (s) => { setAuth(s); setConfirmOff(false); setEditing(true); test.reset(); } });
  const result = test.data && <Notice kind={test.data.ok ? "success" : "warning"} text={test.data.message} />;

  return (
    <Panel title="🔐 FPL account (optional)">
      <Caption>Connect your FPL account to see your <b>live</b> squad before a deadline. Without it, Classic pages can only show the squad you had at the last deadline: FPL doesn't publish pending transfers or an active Wildcard until the next deadline passes.</Caption>
      {a.connected && !editing ? (
        <>
          <Locked>Connected: session cookie set ({a.cookie_chars} characters{a.has_bearer ? ", plus a bearer token" : ""}){a.saved_at ? `, saved ${a.saved_at.slice(0, 16).replace("T", " ")} UTC` : ""}.</Locked>
          <div className="flex flex-wrap gap-2">
            <button className={btn} disabled={test.isPending} onClick={() => test.mutate(true)}>{test.isPending ? "Testing…" : "Test connection"}</button>
            <button className={btn} onClick={() => setEditing(true)}>Replace</button>
            {confirmOff ? <span className="inline-flex items-center gap-2 text-sm"><span className="text-warn">Delete the stored credential?</span>
              <button className="text-[#f87171]" disabled={off.isPending} onClick={() => off.mutate()}>Disconnect</button><button className="text-muted" onClick={() => setConfirmOff(false)}>Cancel</button></span>
              : <button className={btn} onClick={() => setConfirmOff(true)}>Disconnect</button>}
          </div>
          {result}<Err e={test.error ?? off.error} />
        </>
      ) : (
        <div className="space-y-3">
          <Notice kind="warning" text="This is a **session credential for your FPL account**. It's stored in plain text in `.fpl_auth.json` on this machine only (gitignored), and sent only to `fantasy.premierleague.com`." />
          <details className="rounded-md border border-border px-3 py-2 text-sm" open={!a.connected}>
            <summary className="cursor-pointer text-muted">How to get your session cookie</summary>
            <div className="mt-2 space-y-1 text-muted">
              <div><Md text="1. Sign in at fantasy.premierleague.com." /></div>
              <div><Md text="2. Open DevTools (**F12** / **⌥⌘I**) → **Network** tab." /></div>
              <div><Md text="3. Reload, then click any request to `fantasy.premierleague.com/api/…`." /></div>
              <div><Md text="4. Under **Request Headers**, copy the whole `Cookie:` value and paste it below." /></div>
              <div><Md text="The cookie expires every few weeks; if a page says your sign-in has expired, repeat these steps." /></div>
            </div>
          </details>
          <label className="flex flex-col text-xs text-muted">Cookie header
            <input type="password" autoComplete="off" className={input} value={cookie} placeholder="pl_profile=…; sessionid=…" onChange={(e) => { setCookie(e.target.value); test.reset(); }} /></label>
          <details className="text-sm"><summary className="cursor-pointer text-xs text-muted">Advanced</summary>
            <label className="mt-2 flex flex-col text-xs text-muted">Bearer token (optional: only if FPL rejects the cookie alone; the X-API-Authorization value without "Bearer ")
              <input type="password" autoComplete="off" className={input} value={bearer} onChange={(e) => setBearer(e.target.value)} /></label>
          </details>
          <div className="flex flex-wrap gap-2">
            <button className={btn} disabled={!cookie.trim() || test.isPending} onClick={() => test.mutate(false)}>{test.isPending ? "Testing…" : "Test connection"}</button>
            <button className={primary} disabled={!cookie.trim() || save.isPending} onClick={() => save.mutate()}>{save.isPending ? "Saving…" : "💾 Save"}</button>
            {a.connected && <button className={btn} onClick={() => { setEditing(false); setCookie(""); setBearer(""); test.reset(); }}>Cancel</button>}
          </div>
          {result}<Err e={test.error ?? save.error} />
        </div>
      )}
    </Panel>
  );
}

export default function LeagueSetup() {
  const q = useQuery({ queryKey: ["setup", "page"], queryFn: () => get<Page>("/api/setup/page") });
  return (
    <div className="mx-auto max-w-[1300px] space-y-4">
      <div><h1 className="text-3xl font-bold">🆔 League Setup</h1>
        <p className="text-sm text-muted">Your Draft and Classic league and team IDs, checked against the live FPL APIs and then locked. Saved to league_settings.json on this machine, never committed.</p></div>
      <QueryState q={q} loading="Checking your leagues…">{(p) => (
        <>
          {p.stale_sections.length > 0 && <Notice kind="info" text={`📅 A new season may have started since you last confirmed your ${p.stale_sections.join(" and ")} league IDs (current season: ${p.season}). Please check they're still right.`} />}
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="space-y-4"><DraftSection p={p} /><DraftHistory p={p} /></div>
            <div className="space-y-4"><ClassicSection p={p} /><ClassicHistory p={p} /><Account p={p} /></div>
          </div>
        </>
      )}</QueryState>
    </div>
  );
}
