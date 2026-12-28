/**
 * Commish Mode -- the Draft league's dues and prize payouts, per season.
 * Stored in league_settings.json on this machine (never committed) and keyed
 * on the season label, so the records survive Draft league rollover.
 * From draft/commish_service, which the legacy page reads too.
 */
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiFetch, get } from "../../lib/api";
import { Caption, Notice, QueryState, SectionTitle } from "../../components/ui";
import { Stat } from "../../components/team";

interface Season { buy_in: number; members: number; pool: number; collected: number; paid: number; outstanding: string[];
  payouts: { place: string; pct: number; amount: number }[]; dues: { name: string; paid: boolean; notes: string }[]; pct: Record<string, number> }
interface Page { configured: boolean; season_guess: string; defaults: { buy_in: number; pct: Record<string, number> }; members: string[]; seasons: Record<string, Season> }

const money = (v: number) => `$${v.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
const PLACE = { "1": "🥇 1st", "2": "🥈 2nd", "3": "🥉 3rd" } as Record<string, string>;

async function post<T>(url: string, body: unknown): Promise<T> {
  const r = await apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { const t = await r.text(); let m = t; try { m = JSON.parse(t).detail ?? t; } catch { /* plain text */ } throw new Error(m); }
  return r.json() as Promise<T>;
}

function SetupForm({ p, label, onDone }: { p: Page; label: string | null; onDone: (l: string) => void }) {
  const existing = label ? p.seasons[label] : undefined;
  const [name, setName] = useState(label ?? p.season_guess);
  const [buyIn, setBuyIn] = useState(existing?.buy_in ?? p.defaults.buy_in);
  const [pct, setPct] = useState<Record<string, number>>(existing?.pct ?? p.defaults.pct);
  const qc = useQueryClient();
  const save = useMutation({ mutationFn: () => post<Page>("/api/commish/season", { label: name.trim(), buy_in: buyIn, pct }),
    onSuccess: (d) => { qc.setQueryData(["commish", "page"], d); onDone(name.trim()); } });
  const total = ["1", "2", "3"].reduce((s, k) => s + (pct[k] ?? 0), 0);
  const n = existing?.members ?? p.members.length;
  const pool = buyIn * n;
  const taken = !label && !!p.seasons[name.trim()];
  const blocked = total !== 100 || !name.trim() || taken;
  return (
    <div className="max-w-2xl space-y-3 rounded-lg border border-border bg-panel p-4">
      <div className="text-lg font-bold">{label ? `Edit ${label}` : "Start a new season"}</div>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="flex flex-col text-xs text-muted">Season
          <input value={name} disabled={!!label} onChange={(e) => setName(e.target.value)} className="mt-1 rounded border border-border bg-panel-2 px-2 py-1.5 text-sm text-text disabled:opacity-60" /></label>
        <label className="flex flex-col text-xs text-muted">Buy-in per person ($)
          <input type="number" min={0} step={5} value={buyIn} onChange={(e) => setBuyIn(Number(e.target.value))} className="mt-1 rounded border border-border bg-panel-2 px-2 py-1.5 text-sm text-text" /></label>
      </div>
      <div className="grid grid-cols-3 gap-3">
        {["1", "2", "3"].map((k) => (
          <label key={k} className="flex flex-col text-xs text-muted">{PLACE[k]} %
            <input type="number" min={0} max={100} step={5} value={pct[k] ?? 0} onChange={(e) => setPct({ ...pct, [k]: Number(e.target.value) })} className="mt-1 rounded border border-border bg-panel-2 px-2 py-1.5 text-sm text-text" /></label>
        ))}
      </div>
      {total !== 100 && <Notice kind="warning" text={`Splits must total 100% (currently ${total}%).`} />}
      {taken && <Notice kind="warning" text={`${name.trim()} already exists — pick it above to edit it.`} />}
      {n > 0 && <Caption>At {n} members: {money(pool)} pool — 1st {money(pool * (pct["1"] ?? 0) / 100)}, 2nd {money(pool * (pct["2"] ?? 0) / 100)}, 3rd {money(pool * (pct["3"] ?? 0) / 100)}.{!label && " Dues start with every current league member unpaid."}</Caption>}
      {save.isError && <Notice kind="warning" text={(save.error as Error).message} />}
      <div className="flex gap-2">
        <button disabled={blocked || save.isPending} onClick={() => save.mutate()} className="rounded-md bg-[#ff4757] px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50">{save.isPending ? "Saving…" : label ? "Save changes" : "Save season"}</button>
        {label && <button onClick={() => onDone(label)} className="rounded-md border border-border px-3 py-1.5 text-sm">Cancel</button>}
      </div>
    </div>
  );
}

function Dashboard({ label, s, onEdit }: { label: string; s: Season; onEdit: () => void }) {
  const [rows, setRows] = useState(s.dues);
  useEffect(() => setRows(s.dues), [s]);
  const qc = useQueryClient();
  const dirty = JSON.stringify(rows) !== JSON.stringify(s.dues);
  const save = useMutation({ mutationFn: () => post<Page>("/api/commish/dues", { label, dues: Object.fromEntries(rows.map((r) => [r.name, { paid: r.paid, notes: r.notes }])) }),
    onSuccess: (d) => qc.setQueryData(["commish", "page"], d) });
  const set = (i: number, patch: Partial<Season["dues"][number]>) => setRows(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const share = s.pool ? s.collected / s.pool : 0;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="text-lg font-bold">{label} <span className="text-sm font-normal text-muted">· {money(s.buy_in)} buy-in · {s.members} members</span></div>
        <button onClick={onEdit} className="rounded-md border border-border px-3 py-1.5 text-sm">Edit buy-in / split</button>
      </div>
      <div className="grid gap-3 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <div className="space-y-2">
          <div className="grid grid-cols-2 gap-2">
            <Stat label="Pool" value={money(s.pool)} />
            <Stat label="Collected" value={money(s.collected)} colour={share >= 1 ? "#00ff87" : "#facc15"} sub={`${s.paid} of ${s.members} paid`} />
          </div>
          <div className="h-2.5 overflow-hidden rounded bg-[#2a2a40]"><div className="h-full rounded bg-accent" style={{ width: `${Math.round(share * 100)}%` }} /></div>
          <Caption>{s.outstanding.length ? <>Still to pay: <b>{s.outstanding.join(", ")}</b></> : "Everyone has paid. 🎉"}</Caption>
        </div>
        <div className="grid grid-cols-3 gap-2">
          {s.payouts.map((x) => <Stat key={x.place} label={`${PLACE[x.place]} · ${x.pct}%`} value={money(x.amount)} colour={x.place === "1" ? "#ffd700" : x.place === "2" ? "#c0c0c0" : "#cd7f32"} />)}
        </div>
      </div>

      <div className="space-y-2">
        <SectionTitle>Dues</SectionTitle>
        <div className="overflow-hidden rounded-lg border border-border">
          {rows.map((r, i) => (
            <div key={r.name} className="flex items-center gap-3 border-b border-border/60 px-3 py-2 last:border-0">
              <button onClick={() => set(i, { paid: !r.paid })} aria-pressed={r.paid}
                className={`w-20 rounded-full border px-2 py-0.5 text-xs font-semibold ${r.paid ? "border-accent bg-accent/15 text-accent" : "border-[#f87171]/60 text-[#f87171]"}`}>{r.paid ? "✓ Paid" : "Unpaid"}</button>
              <span className="w-48 truncate font-medium">{r.name}</span>
              <input value={r.notes} onChange={(e) => set(i, { notes: e.target.value })} placeholder="Notes (optional)" className="flex-1 rounded border border-border bg-panel-2 px-2 py-1 text-sm" />
            </div>
          ))}
        </div>
        {save.isError && <Notice kind="warning" text={(save.error as Error).message} />}
        <div className="flex items-center gap-3">
          <button disabled={!dirty || save.isPending} onClick={() => save.mutate()} className="rounded-md bg-[#ff4757] px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50">{save.isPending ? "Saving…" : "Save dues"}</button>
          {dirty && <button onClick={() => setRows(s.dues)} className="text-sm text-muted hover:text-text">Discard changes</button>}
          {!dirty && save.isSuccess && <span className="text-sm text-accent">Saved.</span>}
        </div>
      </div>
    </div>
  );
}

export default function CommishMode() {
  const q = useQuery({ queryKey: ["commish", "page"], queryFn: () => get<Page>("/api/commish/page") });
  const [sel, setSel] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  return (
    <div className="mx-auto max-w-[1100px] space-y-4">
      <div><h1 className="text-3xl font-bold">💰 Commish Mode</h1>
        <p className="text-sm text-muted">Track your Draft league's dues and prize payouts. Saved in league_settings.json on this machine, never committed.</p></div>
      <QueryState q={q} loading="Loading seasons…">{(p) => {
        if (!p.configured) return <Notice kind="info" text="Set up your Draft league on League Setup first." />;
        const labels = Object.keys(p.seasons);
        const current = sel ?? labels[labels.length - 1] ?? "__new";
        return (
          <>
            <div className="flex flex-wrap gap-1.5">
              {labels.map((l) => <button key={l} onClick={() => { setSel(l); setEditing(false); }} className={`rounded-full border px-3 py-1 text-sm ${l === current ? "border-accent bg-accent/15 font-semibold text-accent" : "border-border text-muted hover:text-text"}`}>{l}</button>)}
              <button onClick={() => { setSel("__new"); setEditing(false); }} className={`rounded-full border px-3 py-1 text-sm ${current === "__new" ? "border-accent bg-accent/15 font-semibold text-accent" : "border-dashed border-border text-muted hover:text-text"}`}>+ New season</button>
            </div>
            {current === "__new" ? <SetupForm p={p} label={null} onDone={(l) => { setSel(l); setEditing(false); }} />
              : editing ? <SetupForm p={p} label={current} onDone={() => setEditing(false)} />
                : <Dashboard label={current} s={p.seasons[current]!} onEdit={() => setEditing(true)} />}
          </>
        );
      }}</QueryState>
    </div>
  );
}
