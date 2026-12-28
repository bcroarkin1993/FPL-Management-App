/**
 * Alert Settings -- which Discord reminders the GitHub Actions notifier sends.
 * Saved to alert_settings.json, which the notifier reads. The webhook is a
 * secret kept in .env; the API says only whether one is set.
 * From fpl/alert_settings_service, which the legacy page reads too.
 */
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiFetch, get } from "../../lib/api";
import { Caption, Notice, QueryState, SectionTitle } from "../../components/ui";

type Deadline = { enabled: boolean; alert_windows: number[] };
interface Settings {
  discord: { mention_user_id: string; mention_role_id: string };
  deadline_alerts: Record<"draft" | "classic" | "trade", Deadline>;
  data_source_alerts: Record<"rotowire" | "ffp", { enabled: boolean }>;
  transfer_alerts: { enabled: boolean };
}
interface Page extends Settings {
  alert_state: { season: string; stored_season: string | null; rotowire: number; ffp: number };
  window_options: number[];
  webhook_configured: boolean;
}
interface Check { source: string; gameweek: number | null; available: boolean | null; error: string | null }

const DEADLINES: { key: keyof Settings["deadline_alerts"]; title: string; when: string }[] = [
  { key: "draft", title: "Draft waivers", when: "Close 25.5h before the first kickoff." },
  { key: "classic", title: "Classic transfers", when: "Close 1.5h before the first kickoff." },
  { key: "trade", title: "Draft trades", when: "Close with waivers, or 24h earlier if your league requires approval. The notifier reads that setting from your league; if it can't, it assumes the earlier deadline and says so." },
];
const SOURCES: { key: keyof Settings["data_source_alerts"]; title: string; what: string }[] = [
  { key: "rotowire", title: "Rotowire", what: "When the gameweek's player rankings article is published." },
  { key: "ffp", title: "Fantasy Football Pundit", what: "When FFP publishes projections for the current gameweek." },
];

async function send<T>(url: string, body?: unknown): Promise<T> {
  const r = await apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!r.ok) { const t = await r.text(); let m = t; try { m = JSON.parse(t).detail ?? t; } catch { /* plain text */ } throw new Error(m); }
  return r.json() as Promise<T>;
}

const pick = (p: Page): Settings => ({ discord: p.discord, deadline_alerts: p.deadline_alerts, data_source_alerts: p.data_source_alerts,
  transfer_alerts: p.transfer_alerts ?? { enabled: false } });

function Toggle({ on, onChange, label }: { on: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button role="switch" aria-checked={on} aria-label={label} onClick={() => onChange(!on)}
      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${on ? "bg-accent" : "bg-[#3a3a55]"}`}>
      <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition-all ${on ? "left-[18px]" : "left-0.5"}`} />
    </button>
  );
}

/** One Discord test send. It posts a real message, so it says so. */
function TestButton({ kind, mention, windows, disabled }: { kind: string; mention: Settings["discord"]; windows?: number[]; disabled: boolean }) {
  const m = useMutation({ mutationFn: () => send<{ sent: boolean }>("/api/alerts/test", { kind, ...mention, alert_windows: windows ?? [] }) });
  return (
    <span className="inline-flex items-center gap-2">
      <button disabled={disabled || m.isPending} onClick={() => m.mutate()} title="Posts a [TEST] message to your Discord channel"
        className="rounded-md border border-border px-2 py-1 text-xs text-muted hover:text-text disabled:opacity-40">{m.isPending ? "Sending…" : "Send test to Discord"}</button>
      {m.isSuccess && <span className="text-xs text-accent">Sent.</span>}
      {m.isError && <span className="text-xs text-[#f87171]">{(m.error as Error).message}</span>}
    </span>
  );
}

function SourceCheck({ source }: { source: string }) {
  const q = useQuery({ queryKey: ["alerts", "check", source], queryFn: () => get<Check>(`/api/alerts/check/${source}`), enabled: false, staleTime: 60_000 });
  const r = q.data;
  return (
    <span className="inline-flex items-center gap-2">
      <button onClick={() => q.refetch()} disabled={q.isFetching} className="rounded-md border border-border px-2 py-1 text-xs text-muted hover:text-text disabled:opacity-40">{q.isFetching ? "Checking…" : "Check now"}</button>
      {r && !q.isFetching && (r.error ? <span className="text-xs text-[#f87171]">Check failed: {r.error}</span>
        : r.available ? <span className="text-xs text-accent">GW{r.gameweek} is published.</span>
          : <span className="text-xs text-warn">GW{r.gameweek} not published yet.</span>)}
      {q.isError && <span className="text-xs text-[#f87171]">{(q.error as Error).message}</span>}
    </span>
  );
}

function Card({ children }: { children: React.ReactNode }) {
  return <div className="space-y-2 rounded-lg border border-border bg-panel p-4">{children}</div>;
}

function Editor({ p }: { p: Page }) {
  const [s, setS] = useState<Settings>(pick(p));
  const [confirmReset, setConfirmReset] = useState(false);
  useEffect(() => setS(pick(p)), [p]);
  const qc = useQueryClient();
  const onSaved = (d: Page) => { qc.setQueryData(["alerts", "page"], d); setConfirmReset(false); };
  const save = useMutation({ mutationFn: () => send<Page>("/api/alerts/save", s), onSuccess: onSaved });
  const reset = useMutation({ mutationFn: () => send<Page>("/api/alerts/reset"), onSuccess: onSaved });
  const dirty = JSON.stringify(s) !== JSON.stringify(pick(p));
  const setDeadline = (k: keyof Settings["deadline_alerts"], patch: Partial<Deadline>) =>
    setS({ ...s, deadline_alerts: { ...s.deadline_alerts, [k]: { ...s.deadline_alerts[k], ...patch } } });
  const toggleWindow = (k: keyof Settings["deadline_alerts"], w: number) => {
    const cur = s.deadline_alerts[k].alert_windows;
    setDeadline(k, { alert_windows: (cur.includes(w) ? cur.filter((x) => x !== w) : [...cur, w]).sort((a, b) => b - a) });
  };
  const noHook = !p.webhook_configured;
  const st = p.alert_state;

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <SectionTitle>Discord</SectionTitle>
        {noHook ? <Notice kind="warning" text="No `DISCORD_WEBHOOK_URL` is set in `.env`, so test alerts can't be sent from here. The GitHub Actions notifier uses its own secret." />
          : <Caption>A webhook is set in .env. It stays there; this page never sees it.</Caption>}
        <div className="grid max-w-2xl gap-3 sm:grid-cols-2">
          {(["mention_user_id", "mention_role_id"] as const).map((k) => (
            <label key={k} className="flex flex-col text-xs text-muted">{k === "mention_user_id" ? "Mention user ID" : "Mention role ID"}
              <input value={s.discord[k]} inputMode="numeric" placeholder="e.g. 123456789012345678"
                onChange={(e) => setS({ ...s, discord: { ...s.discord, [k]: e.target.value } })}
                className="mt-1 rounded border border-border bg-panel-2 px-2 py-1.5 text-sm text-text" /></label>
          ))}
        </div>
        <Caption>Optional. The numeric Discord ID to @mention in every alert (Developer Mode → right-click → Copy ID).</Caption>
      </div>

      <div className="space-y-2">
        <SectionTitle>Deadline reminders</SectionTitle>
        <div className="grid gap-3 lg:grid-cols-3">
          {DEADLINES.map((d) => {
            const v = s.deadline_alerts[d.key];
            return (
              <Card key={d.key}>
                <div className="flex items-center justify-between gap-2">
                  <div className="font-semibold">{d.title}</div>
                  <Toggle on={v.enabled} onChange={(on) => setDeadline(d.key, { enabled: on })} label={`${d.title} reminders`} />
                </div>
                <Caption>{d.when}</Caption>
                <div className={`flex flex-wrap gap-1.5 ${v.enabled ? "" : "opacity-40"}`}>
                  {p.window_options.map((w) => {
                    const on = v.alert_windows.includes(w);
                    return <button key={w} onClick={() => toggleWindow(d.key, w)} aria-pressed={on}
                      className={`rounded-full border px-2.5 py-0.5 text-xs ${on ? "border-accent bg-accent/15 font-semibold text-accent" : "border-border text-muted hover:text-text"}`}>{w}h</button>;
                  })}
                </div>
                <div className="text-xs text-dim">{v.enabled ? (v.alert_windows.length ? `Reminds you ${v.alert_windows.map((w) => `${w}h`).join(", ")} before.` : "Enabled, but no reminder times chosen.") : "Off."}</div>
                <TestButton kind={d.key} mention={s.discord} windows={v.alert_windows} disabled={noHook} />
              </Card>
            );
          })}
        </div>
      </div>

      <div className="space-y-2">
        <SectionTitle>New-data alerts</SectionTitle>
        <Caption>Checked every 15 minutes by GitHub Actions, before the gameweek kicks off. Each source alerts once per gameweek.</Caption>
        <div className="grid gap-3 lg:grid-cols-2">
          {SOURCES.map((src) => (
            <Card key={src.key}>
              <div className="flex items-center justify-between gap-2">
                <div className="font-semibold">{src.title}</div>
                <Toggle on={s.data_source_alerts[src.key].enabled} label={`${src.title} alerts`}
                  onChange={(on) => setS({ ...s, data_source_alerts: { ...s.data_source_alerts, [src.key]: { enabled: on } } })} />
              </div>
              <Caption>{src.what}</Caption>
              <div className="text-xs text-dim">{st[src.key] ? `Last alerted for GW${st[src.key]} (${st.season}).` : `No alert sent yet in ${st.season}.`}</div>
              <div className="flex flex-wrap items-center gap-3">
                <SourceCheck source={src.key} />
                <TestButton kind={src.key} mention={s.discord} disabled={noHook} />
              </div>
            </Card>
          ))}
        </div>
      </div>

      <div className="space-y-2">
        <SectionTitle>Transfer watch</SectionTitle>
        <Caption>Checked hourly by GitHub Actions. Posts when a player on your Draft roster or Classic squad moves up a level: linked, likely, very likely, or a move FPL has confirmed. It never repeats a level and never posts a fall.</Caption>
        <div className="grid gap-3 lg:grid-cols-2">
          <Card>
            <div className="flex items-center justify-between gap-2">
              <div className="font-semibold">Your players' transfer risk</div>
              <Toggle on={s.transfer_alerts.enabled} label="Transfer watch alerts"
                onChange={(on) => setS({ ...s, transfer_alerts: { enabled: on } })} />
            </div>
            <Caption>Needs the FPL_DRAFT_TEAM_ID and FPL_CLASSIC_TEAM_ID repository secrets, so GitHub Actions knows whose roster to read.</Caption>
            <div className="flex flex-wrap items-center gap-3">
              <TestButton kind="transfer" mention={s.discord} disabled={noHook} />
            </div>
          </Card>
        </div>
      </div>

      <div className="sticky bottom-0 -mx-1 flex flex-wrap items-center gap-3 border-t border-border bg-ground/95 px-1 py-3 backdrop-blur">
        <button disabled={!dirty || save.isPending} onClick={() => save.mutate()} className="rounded-md bg-[#ff4757] px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-50">{save.isPending ? "Saving…" : "Save settings"}</button>
        {dirty && <button onClick={() => setS(pick(p))} className="text-sm text-muted hover:text-text">Discard changes</button>}
        {!dirty && (save.isSuccess || reset.isSuccess) && <span className="text-sm text-accent">Saved.</span>}
        <span className="flex-1" />
        {confirmReset ? (
          <span className="inline-flex items-center gap-2 text-sm">
            <span className="text-warn">Turn every alert off and restore the default times?</span>
            <button onClick={() => reset.mutate()} disabled={reset.isPending} className="rounded-md border border-warn/60 px-2 py-1 text-warn">{reset.isPending ? "Resetting…" : "Reset"}</button>
            <button onClick={() => setConfirmReset(false)} className="text-muted hover:text-text">Cancel</button>
          </span>
        ) : <button onClick={() => setConfirmReset(true)} className="text-sm text-muted hover:text-text">Reset to defaults</button>}
      </div>
      {(save.isError || reset.isError) && <Notice kind="warning" text={((save.error ?? reset.error) as Error).message} />}
    </div>
  );
}

export default function AlertSettings() {
  const q = useQuery({ queryKey: ["alerts", "page"], queryFn: () => get<Page>("/api/alerts/page") });
  return (
    <div className="mx-auto max-w-[1100px] space-y-4">
      <div><h1 className="text-3xl font-bold">⚙️ Alert Settings</h1>
        <p className="text-sm text-muted">Discord reminders for deadlines and new projection data. Saved to alert_settings.json, which the GitHub Actions notifier reads.</p></div>
      <QueryState q={q} loading="Loading settings…">{(p) => <Editor p={p} />}</QueryState>
    </div>
  );
}
