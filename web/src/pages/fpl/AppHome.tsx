/**
 * FPL App Home -- the landing page: the gameweek, its fixtures, a card per
 * configured league, the in-form players and the injury watchlist. Each card
 * is its own query, so a slow league never holds up the fixtures.
 * From fpl/app_home_service, which the legacy home page draws from too.
 */
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { get } from "../../lib/api";
import { Caption, QueryState } from "../../components/ui";

interface Scorer { name: string; goals: number }
interface Fixture { home: string; away: string; home_code: number; away_code: number; home_score: number | null; away_score: number | null;
  state: "ft" | "live" | "upcoming"; kickoff: string | null; home_scorers: Scorer[]; away_scorers: Scorer[] }
interface Row { rank: number | null; name: string; points: number; record: string | null; is_me: boolean }
interface Card { kind: "draft" | "classic" | "h2h"; name: string; members: number; subtitle: string | null; rows: Row[] | null }
interface Player { name: string; team: string; position: string; form: number; points: number; status?: "out" | "doubt"; news?: string }

const BADGE = (code: number) => `https://resources.premierleague.com/premierleague/badges/25/t${code}.png`;
const POS: Record<string, string> = { GK: "bg-[#f59e0b]/20 text-[#fbbf24]", DEF: "bg-[#3b82f6]/20 text-[#93c5fd]", MID: "bg-[#10b981]/20 text-[#6ee7b7]", FWD: "bg-[#ef4444]/20 text-[#fca5a5]" };
const KIND = { draft: { icon: "📋", label: "Draft" }, classic: { icon: "🏆", label: "Classic" }, h2h: { icon: "⚔️", label: "Head-to-Head" } } as const;
const MEDAL: Record<number, string> = { 1: "🥇", 2: "🥈", 3: "🥉" };

function kickoff(iso: string | null) {
  if (!iso) return "Upcoming";
  return new Date(iso).toLocaleString("en-US", { timeZone: "America/New_York", weekday: "short", month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short" });
}

function Section({ icon, title, children }: { icon: string; title: string; children: React.ReactNode }) {
  return (
    <section className="space-y-2">
      <h2 className="flex items-center gap-2 border-b border-rule pb-1.5 text-lg font-bold"><span>{icon}</span>{title}</h2>
      {children}
    </section>
  );
}

function Hero() {
  const q = useQuery({ queryKey: ["app-home", "hero"], queryFn: () => get<{ gameweek: number; live: boolean | null }>("/api/app-home/hero"), refetchInterval: 120_000 });
  const h = q.data;
  return (
    <div className="rounded-xl bg-gradient-to-br from-[#37003c] via-[#5a0060] to-[#37003c] px-7 py-5 text-white">
      <h1 className="text-3xl font-bold">⚽ FPL Manager Dashboard</h1>
      <p className="text-sm text-white/70">Your command centre for Draft and Classic FPL</p>
      {h && (
        <div className="mt-3 flex flex-wrap gap-2 text-sm font-semibold">
          <span className="rounded-full bg-white/15 px-3 py-1">🏟️ Gameweek {h.gameweek}</span>
          {h.live === true && <span className="rounded-full bg-accent/25 px-3 py-1 text-accent">🟢 Live</span>}
          {h.live === false && <span className="rounded-full bg-white/10 px-3 py-1">📅 Upcoming</span>}
          {h.live === null && <span className="rounded-full bg-white/10 px-3 py-1 text-white/60" title="FPL's live status could not be read">Status unknown</span>}
        </div>
      )}
    </div>
  );
}

function scorers(list: Scorer[]) {
  return list.map((s) => (s.goals > 1 ? `${s.name} (${s.goals})` : s.name)).join(", ");
}

function FixtureCard({ f }: { f: Fixture }) {
  const done = f.state === "ft";
  const res = (mine: number | null, theirs: number | null) =>
    !done || mine == null || theirs == null ? "text-text" : mine > theirs ? "text-accent font-bold" : mine < theirs ? "text-muted" : "text-text";
  const border = f.state === "live" ? "border-accent/60" : done ? "border-border" : "border-border/60";
  return (
    <div className={`grid grid-cols-[1fr_auto_1fr] items-center gap-3 rounded-lg border ${border} bg-panel px-3 py-2`}>
      <div className="text-right">
        <div className="flex items-center justify-end gap-2"><span className={res(f.home_score, f.away_score)}>{f.home}</span><img src={BADGE(f.home_code)} alt="" className="h-6 w-6" /></div>
        <div className="min-h-[1rem] truncate text-[11px] text-dim">{scorers(f.home_scorers)}</div>
      </div>
      <div className="flex min-w-[86px] flex-col items-center">
        <span className={`text-lg font-bold tabular-nums ${f.state === "live" ? "text-accent" : ""}`}>
          {f.state === "upcoming" ? "vs" : `${f.home_score ?? 0} - ${f.away_score ?? 0}`}
        </span>
        <span className={`text-[10px] uppercase tracking-wide ${f.state === "live" ? "text-accent" : "text-dim"}`}>
          {f.state === "ft" ? "FT" : f.state === "live" ? "Live" : kickoff(f.kickoff)}
        </span>
      </div>
      <div>
        <div className="flex items-center gap-2"><img src={BADGE(f.away_code)} alt="" className="h-6 w-6" /><span className={res(f.away_score, f.home_score)}>{f.away}</span></div>
        <div className="min-h-[1rem] truncate text-[11px] text-dim">{scorers(f.away_scorers)}</div>
      </div>
    </div>
  );
}

function Fixtures() {
  const q = useQuery({ queryKey: ["app-home", "fixtures"], queryFn: () => get<{ gameweek: number; fixtures: Fixture[] }>("/api/app-home/fixtures"),
    refetchInterval: (query) => (query.state.data?.fixtures.some((f) => f.state === "live") ? 60_000 : false) });
  return (
    <Section icon="📅" title="This Week's Fixtures">
      <QueryState q={q} loading="Loading fixtures…">{(d) => d.fixtures.length === 0 ? <Caption>No fixtures found for this gameweek.</Caption>
        : <div className="space-y-1.5">{d.fixtures.map((f, i) => <FixtureCard key={i} f={f} />)}</div>}</QueryState>
    </Section>
  );
}

function StandingRow({ r }: { r: Row }) {
  return (
    <div className={`flex items-center gap-3 rounded px-2.5 py-1.5 text-base ${r.is_me ? "bg-accent/10 font-semibold text-accent" : ""}`}>
      <span className="w-7 text-center text-lg">{r.rank != null && MEDAL[r.rank] ? MEDAL[r.rank] : <b>{r.rank ?? "–"}</b>}</span>
      <span className="flex-1 truncate">{r.name}</span>
      {r.record && <span className="text-sm text-muted">{r.record}</span>}
      <span className="w-16 text-right text-lg font-semibold tabular-nums">{r.points.toLocaleString()}</span>
    </div>
  );
}

function LeagueCard({ c }: { c: Card }) {
  const rows = c.rows ?? [];
  const mine = rows.find((r) => r.is_me);
  const meInTop = mine && mine.rank != null && mine.rank <= 3;
  const shown = mine && !meInTop ? rows.slice(0, 2) : rows.slice(0, 3);
  return (
    <div className="rounded-lg border border-border bg-panel p-4">
      <div className="mb-2 text-lg font-bold">{KIND[c.kind].icon} {c.name}</div>
      {c.rows === null ? (
        <div className="flex items-center justify-between text-base text-muted"><span>👥 {c.members} teams</span><span>{c.subtitle}</span></div>
      ) : (
        <>
          {shown.map((r, i) => <StandingRow key={i} r={r} />)}
          {mine && !meInTop && (<><div className="py-0.5 text-center text-sm tracking-widest text-dim">• • •</div><StandingRow r={mine} /></>)}
        </>
      )}
    </div>
  );
}

function Leagues() {
  const q = useQuery({ queryKey: ["app-home", "leagues"], queryFn: () => get<{ configured: boolean; failed: number; cards: Card[] }>("/api/app-home/leagues") });
  return (
    <Section icon="🏆" title="My Leagues">
      <QueryState q={q} loading="Loading your leagues…">{(d) => {
        if (!d.cards.length) return d.configured
          ? <Caption>Your leagues are configured but couldn't be loaded right now. Try again shortly.</Caption>
          : <Caption>No leagues configured yet. <Link to="/fpl/setup" className="text-accent hover:underline">Set them up on League Setup</Link>.</Caption>;
        return (
          <div className="space-y-5">
            {(["draft", "classic", "h2h"] as const).map((k) => {
              const cards = d.cards.filter((c) => c.kind === k);
              if (!cards.length) return null;
              return <div key={k} className="space-y-2"><div className="text-sm font-semibold uppercase tracking-wide text-muted">{KIND[k].icon} {KIND[k].label}</div>{cards.map((c, i) => <LeagueCard key={i} c={c} />)}</div>;
            })}
            {d.failed > 0 && <Caption>{d.failed} league{d.failed > 1 ? "s" : ""} couldn't be loaded right now.</Caption>}
          </div>
        );
      }}</QueryState>
    </Section>
  );
}

function PosBadge({ p }: { p: string }) {
  return <span className={`w-9 shrink-0 rounded px-1 py-0.5 text-center text-[10px] font-bold ${POS[p] ?? ""}`}>{p}</span>;
}

function InForm() {
  const q = useQuery({ queryKey: ["app-home", "in-form"], queryFn: () => get<Player[]>("/api/app-home/in-form") });
  return (
    <Section icon="🔥" title="In-Form Players">
      <QueryState q={q} loading="Loading players…">{(rows) => (
        <div className="space-y-1">
          {rows.map((p, i) => (
            <div key={p.name + i} className="flex items-center gap-2 rounded-md bg-panel px-2 py-1.5 text-sm">
              <span className="w-5 text-right text-dim">{i + 1}</span>
              <PosBadge p={p.position} />
              <span className="flex-1 truncate font-medium">{p.name}</span>
              <span className="text-xs text-muted">{p.team}</span>
              <span className={`w-11 rounded text-center text-xs font-bold ${p.form >= 7 ? "bg-accent/20 text-accent" : p.form >= 5 ? "bg-warn/20 text-warn" : "bg-white/5 text-muted"}`} title="FPL form: points per match over the last 30 days">{p.form.toFixed(1)}</span>
              <span className="w-14 text-right text-xs tabular-nums text-muted">{p.points} pts</span>
            </div>
          ))}
        </div>
      )}</QueryState>
    </Section>
  );
}

function Injuries() {
  const q = useQuery({ queryKey: ["app-home", "injuries"], queryFn: () => get<Player[]>("/api/app-home/injuries") });
  return (
    <Section icon="🏥" title="Injury Watchlist">
      <QueryState q={q} loading="Loading injuries…">{(rows) => rows.length === 0 ? <Caption>No flagged players. All clear ✅</Caption> : (
        <div className="space-y-1">
          {rows.map((p, i) => (
            <div key={p.name + i} className={`flex items-start gap-2 rounded-md border-l-2 bg-panel px-2 py-1.5 text-sm ${p.status === "out" ? "border-[#f87171]" : "border-warn"}`}>
              <PosBadge p={p.position} />
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2"><span className="truncate font-medium">{p.name}</span><span className="text-xs text-muted">{p.team}</span>
                  <span className={`rounded px-1.5 text-[10px] font-bold ${p.status === "out" ? "bg-[#f87171]/20 text-[#f87171]" : "bg-warn/20 text-warn"}`}>{p.status === "out" ? "OUT" : "DOUBT"}</span></div>
                <div className="truncate text-xs text-dim" title={p.news}>{p.news}</div>
              </div>
            </div>
          ))}
          <Caption>Players who have left the league aren't listed. <Link to="/fpl/availability" className="text-accent hover:underline">Availability</Link> has every flag.</Caption>
        </div>
      )}</QueryState>
    </Section>
  );
}

export default function AppHome() {
  return (
    <div className="mx-auto max-w-[1300px] space-y-6">
      <Hero />
      <div className="grid gap-6 lg:grid-cols-2"><Fixtures /><Leagues /></div>
      <div className="grid gap-6 lg:grid-cols-2"><InForm /><Injuries /></div>
    </div>
  );
}
