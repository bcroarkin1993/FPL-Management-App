/**
 * Projected Lineups -- every matchup's projected XI at a glance; click one
 * for its pitch (club colour, start likelihood as border and opacity), squad
 * cards and the Premier League's own predicted XI. From fpl/lineups_service,
 * the module the legacy page renders from.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get } from "../../lib/api";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

interface XiRow { Player: string; Position: string; Group: string }
interface Matchup { index: number; home: string; away: string; home_xi: XiRow[]; away_xi: XiRow[]; status: string | null; finished: boolean; actual: boolean }
interface Band { floor: number; colour: string; label: string }
interface PageData { gameweek: number; matchups: Matchup[]; bands: Band[]; group_colours: Record<string, string> }
interface FieldPlayer { name: string; position: string; x: number; y: number; start: number; opacity: number; border: string; hover: string }
interface Card { name: string; position: string; resolved: boolean; form: number; status: string; points: number; goals: number; assists: number; news: string }
interface Side { team: string; colours: { primary: string; secondary: string }; field: FieldPlayer[]; cards: Card[] }
interface Played {
  name: string; position: string; started: boolean; minutes: number; points: number; goals: number; assists: number;
  yellow: number; red: number; bonus: number; breakdown: { label: string; value: number; points: number }[];
}
interface PlayedSide { team: string; colours: { primary: string; secondary: string }; players: Played[]; field: (Played & { x: number; y: number })[] }
interface ActualData { actual: true; status: string; finished: boolean; confirmed: boolean; home: PlayedSide; away: PlayedSide }

/** Goals, assists and cards as icons: a ball, a boot, a card. */
function Events({ p, size = "text-xs" }: { p: Played; size?: string }) {
  if (!p.goals && !p.assists && !p.yellow && !p.red) return null;
  return (
    <span className={`inline-flex items-center gap-0.5 ${size}`} style={{ fontFamily: '"Apple Color Emoji","Segoe UI Emoji","Noto Color Emoji",sans-serif' }}>
      {Array.from({ length: p.goals }, (_, i) => <span key={`g${i}`} title="Goal">⚽</span>)}
      {Array.from({ length: p.assists }, (_, i) => <span key={`a${i}`} title="Assist">👟</span>)}
      {p.yellow > 0 && <span className="inline-block h-3 w-2 rounded-[1px] bg-[#f1c40f]" title="Yellow card" />}
      {p.red > 0 && <span className="inline-block h-3 w-2 rounded-[1px] bg-[#e74c3c]" title="Red card" />}
    </span>
  );
}

/** Lines whose value is a count read as "(n)"; the rest as "×n" when more than one. */
const COUNTED = new Set(["Minutes played", "Defensive contribution", "Saves", "Goals conceded"]);

/** A player's points, with FPL's line-by-line breakdown on hover. */
function PointsWithBreakdown({ p, provisional }: { p: Played; provisional: boolean }) {
  return (
    <span className={`group relative inline-block w-14 cursor-help text-right font-bold ${p.points < 0 ? "text-[#e74c3c]" : "text-[#2ecc71]"}`}>
      {p.points} pts
      <span className="pointer-events-none absolute right-0 top-full z-30 mt-1 hidden w-56 rounded-lg border border-border bg-panel p-2 text-left text-xs font-normal text-text shadow-lg group-hover:block">
        <span className="mb-1 block font-semibold">{p.name}</span>
        {p.breakdown.map((b, i) => (
          <span key={i} className="flex justify-between gap-2">
            <span className="text-muted">{b.label}{COUNTED.has(b.label) ? ` (${b.value})` : b.label !== "Bonus" && b.value > 1 ? ` ×${b.value}` : ""}</span>
            <span className={b.points < 0 ? "text-[#e74c3c]" : "text-[#2ecc71]"}>{b.points > 0 ? `+${b.points}` : b.points}</span>
          </span>
        ))}
        <span className="mt-1 flex justify-between border-t border-border pt-1 font-semibold"><span>Total</span><span>{p.points}</span></span>
        {provisional && p.bonus > 0 && <span className="mt-1 block text-[10px] text-muted">Bonus is provisional until FPL confirms the result.</span>}
      </span>
    </span>
  );
}
interface MatchData {
  actual: false;
  home: Side; away: Side;
  pl: null | { caption: string } | { url: string | null; updated: string | null; graphics: { team: string; image: string | null }[]; news: { team: string; text: string }[] };
}

const STATUS_COLOUR: Record<string, string> = { Out: "#e74c3c", Doubtful: "#e67e22", Questionable: "#f1c40f", Likely: "#2ecc71", Available: "#27ae60" };
const formColour = (f: number) => (f <= 0 ? "#888" : f >= 6 ? "#27ae60" : f >= 4 ? "#2ecc71" : f >= 2 ? "#f1c40f" : "#e74c3c");
/** The hover lines as a plain tooltip. */
const plain = (html: string) => html.replace(/<br>/g, "\n").replace(/<[^>]+>/g, "");

function XiList({ rows, colours }: { rows: XiRow[]; colours: Record<string, string> }) {
  if (!rows.length) return <div className="text-xs text-muted">Lineup not available</div>;
  return (
    <div className="space-y-0.5">
      {rows.map((r, i) => (
        <div key={i} className={`flex items-center gap-1.5 text-xs ${i > 0 && rows[i - 1]!.Group !== r.Group ? "mt-1.5" : ""}`}>
          <span className="w-8 shrink-0 rounded px-1 text-center text-[10px] font-bold text-white" style={{ background: colours[r.Group] ?? "#888" }}>{r.Group}</span>
          <span className="w-7 shrink-0 text-center text-[10px] font-semibold" style={{ color: colours[r.Group] ?? "#ccc" }}>{r.Position}</span>
          <span className="truncate">{r.Player}</span>
        </div>
      ))}
    </div>
  );
}

/** A pitch 10 wide and 6 tall (y from -0.5), own goal at the bottom. */
function Pitch({ side }: { side: Side }) {
  return (
    <div className="relative aspect-[10/8] w-full overflow-hidden rounded-lg bg-[#1f7a3a]">
      <div className="absolute inset-[4%] rounded-sm border-2 border-white/70" />
      <div className="absolute left-[4%] right-[4%] top-1/2 border-t-2 border-dashed border-white/60" />
      <div className="absolute left-1/2 top-1/2 aspect-square w-[18%] -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white/50" />
      {side.field.map((p, i) => (
        <div key={i} title={plain(p.hover)} className="absolute flex -translate-x-1/2 translate-y-1/2 flex-col items-center"
          style={{ left: `${p.x * 10}%`, bottom: `${((p.y + 0.5) / 6) * 100}%` }}>
          <span className="mb-0.5 max-w-40 truncate rounded bg-black/55 px-1.5 text-[11px] font-semibold leading-4 text-white">{p.name}</span>
          {/* A dark ring between the likelihood border and the club fill, so a
              red border still reads on a red shirt. */}
          <span className="h-7 w-7 rounded-full" style={{ background: side.colours.primary, opacity: p.opacity, border: `3px solid ${p.border}`, boxShadow: "0 0 0 2px rgba(0,0,0,0.55)" }} />
          {p.start < 70 && <span className="mt-0.5 rounded bg-black/55 px-1 text-[10px] font-bold leading-4" style={{ color: p.border }}>{Math.round(p.start)}% to start</span>}
        </div>
      ))}
    </div>
  );
}

function Cards({ cards }: { cards: Card[] }) {
  return (
    <div className="space-y-1.5">
      {cards.map((c, i) => (
        <div key={i} className="flex items-center gap-3 rounded-lg bg-[#2c3e50] px-3 py-2" style={{ borderLeft: `4px solid ${formColour(c.form)}` }}>
          <span className="w-10 shrink-0 rounded bg-[#34495e] py-1 text-center text-xs font-bold">{c.position}</span>
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 font-semibold">
              <span className="truncate">{c.name}</span>
              {c.status !== "Available" && <span className="rounded px-1.5 text-[11px] text-white" style={{ background: STATUS_COLOUR[c.status] ?? "#27ae60" }}>{c.status}</span>}
            </div>
            {c.resolved ? (
              <div className="mt-0.5 flex gap-4 text-xs">
                <span className="font-semibold" style={{ color: formColour(c.form) }}>Form {c.form.toFixed(1)}</span>
                <span className="text-[#2ecc71]">Pts {c.points}</span>
                <span>G {c.goals} · A {c.assists}</span>
              </div>
            ) : <div className="mt-0.5 text-xs text-muted">Stats unavailable</div>}
            {c.news && <div className="mt-0.5 truncate text-xs italic text-muted" title={c.news}>{c.news}</div>}
          </div>
        </div>
      ))}
    </div>
  );
}

/** A match that has kicked off: who actually played, from FPL's live data. */
function ActualPitch({ side }: { side: PlayedSide }) {
  return (
    <div className="relative aspect-[10/8] w-full overflow-hidden rounded-lg bg-[#1f7a3a]">
      <div className="absolute inset-[4%] rounded-sm border-2 border-white/70" />
      <div className="absolute left-[4%] right-[4%] top-1/2 border-t-2 border-dashed border-white/60" />
      <div className="absolute left-1/2 top-1/2 aspect-square w-[18%] -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white/50" />
      {side.field.map((p, i) => (
        <div key={i} title={`${p.name} · ${p.minutes}' · ${p.points} pts`} className="absolute flex -translate-x-1/2 translate-y-1/2 flex-col items-center"
          style={{ left: `${p.x * 10}%`, bottom: `${((p.y + 0.5) / 6) * 100}%` }}>
          <span className="mb-0.5 max-w-40 truncate rounded bg-black/55 px-1.5 text-[11px] font-semibold leading-4 text-white">{p.name}</span>
          <span className="flex h-7 w-7 items-center justify-center rounded-full text-[11px] font-bold text-white" style={{ background: side.colours.primary, border: "2px solid rgba(255,255,255,0.8)", boxShadow: "0 0 0 2px rgba(0,0,0,0.55)", textShadow: "0 0 3px #000" }}>{p.points}</span>
          {(p.goals > 0 || p.assists > 0 || p.yellow > 0 || p.red > 0) && <span className="mt-0.5 rounded bg-black/55 px-1 leading-4"><Events p={p} size="text-[11px]" /></span>}
        </div>
      ))}
    </div>
  );
}

function PlayedList({ players, provisional }: { players: Played[]; provisional: boolean }) {
  const row = (p: Played, i: number) => (
    <div key={i} className="flex items-center gap-3 rounded-lg bg-[#2c3e50] px-3 py-1.5 text-sm">
      <span className="w-10 shrink-0 rounded bg-[#34495e] py-0.5 text-center text-xs font-bold">{p.position}</span>
      <span className="min-w-0 flex-1 truncate font-semibold">{p.name}</span>
      <Events p={p} />
      <span className="w-9 text-right text-xs text-muted">{p.minutes}'</span>
      <span className="w-12 text-center">{p.bonus > 0 && <span className="rounded bg-[#f0c419] px-1.5 text-[11px] font-bold text-[#1a1a2e]" title={provisional ? "Bonus points (provisional)" : "Bonus points"}>+{p.bonus} B</span>}</span>
      <PointsWithBreakdown p={p} provisional={provisional} />
    </div>
  );
  const subs = players.filter((p) => !p.started);
  return (
    <div className="space-y-1.5">
      {players.filter((p) => p.started).map(row)}
      {subs.length > 0 && <div className="pt-1 text-xs font-semibold uppercase tracking-wide text-muted">Came on</div>}
      {subs.map(row)}
    </div>
  );
}

function Drill({ index, bands }: { index: number; bands: Band[] }) {
  const q = useQuery({ queryKey: ["lineups", "match", index], queryFn: () => get<MatchData | ActualData>(`/api/fpl/lineups/match/${index}`), refetchInterval: 60_000 });
  if (q.isPending) return <Skeleton label="Loading the match…" />;
  if (q.isError) return <Notice kind="warning" text={(q.error as Error).message} />;
  if (q.data.actual) {
    const a = q.data;
    return (
      <div className="space-y-3">
        <Caption>{a.finished ? "Full time" : "In play"} — the XIs that actually started, from FPL's live data; markers show each player's points. Hover a player's points for the breakdown{!a.confirmed ? "; bonus is provisional until FPL confirms the result" : ""}.</Caption>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {[a.home, a.away].map((s) => (
            <div key={s.team} className="min-w-0 space-y-2">
              <h3 className="flex items-center gap-2 text-lg font-bold"><span className="inline-block h-4 w-4 rounded-sm" style={{ background: s.colours.primary }} />{s.team}</h3>
              <ActualPitch side={s} />
              <PlayedList players={s.players} provisional={!a.confirmed} />
            </div>
          ))}
        </div>
      </div>
    );
  }
  const m = q.data;
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <span>Start likelihood (marker border; fainter = less likely; below 70% it is printed):</span>
        {bands.map((b) => <span key={b.label} className="flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: b.colour }} />{b.label}</span>)}
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {[m.home, m.away].map((s) => (
          <div key={s.team} className="min-w-0 space-y-2">
            <h3 className="flex items-center gap-2 text-lg font-bold"><span className="inline-block h-4 w-4 rounded-sm" style={{ background: s.colours.primary }} />{s.team}</h3>
            {s.field.length ? <Pitch side={s} /> : <Notice kind="info" text="No lineup data available for this team." />}
            <div className="text-sm font-semibold">Squad details</div>
            <Cards cards={s.cards} />
          </div>
        ))}
      </div>
      {m.pl && ("caption" in m.pl ? <Caption>{m.pl.caption}</Caption> : (
        <div className="space-y-2 border-t border-border pt-3">
          <SectionTitle>Premier League — official predicted XI {m.pl.url && <a className="ml-2 text-sm font-normal text-accent underline" href={m.pl.url} target="_blank" rel="noreferrer">article</a>}</SectionTitle>
          {m.pl.updated && <Caption>Updated {m.pl.updated}</Caption>}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {m.pl.graphics.map((g) => (
              <figure key={g.team} className="space-y-1">
                {g.image ? <img src={g.image} alt={`${g.team} predicted XI`} className="w-full rounded-lg" /> : <Caption>{g.team} — no graphic published</Caption>}
                {g.image && <figcaption className="text-center text-xs text-muted">{g.team}</figcaption>}
              </figure>
            ))}
          </div>
          {m.pl.news.length > 0 && (
            <details className="rounded-lg border border-border px-3 py-2 text-sm">
              <summary className="cursor-pointer">Premier League team news</summary>
              <div className="mt-2 space-y-2">{m.pl.news.map((n) => <p key={n.team}><Md text={`**${n.team}** — ${n.text}`} /></p>)}</div>
            </details>
          )}
        </div>
      ))}
    </div>
  );
}

export default function Lineups() {
  // Refreshed each minute, so a match's badge and XI follow it from kick-off.
  const q = useQuery({ queryKey: ["lineups", "page"], queryFn: () => get<PageData>("/api/fpl/lineups/page"), refetchInterval: 60_000 });
  const [picked, setPicked] = useState<number | null>(null);
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <QueryState q={q} loading="Loading projected lineups…">{(p) => {
        const sel = picked ?? p.matchups[0]?.index ?? null;
        const current = p.matchups.find((m) => m.index === sel);
        return (
          <>
            <div>
              <h1 className="text-3xl font-bold">Projected Lineups — GW {p.gameweek}</h1>
              <p className="text-sm text-muted">Rotowire's projected XIs with each player's form and availability; once a match kicks off, the XIs that actually started. Click a match to see its pitch and squad.</p>
            </div>
            {p.matchups.length === 0 ? <Notice kind="warning" text="No matchups available. Rotowire may not have published lineups yet." /> : (
              <>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {p.matchups.map((m) => (
                    <button key={m.index} onClick={() => setPicked(m.index)}
                      className={`rounded-lg border bg-[#1e2a3a] p-3 text-left transition ${m.index === sel ? "border-accent" : "border-[#2c3e50] hover:border-muted"}`}>
                      <div className="mb-1 text-center text-sm font-bold">{m.home} <span className="font-normal text-muted">vs</span> {m.away}</div>
                      <div className="mb-2 flex justify-center gap-2 text-[11px]">
                        {m.status && <span className={`rounded px-1.5 font-bold ${m.finished ? "bg-[#34495e] text-white" : "bg-[#e74c3c] text-white"}`}>{m.status}</span>}
                        <span className="text-muted">{m.actual ? "Actual XI" : "Projected XI"}</span>
                        {m.index === sel && <span className="rounded bg-accent/15 px-1.5 font-semibold text-accent">Shown below</span>}
                      </div>
                      <div className="grid grid-cols-2 gap-3">
                        <XiList rows={m.home_xi} colours={p.group_colours} />
                        <XiList rows={m.away_xi} colours={p.group_colours} />
                      </div>
                    </button>
                  ))}
                </div>
                {current && (
                  <div className="space-y-2 border-t border-border pt-4">
                    <h2 className="text-xl font-bold">{current.home} vs {current.away}{current.status && <span className="ml-3 rounded bg-[#34495e] px-2 py-0.5 align-middle text-sm">{current.status}</span>}</h2>
                    <Drill index={current.index} bands={p.bands} />
                  </div>
                )}
              </>
            )}
          </>
        );
      }}</QueryState>
    </div>
  );
}
