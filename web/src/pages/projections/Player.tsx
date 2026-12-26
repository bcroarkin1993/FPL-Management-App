/**
 * One player's projection, explained: a verdict, where the number comes from,
 * why he is X% to start, his next six gameweeks, his season against his
 * position, what he means in your leagues, how the app has projected him
 * before, and the alternatives at his price. Everything is computed in
 * `projections_service.player_detail` / `player_leagues`; this page only
 * draws it. Each section has its own absent state, because an empty panel
 * reads as a bug rather than as "nobody has an opinion about him".
 */
import { useEffect, type ReactNode } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { useQuery } from "@tanstack/react-query";
import {
  get,
  type HistoryWeek,
  type PlayerDetail,
  type PlayerLeagues,
  type PlayerWeek,
} from "../../lib/api";
import { Caption, Md, QueryState } from "../../components/ui";
import { fdrColours } from "../../components/fdr";
import PlayerSearch from "../../components/PlayerSearch";
import { CLUB_COLOURS, POS_NAMES } from "../../lib/clubs";
import { ACCENT_FFP, ACCENT_ROTOWIRE } from "./Sources";

const SOURCE_COLOURS: Record<string, string> = { rotowire: ACCENT_ROTOWIRE, ffp: ACCENT_FFP, fpl_ep: "#c084fc" };
const SHORT: Record<string, string> = { rotowire: "Rotowire", ffp: "FFP", fpl_ep: "FPL" };
const LAST_KEY = "projections.lastPlayer";

const fmt = (v: number | null | undefined, d = 2) => (v == null ? "—" : v.toFixed(d));
const pct = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v * 100)}%`);

/** The player last opened here, so the Blended board can mark his row. */
export function lastViewedPlayer(): string | null {
  try {
    return sessionStorage.getItem(LAST_KEY);
  } catch {
    return null;
  }
}

export default function PlayerPage() {
  const { code } = useParams();
  const q = useQuery({
    queryKey: ["projections", "player", code],
    queryFn: () => get<PlayerDetail>(`/api/projections/player/${code}`),
  });
  return (
    <div className="space-y-5">
      <QueryState q={q} loading="Explaining the projection…">
        {(d) => <Detail d={d} />}
      </QueryState>
    </div>
  );
}

function Detail({ d }: { d: PlayerDetail }) {
  const navigate = useNavigate();
  const p = d.player;

  useEffect(() => {
    document.title = `${p.name} · Projections`;
    try {
      sessionStorage.setItem(LAST_KEY, String(p.code));
    } catch {
      /* private mode: the board just won't mark his row */
    }
    return () => {
      document.title = "FPL Management";
    };
  }, [p.code, p.name]);

  // ← / → step through the board in its own order.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const to = e.key === "ArrowLeft" ? d.nav.prev : e.key === "ArrowRight" ? d.nav.next : null;
      if (to) navigate(`/projections/player/${to.code}`);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [d.nav.prev, d.nav.next, navigate]);

  return (
    <>
      <NavBar d={d} />
      <Hero d={d} />
      <News d={d} />
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title="Where the number comes from">
          <Blend d={d} />
        </Panel>
        <Panel title={`Why ${pct(d.start.pct)} to start`}>
          <StartTrack d={d} />
        </Panel>
      </div>
      <Panel title="The next six gameweeks">
        <Run d={d} />
      </Panel>
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title={d.season.ok ? `Season against other ${d.season.field}` : "Season so far"}>
          <Season d={d} />
        </Panel>
        <Panel title="In your leagues">
          <Leagues code={p.code} />
        </Panel>
      </div>
      <Panel title="How the app has projected him">
        <History d={d} />
      </Panel>
      <Panel title="Alternatives at his price">
        <Alternatives d={d} />
      </Panel>
    </>
  );
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-rule bg-panel p-4 text-text">
      <h2 className="mb-3 text-lg font-semibold">{title}</h2>
      {children}
    </section>
  );
}

function NavBar({ d }: { d: PlayerDetail }) {
  const { prev, next, rank, of } = d.nav;
  return (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <Link to="/projections" className="text-accent hover:underline">← Projections Hub</Link>
      <PlayerSearch className="order-last w-full sm:order-none sm:w-auto sm:min-w-[18rem] sm:flex-1 lg:max-w-md" />
      <div className="ml-auto flex items-center gap-2 text-muted">
        {prev && (
          <Link to={`/projections/player/${prev.code}`} className="rounded-lg border border-rule px-3 py-1.5 hover:border-accent" title="Previous on the board (←)">
            ‹ {prev.name}
          </Link>
        )}
        {rank != null && <span className="px-1">#{rank} of {of}</span>}
        {next && (
          <Link to={`/projections/player/${next.code}`} className="rounded-lg border border-rule px-3 py-1.5 hover:border-accent" title="Next on the board (→)">
            {next.name} ›
          </Link>
        )}
      </div>
    </div>
  );
}

const STATUS_PILL: Record<string, { label: string; bg: string; fg: string }> = {
  a: { label: "Fit", bg: "#123a26", fg: "#5ff0a6" },
  d: { label: "Doubt", bg: "#3d2c08", fg: "#ffc23d" },
  i: { label: "Injured", bg: "#3d1218", fg: "#ff7a85" },
  s: { label: "Suspended", bg: "#3d1218", fg: "#ff7a85" },
  u: { label: "Unavailable", bg: "#2c2c3a", fg: "#c0c0d0" },
  n: { label: "Not in squad", bg: "#2c2c3a", fg: "#c0c0d0" },
};

function Shirt({ fill, stroke, className = "" }: { fill: string; stroke: string; className?: string }) {
  return (
    <svg viewBox="0 0 26 24" className={className} aria-hidden="true">
      <path d="M8 1 L3 4 L0 9 L4 11 L5 9 L5 23 L21 23 L21 9 L22 11 L26 9 L23 4 L18 1 Q13 5 8 1Z" fill={fill} stroke={stroke} strokeWidth="1" />
    </svg>
  );
}

function Hero({ d }: { d: PlayerDetail }) {
  const p = d.player;
  const club = (p.team && CLUB_COLOURS[p.team]) || { bg: "#2a2a3e", fg: "#e0e0e0", name: p.team ?? "" };
  const status = STATUS_PILL[p.status ?? ""] ?? null;
  const opp = d.run.weeks?.[0]?.fixtures?.join(", ");
  const season = d.season.ok ? d.season : null;
  const proj = d.projection.proj ?? 0;
  const ceiling = d.projection.proj_start ?? 0;
  return (
    <header className="overflow-hidden rounded-xl border border-rule bg-panel text-text">
      <div
        className="flex flex-wrap items-center gap-4 px-5 py-4"
        style={{ background: `linear-gradient(100deg, ${club.bg}55 0%, #1a1a2e 70%)`, borderBottom: `3px solid ${club.bg}` }}
      >
        <Shirt fill={club.bg} stroke={club.fg} className="h-14 w-14 shrink-0" />
        <div className="min-w-0 flex-1">
          <h1 className="text-3xl font-bold leading-tight">{p.name}</h1>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-sm">
            <span className="rounded-full px-2.5 py-0.5 font-semibold" style={{ background: club.bg, color: club.fg }}>{club.name}</span>
            {p.pos && <span className="rounded-full bg-[#2c2c48] px-2.5 py-0.5 font-semibold">{POS_NAMES[p.pos] ?? p.pos}</span>}
            {status && (
              <span className="rounded-full px-2.5 py-0.5 font-semibold" style={{ background: status.bg, color: status.fg }}>
                {status.label}{p.status === "d" && p.chance != null ? ` ${p.chance}%` : ""}
              </span>
            )}
            <span className="text-muted">
              {[season?.price != null ? `£${season.price.toFixed(1)}m` : null, season?.owned_pct != null ? `${season.owned_pct.toFixed(1)}% owned` : null,
                p.full_name !== p.name ? p.full_name : null].filter(Boolean).join(" · ")}
            </span>
          </div>
        </div>
        <div className="text-right text-sm text-muted">
          GW{d.gameweek}{opp ? <> vs <b className="text-text">{opp}</b></> : null}
        </div>
      </div>
      <div className="grid gap-5 px-5 py-4 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] md:items-end">
        <p className="text-[1.05rem] leading-relaxed [&_strong]:text-warn">
          <Md text={d.verdict} />
        </p>
        <div className="flex items-end gap-4">
          <div>
            <div className="text-xs text-muted">Expected points</div>
            <div className="text-5xl font-extrabold leading-none">{fmt(d.projection.proj)}</div>
          </div>
          <div className="flex-1 pb-1">
            <div className="flex justify-between text-xs text-muted">
              <span>{pct(d.projection.start_pct)} to start</span>
              <span>if he starts {fmt(d.projection.proj_start)}</span>
            </div>
            <div className="relative mt-1.5 h-2.5 rounded-full bg-[#2c2c48]">
              <div className="absolute inset-y-0 left-0 rounded-full bg-accent" style={{ width: `${ceiling > 0 ? Math.min(100, (proj / ceiling) * 100) : 0}%` }} />
            </div>
            {d.nav.pos_rank != null && (
              <div className="mt-1.5 text-xs text-muted">#{d.nav.pos_rank} of {d.nav.pos_of} {(POS_NAMES[p.pos ?? ""] ?? "").toLowerCase()}s · #{d.nav.rank} overall</div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}

function News({ d }: { d: PlayerDetail }) {
  const p = d.player;
  if (!p.news) return null;
  const s = STATUS_PILL[p.status ?? ""] ?? STATUS_PILL.d!;
  return (
    <div className="rounded-lg px-4 py-2.5 text-sm" style={{ background: s.bg, color: s.fg, border: `1px solid ${s.fg}55` }}>
      <b>{s.label}.</b> {p.news}
    </div>
  );
}

/* ---- C: the blend --------------------------------------------------------- */

function Blend({ d }: { d: PlayerDetail }) {
  const priced = d.sources.filter((s) => s.value != null);
  if (!priced.length) return <Caption>No source priced him this gameweek, so there is nothing to blend.</Caption>;
  const total = d.projection.proj_start ?? 0;
  const parts = d.sources.filter((s) => s.value != null && s.share);
  const max = Math.max(...priced.map((s) => s.value!), total, 1) * 1.1;
  // Close values share no label row: each label takes the first row whose
  // last label is at least 16% of the scale away.
  const lastInRow: number[] = [];
  const rowOf = new Map<string, number>();
  [...priced].sort((a, b) => a.value! - b.value!).forEach((s) => {
    const x = s.value! / max;
    let row = lastInRow.findIndex((last) => x - last >= 0.16);
    if (row < 0) row = lastInRow.length;
    lastInRow[row] = x;
    rowOf.set(s.key, row);
  });
  return (
    <div>
      <div className="flex justify-between text-sm">
        <span className="text-muted">If he starts</span>
        <b>{fmt(total)}</b>
      </div>
      <div className="mt-1.5 flex h-8 overflow-hidden rounded-lg bg-[#2c2c48]" role="img" aria-label="Each source's contribution to the blend">
        {parts.map((s) => {
          const c = s.value! * s.share!;
          return (
            <div
              key={s.key}
              className="flex items-center justify-center overflow-hidden text-xs font-bold text-[#111]"
              style={{ width: `${total > 0 ? (c / total) * 100 : 0}%`, background: SOURCE_COLOURS[s.key] }}
              title={`${s.label}: ${fmt(s.value)} × ${Math.round(s.share! * 100)}% = ${fmt(c)}`}
            >
              {c / total > 0.12 ? `${SHORT[s.key]} ${fmt(c)}` : ""}
            </div>
          );
        })}
      </div>
      <div className="mt-1.5 text-xs text-muted">
        {d.sources.map((s) => (s.share ? `${SHORT[s.key]} ${Math.round(s.share * 100)}% of the blend` : `${SHORT[s.key]} ${s.value == null ? "not priced" : "no weight"}`)).join(" · ")}
      </div>

      <div className="mt-6 text-xs text-muted">Each source's number, on one scale</div>
      <div className="relative mt-5" style={{ height: 48 + lastInRow.length * 16 }}>
        <div className="absolute inset-x-0 top-3 border-t border-dashed border-rule" />
        {[0, max / 2, max].map((t, i) => (
          <span key={i} className="absolute -top-3 text-[11px] text-dim" style={{ left: `${(t / max) * 100}%`, transform: i === 2 ? "translateX(-100%)" : i ? "translateX(-50%)" : "none" }}>
            {t.toFixed(1)}
          </span>
        ))}
        {priced.map((s) => (
          <div key={s.key} className="absolute -translate-x-1/2 text-center text-xs" style={{ left: `${(s.value! / max) * 100}%`, top: 0 }}>
            <i className="mx-auto block h-3.5 w-3.5 rounded-full border-2 border-panel" style={{ background: SOURCE_COLOURS[s.key], marginTop: 6 }} />
            <span className="relative block whitespace-nowrap" style={{ top: 22 + (rowOf.get(s.key) ?? 0) * 16 }}>{SHORT[s.key]} {fmt(s.value)}</span>
          </div>
        ))}
        {total > 0 && (
          <div className="absolute -translate-x-1/2" style={{ left: `${(total / max) * 100}%`, top: 3 }} title={`Blend ${fmt(total)}`}>
            <i className="block h-4 w-4 rounded-full border-2 border-accent" />
          </div>
        )}
      </div>
      <Caption>
        <Md text={`Each on the *if he starts* basis; the green ring is the blend. Weights ${d.sources.map((s) => `${SHORT[s.key]} ${Math.round(s.weight * 100)}`).join(" / ")}, renormalised over whichever sources priced him${d.projection.spread ? `. The sources are **${fmt(d.projection.spread)}** apart` : ""}.`} />
      </Caption>
    </div>
  );
}

/* ---- B: the start track --------------------------------------------------- */

const ORIGIN_LABEL: Record<string, string> = {
  ffp: "FFP", fpl_ep: "FPL chance", listed: "Listed floor", split: "XIs split", default: "Assumed",
};

function StartTrack({ d }: { d: PlayerDetail }) {
  const s = d.start;
  if (s.pct == null || s.opinion == null) return <Caption>The engine recorded no start reasoning for him.</Caption>;
  type Mark = { at: number; label: string; colour: string; strong?: boolean; hollow?: boolean; below?: boolean };
  const marks: Mark[] = [];
  marks.push({ at: s.opinion, label: `${ORIGIN_LABEL[s.origin ?? ""] ?? "Opinion"} ${pct(s.opinion)}`, colour: "#9ca3af", below: true });
  if (s.implied_omission != null) marks.push({ at: s.implied_omission, label: `omission alone ${pct(s.implied_omission)}`, colour: "#ff4757", hollow: true, below: true });
  if (s.before_cap != null && Math.abs(s.before_cap - s.opinion) > 1e-6 && Math.abs(s.before_cap - s.pct) > 1e-6)
    marks.push({ at: s.before_cap, label: pct(s.before_cap), colour: "#9ca3af", below: true });
  const moved = Math.abs(s.pct - s.opinion) > 1e-6;
  marks.push({ at: s.pct, label: pct(s.pct), colour: "#ffa502", strong: true });
  const cap = s.ceiling != null && s.ceiling < 1 ? s.ceiling : null;
  // Collision-avoid the below labels: alternate their depth when close.
  const below = marks.filter((m) => m.below).sort((a, b) => a.at - b.at);
  const depth = new Map<Mark, number>();
  below.forEach((m, i) => depth.set(m, i > 0 && Math.abs(m.at - below[i - 1]!.at) < 0.14 && depth.get(below[i - 1]!) === 0 ? 1 : 0));

  return (
    <div>
      <div className="relative mx-2 mt-7 h-20">
        <div className="absolute inset-x-0 top-3 h-1.5 rounded-full" style={{ background: "linear-gradient(90deg,#4a1822,#4a4018 50%,#14472c)" }} />
        {moved && (
          <div className="absolute top-[13px] h-0.5 bg-bad" style={{ left: `${Math.min(s.pct, s.opinion) * 100}%`, width: `${Math.abs(s.pct - s.opinion) * 100}%` }} />
        )}
        {cap != null && (
          <div className="absolute -top-2 h-9 w-0.5 bg-bad" style={{ left: `${cap * 100}%` }} title={`FPL chance of playing ${pct(cap)}`}>
            <span className="absolute -top-5 -translate-x-1/2 whitespace-nowrap text-[11px] text-bad">FPL cap {pct(cap)}</span>
          </div>
        )}
        {marks.map((m, i) => (
          <div key={i} className="absolute -translate-x-1/2 text-center" style={{ left: `${m.at * 100}%`, top: 0 }}>
            <i
              className="mx-auto block rounded-full border-2 border-panel"
              style={{ width: m.strong ? 20 : 14, height: m.strong ? 20 : 14, marginTop: m.strong ? 2 : 5, background: m.hollow ? "transparent" : m.colour, borderColor: m.hollow ? m.colour : undefined }}
            />
            <span
              className={`absolute left-1/2 -translate-x-1/2 whitespace-nowrap text-xs ${m.strong ? "font-bold text-warn" : "text-muted"}`}
              style={m.below ? { top: 26 + (depth.get(m) ?? 0) * 16 } : { top: -20 }}
            >
              {m.label}
            </span>
          </div>
        ))}
        <span className="absolute -bottom-1 left-0 text-[11px] text-dim">0%</span>
        <span className="absolute -bottom-1 right-0 text-[11px] text-dim">100%</span>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        {s.xis.map((x) => (
          <div key={x.key} className="flex items-center gap-2 rounded-lg bg-[#22223a] px-3 py-2 text-sm">
            <Shirt
              fill={x.vote === "in" ? "#14472c" : x.vote === "out" ? "#4a1822" : "transparent"}
              stroke={x.vote === "in" ? "#00ff87" : x.vote === "out" ? "#ff4757" : "#6b7280"}
              className="h-6 w-6"
            />
            {x.label.replace("'s projected XI", "")}:{" "}
            <b className={x.vote === "in" ? "text-accent" : x.vote === "out" ? "text-bad" : "text-muted"}>
              {x.vote === "in" ? "starts" : x.vote === "out" ? "left out" : "no opinion"}
            </b>
          </div>
        ))}
      </div>
      <ol className="mt-3 space-y-1.5">
        {s.steps.map((st, i) => (
          <li key={i} className="flex gap-2.5 text-sm">
            <span className="mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[#2c2c48] text-xs">{i + 1}</span>
            <span><Md text={st.text} /></span>
          </li>
        ))}
      </ol>
      <Caption>The projected XIs decide who starts only when they agree. FPL's chance of playing is a ceiling, never a source.</Caption>
    </div>
  );
}

/* ---- D: the fixture run --------------------------------------------------- */

/** `rgb(r,g,b)` at an alpha: FFP's mid difficulty is near-white, so a solid
 *  column would wash out the bars drawn on it. */
function tint(rgb: string, alpha: number): string {
  const m = rgb.match(/\d+/g);
  return m && m.length >= 3 ? `rgba(${m[0]},${m[1]},${m[2]},${alpha})` : rgb;
}

function Run({ d }: { d: PlayerDetail }) {
  const weeks: PlayerWeek[] = d.run.weeks ?? [];
  if (!d.run.ok || !weeks.length) return <Caption>{d.run.reason ?? "No forecast."}</Caption>;
  const max = Math.max(...weeks.map((w) => Math.max(w.points ?? 0, w.if_starts ?? 0)), 1);
  return (
    <>
      <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 sm:gap-3">
        {weeks.map((w) => {
          const fdr = w.difficulty != null ? fdrColours(w.difficulty) : null;
          return (
            <div key={w.gw} className="text-center text-xs">
              <div className="text-sm font-semibold">{fmt(w.points)}</div>
              <div
                className="relative my-1 h-36 overflow-hidden rounded-lg border-b-4"
                style={{ background: fdr ? tint(fdr.background, 0.1) : "#22223a", borderColor: fdr?.background ?? "#2a2a3e" }}
              >
                {w.if_starts != null && (
                  <div
                    className="absolute inset-x-[18%] bottom-0 rounded-t border-2 border-b-0 border-dashed border-white/50"
                    style={{ height: `${(w.if_starts / max) * 100}%` }}
                    title={`If he starts: ${fmt(w.if_starts)}`}
                  />
                )}
                <div className="absolute inset-x-[18%] bottom-0 rounded-t bg-accent" style={{ height: `${((w.points ?? 0) / max) * 100}%` }} />
              </div>
              <div className="text-muted">GW{w.gw}</div>
              <div className="mt-1 truncate rounded px-1 py-0.5 font-semibold" style={fdr ?? { background: "#2a2a3e", color: "#9ca3af" }}>
                {w.fixtures.length ? w.fixtures.join(", ") : "Blank"}
              </div>
            </div>
          );
        })}
      </div>
      <div className="mt-3 flex flex-wrap items-baseline gap-x-6 gap-y-1 text-sm">
        <span><b className="text-xl">{fmt(d.run.next3)}</b> <span className="text-muted">next 3</span></span>
        <span><b className="text-xl">{fmt(d.run.next6)}</b> <span className="text-muted">next 6</span></span>
        <span className="text-muted">
          <span className="mr-1 inline-block h-2.5 w-3.5 border-2 border-b-0 border-dashed border-white/60 align-middle" /> if he starts
          <span className="ml-3 mr-1 inline-block h-2.5 w-3.5 bg-accent align-middle" /> expected
        </span>
      </div>
      <Caption>
        <Md text={`Columns are tinted by FFP's fixture difficulty. GW${d.gameweek} is the app's own projection; later weeks are Fantasy Football Pundit's forecast, so these totals are FFP's. The board's **Next 3** (${fmt(d.run.board_next3)}) blends every source and can differ.`} />
      </Caption>
    </>
  );
}

/* ---- E: season against his position -------------------------------------- */

function Season({ d }: { d: PlayerDetail }) {
  const s = d.season;
  if (!s.ok) return <Caption>{s.reason}</Caption>;
  return (
    <div>
      {s.strips.length === 0 && <Caption>Too few players at his position to place him.</Caption>}
      <div className="space-y-3">
        {s.strips.map((st) => (
          <div key={st.key} className="grid grid-cols-[10.5rem_minmax(0,1fr)_4rem] items-center gap-3 text-sm">
            <span className="text-muted">{st.label}</span>
            <div className="relative h-2.5 rounded-full" style={{ background: "linear-gradient(90deg,#3a1d2e,#26264a 50%,#173d2b)" }} title={`Better than ${Math.round(st.pct * 100)}% of ${st.n}; median ${st.median_display}`}>
              <div className="absolute -top-1 h-[18px] w-0.5 bg-white/40" style={{ left: `50%` }} />
              <div className="absolute -top-1 h-[18px] w-[18px] -translate-x-1/2 rounded-full border-[3px] border-panel bg-[#6cabdd]" style={{ left: `${st.pct * 100}%` }} />
            </div>
            <b className="text-right">{st.display}</b>
          </div>
        ))}
      </div>
      <p className="mt-4 text-sm text-muted">
        {[
          s.points != null ? `${s.points} pts` : null, s.starts != null ? `${s.starts} starts` : null,
          s.minutes != null ? `${s.minutes} min` : null, s.goals != null ? `${s.goals} G` : null,
          s.assists != null ? `${s.assists} A` : null, s.clean_sheets != null ? `${s.clean_sheets} CS` : null,
          s.xgi != null ? `xGI ${s.xgi.toFixed(2)}` : null,
        ].filter(Boolean).join(" · ")}
      </p>
      <Caption>
        Against {s.field} with {s.field_min_minutes}+ minutes. The tick is their median; the dot is him, further right is better (for price, dearer).
      </Caption>
    </div>
  );
}

/* ---- F: your leagues ------------------------------------------------------ */

function Leagues({ code }: { code: number }) {
  const q = useQuery({
    queryKey: ["projections", "player", String(code), "leagues"],
    queryFn: () => get<PlayerLeagues>(`/api/projections/player/${code}/leagues`),
  });
  return (
    <QueryState q={q} loading="Checking your leagues…">
      {(l) => {
        const cards: ReactNode[] = [];
        if (l.draft.configured) {
          cards.push(
            <LeagueCard key="draft" label="Draft league">
              {l.draft.ok ? (
                <>
                  <h3 className={`text-lg font-semibold ${l.draft.mine ? "text-accent" : l.draft.status === "a" ? "text-accent" : ""}`}>{l.draft.headline}</h3>
                  {l.draft.in_trade && <div className="text-sm text-warn">In an accepted trade</div>}
                  <Action link={l.draft.link} />
                </>
              ) : <Caption>Could not check: {l.draft.reason}</Caption>}
            </LeagueCard>,
          );
        }
        if (l.classic.configured) {
          const ml = l.classic.ok ? l.classic.mini_league : undefined;
          cards.push(
            <LeagueCard key="classic" label="Classic">
              {l.classic.ok ? (
                <>
                  <h3 className={`text-lg font-semibold ${l.classic.mine ? "text-accent" : ""}`}>{l.classic.headline}</h3>
                  {ml && (ml.ok
                    ? <div className="text-sm text-muted">Owned by {ml.owners} of {ml.of} in {ml.name ?? "your mini-league"}</div>
                    : <div className="text-sm text-muted">Mini-league could not be checked</div>)}
                  {l.classic.stale && <div className="text-xs text-dim">Squads as of the last deadline</div>}
                  <Action link={l.classic.link} />
                </>
              ) : <Caption>Could not check: {l.classic.reason}</Caption>}
            </LeagueCard>,
          );
        }
        if (!cards.length) return <Caption>No leagues are configured. <Link to="/fpl/setup" className="text-accent hover:underline">League setup</Link>.</Caption>;
        return <div className="grid gap-3 sm:grid-cols-2">{cards}</div>;
      }}
    </QueryState>
  );
}

function LeagueCard({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="rounded-lg bg-[#22223a] p-3.5">
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-1">{children}</div>
    </div>
  );
}

function Action({ link }: { link: { to: string; label: string } }) {
  return (
    <Link to={link.to} className="mt-2.5 inline-block rounded-lg border border-rule px-3 py-1.5 text-sm font-semibold hover:border-accent hover:text-accent">
      {link.label} →
    </Link>
  );
}

/* ---- G: track record ------------------------------------------------------ */

function History({ d }: { d: PlayerDetail }) {
  const h = d.history;
  if (!h.ok) return <Caption>{h.reason ?? "No projection history for him yet."}</Caption>;
  const weeks: HistoryWeek[] = h.weeks;
  const max = Math.max(...weeks.map((w) => Math.max(w.points ?? 0, w.proj ?? 0)), 1);
  const s = h.summary;
  return (
    <>
      {s && (
        <p className="mb-3 text-sm">
          Over the {s.n} gameweeks with a snapshot he averaged <b>{s.mean_points.toFixed(2)}</b> against <b>{s.mean_proj.toFixed(2)}</b> projected:{" "}
          {Math.abs(s.bias) < 0.5 ? (
            <span className="text-accent">the app has read him about right.</span>
          ) : s.bias < 0 ? (
            <span className="text-warn">the app has over-rated him by {Math.abs(s.bias).toFixed(1)} a week.</span>
          ) : (
            <span className="text-accent">the app has under-rated him by {s.bias.toFixed(1)} a week.</span>
          )}
        </p>
      )}
      <div className="overflow-x-auto">
        <div className="flex min-w-[520px] items-end gap-1.5">
          {weeks.map((w) => (
            <div key={w.gw} className="flex-1 text-center text-[11px]">
              <div className="h-4 text-muted">{w.points != null ? w.points : ""}</div>
              <div className={`relative h-28 rounded ${w.snapshot ? "bg-[#1f1f35]" : "bg-[repeating-linear-gradient(135deg,#1f1f35_0_4px,#16162a_4px_8px)]"}`}
                title={`GW${w.gw}: ${w.proj != null ? `projected ${w.proj.toFixed(2)}` : "no snapshot"}${w.points != null ? `, scored ${w.points}` : ""}${w.started === false ? " (did not start)" : ""}`}>
                {w.points != null && (
                  <div className={`absolute inset-x-[15%] bottom-0 rounded-t ${w.started === false ? "bg-[#4b5563]" : "bg-accent"}`}
                    style={{ height: `${(Math.max(0, w.points) / max) * 100}%` }} />
                )}
                {w.proj != null && (
                  <div className="absolute inset-x-0 h-[3px] rounded bg-[#fbbf24]" style={{ bottom: `calc(${(w.proj / max) * 100}% - 1px)` }} />
                )}
              </div>
              <div className={`mt-1 ${w.gw === d.gameweek ? "font-bold text-text" : "text-dim"}`}>{w.gw}</div>
            </div>
          ))}
        </div>
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        <span><i className="mr-1 inline-block h-[3px] w-4 bg-[#fbbf24] align-middle" />projected before the deadline</span>
        <span><i className="mr-1 inline-block h-2.5 w-2.5 bg-accent align-middle" />scored, started</span>
        <span><i className="mr-1 inline-block h-2.5 w-2.5 bg-[#4b5563] align-middle" />scored, off the bench or unused</span>
        <span><i className="mr-1 inline-block h-2.5 w-2.5 border border-rule bg-[repeating-linear-gradient(135deg,#3a3a55_0_2px,#16162a_2px_4px)] align-middle" />no snapshot</span>
      </div>
      {h.missing.length > 0 && <Caption>No pre-deadline snapshot for GW{h.missing.join(", ")}; those weeks show what he scored only.</Caption>}
    </>
  );
}

/* ---- H: alternatives ------------------------------------------------------ */

function Alternatives({ d }: { d: PlayerDetail }) {
  const a = d.alternatives;
  if (!a.ok || !a.rows.length) return <Caption>{a.reason ?? "No alternatives."}</Caption>;
  return (
    <>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-muted">
              <th className="px-2 py-1.5 text-left font-medium">Rank</th>
              <th className="px-2 py-1.5 text-left font-medium">Player</th>
              <th className="px-2 py-1.5 text-right font-medium">Price</th>
              <th className="px-2 py-1.5 text-right font-medium">Start</th>
              <th className="px-2 py-1.5 text-right font-medium">This GW</th>
              <th className="px-2 py-1.5 text-right font-medium">Next 3</th>
            </tr>
          </thead>
          <tbody>
            {a.rows.map((r) => (
              <tr key={r.code} className={`border-t border-rule ${r.me ? "bg-[#6cabdd]/10 font-semibold text-[#9fd0f2]" : ""}`}>
                <td className="px-2 py-1.5 text-muted">#{r.rank}</td>
                <td className="px-2 py-1.5">
                  {r.me ? r.name : <Link to={`/projections/player/${r.code}`} className="hover:text-accent hover:underline">{r.name}</Link>}
                  <span className="ml-1.5 text-xs text-muted">{r.team}</span>
                </td>
                <td className="px-2 py-1.5 text-right">{r.price != null ? `£${r.price.toFixed(1)}m` : "—"}</td>
                <td className="px-2 py-1.5 text-right">{pct(r.start_pct)}</td>
                <td className="px-2 py-1.5 text-right">{fmt(r.proj)}</td>
                <td className="px-2 py-1.5 text-right">{fmt(r.next3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Caption>
        {`The best of the ${a.of} ${(POS_NAMES[a.pos ?? ""] ?? "player").toLowerCase()}s within £${(a.band ?? 0).toFixed(1)}m of his £${(a.price ?? 0).toFixed(1)}m, by the board's Next 3.`}
      </Caption>
    </>
  );
}
