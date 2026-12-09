/**
 * Season Wrapped -- the Draft league's end-of-season recap (League) and each
 * team's own (My Team). One archive-shaped payload per season, whether it is
 * read back from the archive or built live after GW38, so both render here
 * the same way. From draft/wrapped_service, which the legacy pages use too.
 * "Save as PDF" is the browser's print dialog; the sidebar hides in print.
 */
import { useEffect, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { get } from "../../lib/api";
import { Caption, Notice, QueryState, Segmented } from "../../components/ui";
import { BenchView, SeasonHighlights, Stat, type Bench, type Highlights } from "../../components/team";
import StyledTable, { pyFormats, type TableOptions } from "../../components/StyledTable";
import Chart from "../../components/Chart";

const GOLD = "#FFD700", GREEN = "#00ff87", RED = "#FF4B4B", PURPLE = "#9d4edd", BLUE = "#00b4d8";
const CURRENT = "Current Season";
/** A titled table; formats are the legacy "{:.1f}" specs. */
function Tbl({ title, table, opts = {} }: { title: string; table: { columns: string[]; rows: never }; opts?: TableOptions & { formats?: Record<string, string> } }) {
  const { formats, ...rest } = opts;
  return (
    <div className="space-y-1">
      <div className="text-sm font-semibold text-muted">{title}</div>
      <StyledTable table={table} opts={{ ...rest, ...(formats ? { format: pyFormats(formats) } : {}) }} />
    </div>
  );
}
const tbl = (rows: Record<string, unknown>[], columns?: string[]) => ({ columns: columns ?? Object.keys(rows[0] ?? {}), rows: rows as never });

// --------------------------------------------------------------- shared bits
function Part({ icon, title, sub, children }: { icon: string; title: string; sub?: string; children: ReactNode }) {
  return (
    <section className="space-y-3 break-inside-avoid-page">
      <div className="border-b-2 border-[#7B2FBE] pb-1.5">
        <h2 className="text-2xl font-bold text-[#b388ff]">{icon} {title}</h2>
        {sub && <div className="text-sm text-muted">{sub}</div>}
      </div>
      {children}
    </section>
  );
}

function Award({ icon, title, team, detail, accent = PURPLE }: { icon: string; title: string; team: string; detail?: ReactNode; accent?: string }) {
  return (
    <div className="flex h-full flex-col items-center rounded-xl border bg-panel-2 p-4 text-center" style={{ borderColor: accent }}>
      <div className="text-3xl">{icon}</div>
      <div className="mt-1 text-[11px] font-semibold uppercase tracking-widest text-muted">{title}</div>
      <div className="mt-1 text-lg font-bold" style={{ color: accent }}>{team}</div>
      {detail && <div className="mt-1 text-xs text-muted">{detail}</div>}
    </div>
  );
}

function SeasonPicker({ seasons, value, onChange, current }: { seasons: string[]; value: string; onChange: (s: string) => void; current?: string | null }) {
  const opts = [...seasons, CURRENT];
  if (opts.length < 2) return null;
  return (
    <label className="flex items-center gap-2 text-sm text-muted">Season
      <select value={value} onChange={(e) => onChange(e.target.value)} className="rounded border border-border bg-panel-2 px-2 py-1 text-text">
        {opts.map((s) => <option key={s} value={s}>{s === CURRENT && current ? `${current} (current)` : s}</option>)}
      </select>
    </label>
  );
}

function Unavailable({ reason, what, archived = 0 }: { reason: string; what: string; archived?: number }) {
  if (reason === "no_league") return <Notice kind="info" text="Set your Draft league on League Setup first." />;
  if (reason === "no_gameweeks") return <Notice kind="info" text="No gameweek data available yet." />;
  return <Notice kind="info" text={`🏁 **${what} isn't available yet.** It's an end-of-season recap, so it unlocks once the final gameweek is over.${archived ? " Past seasons you've archived are in the Season menu." : " Each completed season is archived here automatically the first time you open it."}`} />;
}

// ===================================================================== League
interface Standing { rank: number; team: string; w: number; d: number; l: number; league_pts?: number; pts_for?: number; pts_against?: number; pts_diff?: number }
interface StarPlayer { name: string; club: string; total_points: number; owned_by?: string | null }
interface StarAward extends Omit<StarPlayer, "total_points"> { stat_value: number; stat_label: string }
interface Pick { player: string; team: string; round: number; pick: number; grade: string; pts: number; delta?: number }
interface LeagueWrapped {
  current: string | null; archived_seasons: string[]; available: boolean; reason?: string; archived?: boolean; season?: string;
  standings: Standing[];
  top_players: { awards?: Record<string, StarAward>; by_position?: Record<string, StarPlayer[]> };
  league_awards: { icon: string; title: string; team: string; detail: string; accent?: string }[];
  gw_highlights: Record<string, Record<string, string | number>>;
  h2h_matrix: { teams: string[]; cells: Record<string, Record<string, string>> };
  draft_board: { steals?: Pick[]; busts?: Pick[]; team_grades?: Record<string, Record<string, number>> };
  transfer_window: { per_team?: Record<string, number>; best_transfer?: Record<string, string | number>; worst_transfer?: Record<string, string | number>;
    most_in?: [string, number][]; most_out?: [string, number][] };
  lineup_management: Record<string, string | number>[];
  journey: { Team: string; Gameweek: number; Total_Points: number; League_Position: number }[];
}

const leaguePts = (s: Standing) => s.league_pts ?? s.w * 3 + s.d;

function Champion({ standings }: { standings: Standing[] }) {
  if (!standings.length) return <Caption>No standings data available.</Caption>;
  const s = [...standings].sort((a, b) => a.rank - b.rank);
  const [win, ru, last] = [s[0]!, s[1], s.length >= 3 ? s[s.length - 1] : undefined];
  const hasPts = s.some((r) => r.pts_for != null);
  const rows = s.map((r) => ({ Rank: r.rank, Team: r.team, W: r.w, D: r.d, L: r.l, "League Pts": leaguePts(r),
    ...(hasPts ? { "Pts For": r.pts_for ?? 0, "Pts Against": r.pts_against ?? 0, "Pts Diff": r.pts_diff ?? (r.pts_for ?? 0) - (r.pts_against ?? 0) } : {}) }));
  return (
    <div className="space-y-3">
      <div className="rounded-2xl border-2 bg-gradient-to-br from-[#1a1a2e] via-[#2d1b69] to-[#1a1a2e] p-8 text-center" style={{ borderColor: GOLD }}>
        <div className="text-5xl">🏆</div>
        <div className="mt-1 text-4xl font-extrabold" style={{ color: GOLD }}>{win.team}</div>
        <div className="text-lg text-text">League Champion</div>
        <div className="mt-2 text-muted">{win.w}W – {win.d}D – {win.l}L · {leaguePts(win)} league pts{win.pts_for != null && ` · ${win.pts_for.toLocaleString()} FPL pts`}</div>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        {ru && <Award icon="🥈" title="Runner-up" team={ru.team} detail={`${ru.w}W – ${ru.d}D – ${ru.l}L · ${leaguePts(ru)} league pts`} />}
        {last && <Award icon="📍" title="Last place" team={last.team} detail={`${last.w}W – ${last.d}D – ${last.l}L · ${leaguePts(last)} league pts`} accent={RED} />}
      </div>
      <Tbl title="Final League Standings" table={tbl(rows)} opts={{ positive: ["League Pts", "Pts For", "Pts Diff"], negative: ["Pts Against"], sortable: false }} />
      {!hasPts && <Caption>Points for and against weren't kept for this archived season.</Caption>}
    </div>
  );
}

function Journey({ rows }: { rows: LeagueWrapped["journey"] }) {
  if (!rows.length) return <Notice kind="info" text="📈 Per-gameweek chart data isn't kept for archived seasons, only the end-of-season recap." />;
  const teams = [...new Set(rows.map((r) => r.Team))];
  const series = (y: "Total_Points" | "League_Position") => teams.map((t) => {
    const tr = rows.filter((r) => r.Team === t).sort((a, b) => a.Gameweek - b.Gameweek);
    return { type: "scatter" as const, mode: "lines" as const, name: t, x: tr.map((r) => r.Gameweek), y: tr.map((r) => r[y]),
      hovertemplate: `${t} · GW%{x}: ${y === "Total_Points" ? "%{y} pts" : "#%{y}"}<extra></extra>` };
  });
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Chart height={380} data={series("Total_Points")} layout={{ title: { text: "Cumulative Points Race" }, xaxis: { title: { text: "Gameweek" } }, yaxis: { title: { text: "Total FPL Points" } } }} />
      <Chart height={380} data={series("League_Position")} layout={{ title: { text: "League Position by Gameweek" }, xaxis: { title: { text: "Gameweek" } }, yaxis: { title: { text: "Position" }, autorange: "reversed", dtick: 1 } }} />
    </div>
  );
}

const STAR_AWARDS: [string, string, string, string][] = [
  ["points_leader", "🏅", "Points Champion", GOLD], ["golden_boot", "⚽", "Golden Boot", GREEN], ["assist_king", "🅰️", "Assist King", BLUE],
  ["golden_glove", "🧤", "Golden Glove", PURPLE], ["bonus_king", "⭐", "Bonus King", "#f8961e"],
];
const POS_ICON: Record<string, string> = { GK: "🧤", DEF: "🛡️", MID: "⚡", FWD: "⚽" };
const PLACE_COLOUR = [GOLD, "#C0C0C0", "#CD7F32"];

function Owner({ by }: { by?: string | null }) {
  return by ? <span className="text-accent">✓ {by}</span> : <span className="text-dim">Unclaimed</span>;
}

function TopPlayers({ d }: { d: LeagueWrapped["top_players"] }) {
  const awards = d.awards ?? {}, pos = d.by_position ?? {};
  if (!Object.keys(awards).length && !Object.keys(pos).length) return <Caption>No player data available.</Caption>;
  return (
    <div className="space-y-4">
      <Caption>FPL-wide award winners this season, and who in your league owned them.</Caption>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        {STAR_AWARDS.filter(([k]) => awards[k]).map(([k, icon, title, accent]) => {
          const a = awards[k]!;
          return <Award key={k} icon={icon} title={title} team={a.name} accent={accent} detail={<>{a.stat_value} {a.stat_label} · {a.club}<br /><Owner by={a.owned_by} /></>} />;
        })}
      </div>
      <div className="grid gap-3 lg:grid-cols-4">
        {["GK", "DEF", "MID", "FWD"].map((p) => (
          <div key={p} className="space-y-1.5">
            <div className="text-center text-sm font-bold uppercase tracking-wide text-muted">{POS_ICON[p]} {p}</div>
            {(pos[p] ?? []).map((pl, i) => (
              <div key={pl.name + i} className="rounded-lg border border-rule bg-panel-2 px-3 py-2">
                <div className="flex gap-2">
                  <span className="w-7 text-xs font-bold" style={{ color: PLACE_COLOUR[i] ?? "#888" }}>{["1st", "2nd", "3rd"][i] ?? `${i + 1}th`}</span>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-semibold">{pl.name}</div>
                    <div className="text-xs text-muted">{pl.club} · <b style={{ color: PLACE_COLOUR[i] ?? "#9ca3af" }}>{pl.total_points} pts</b></div>
                    <div className="text-[11px]"><Owner by={pl.owned_by} /></div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

function Highlights4({ h }: { h: LeagueWrapped["gw_highlights"] }) {
  const { highest_gw: hi, lowest_gw: lo, biggest_blowout: bo, biggest_rank_swing: sw } = h;
  if (!hi && !lo && !bo && !sw) return <Caption>Not enough data for gameweek highlights.</Caption>;
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      {hi && <Award icon="🔥" title="Highest GW score" team={`${hi.score} pts`} detail={`${hi.team} — GW${hi.gw}`} accent={GREEN} />}
      {lo && <Award icon="🥶" title="Lowest GW score" team={`${lo.score} pts`} detail={`${lo.team} — GW${lo.gw}`} accent={RED} />}
      {bo && <Award icon="💥" title="Biggest blowout" team={`${bo.score1} – ${bo.score2}`} detail={`${bo.winner} beat ${bo.loser} by ${bo.margin} pts (GW${bo.gw})`} accent={BLUE} />}
      {sw && <Award icon={String(sw.direction ?? "📊")} title="Biggest rank swing" team={`${sw.swing} places`} detail={`${sw.team} — #${sw.from_rank} → #${sw.to_rank} in GW${sw.gw}`} />}
    </div>
  );
}

const parseRecord = (c?: string): [number, number, number] | null => {
  if (!c || c === "-") return null;
  const p = c.split("-").map(Number);
  return p.length === 3 && p.every((n) => !Number.isNaN(n)) ? [p[0]!, p[1]!, p[2]!] : null;
};

function H2H({ m }: { m: LeagueWrapped["h2h_matrix"] }) {
  const { teams, cells } = m;
  if (!teams?.length) return <Caption>No head-to-head data available.</Caption>;
  const colour = (c?: string) => {
    const r = parseRecord(c);
    if (!r) return "bg-panel text-dim";
    return r[0] > r[2] ? "bg-[#00a855]/20 text-[#34d399] font-bold" : r[0] < r[2] ? "bg-[#FF4B4B]/15 text-[#f87171]" : "bg-[#FFD700]/10 text-[#fcd34d]";
  };
  // The most one-sided and most even pairs, picked as the legacy page does.
  let lop = { margin: -1, t1: "", t2: "", rec: "" }, even = { margin: Infinity, t1: "", t2: "", rec: "" };
  teams.forEach((t1, i) => teams.slice(i + 1).forEach((t2) => {
    const r = parseRecord(cells[t1]?.[t2]);
    if (!r || r[0] + r[1] + r[2] === 0) return;
    const [w, d, l] = r, margin = Math.abs(w - l);
    if (margin > lop.margin) lop = { margin, t1: w >= l ? t1 : t2, t2: w >= l ? t2 : t1, rec: `${Math.max(w, l)}-${d}-${Math.min(w, l)}` };
    if (margin < even.margin) even = { margin, t1, t2, rec: `${w}-${d}-${l}` };
  }));
  return (
    <div className="space-y-3">
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full border-collapse text-sm">
          <thead><tr className="bg-gradient-to-br from-[#37003c] to-[#5a0060] text-accent">
            <th className="px-3 py-2 text-left">Team</th>
            {teams.map((t) => <th key={t} className="max-w-[90px] truncate px-2 py-2 text-xs" title={t}>{t.slice(0, 12)}</th>)}
          </tr></thead>
          <tbody>{teams.map((t) => (
            <tr key={t} className="odd:bg-white/[0.02]">
              <td className="whitespace-nowrap border border-rule px-3 py-2 font-bold">{t}</td>
              {teams.map((o) => <td key={o} className={`border border-rule px-2 py-2 text-center ${colour(cells[t]?.[o])}`}>{cells[t]?.[o] ?? "-"}</td>)}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <Caption>Each row's W-D-L against the column. Green is a winning record, red a losing one, gold level.</Caption>
      <div className="grid gap-3 sm:grid-cols-2">
        {lop.t1 && <Award icon="⚔️" title="Most one-sided rivalry" team={`${lop.t1} vs ${lop.t2}`} detail={lop.rec} accent={RED} />}
        {even.t1 && <Award icon="🤝" title="Most evenly matched" team={`${even.t1} vs ${even.t2}`} detail={even.rec} accent={BLUE} />}
      </div>
    </div>
  );
}

function PickCard({ p, accent }: { p: Pick; accent: string }) {
  return (
    <div className="flex items-center justify-between rounded-lg border bg-panel-2 px-3 py-2" style={{ borderColor: accent }}>
      <div><div className="font-bold" style={{ color: accent }}>{p.player}</div><div className="text-xs text-muted">{p.team} · Rd {p.round} Pick {p.pick}</div></div>
      <div className="text-right"><div className="font-bold" style={{ color: accent }}>{p.grade}</div>
        <div className="text-xs text-muted">{p.pts} pts{p.delta != null && ` · Δ${p.delta >= 0 ? "+" : ""}${Math.round(p.delta)}`}</div></div>
    </div>
  );
}

function DraftBoard({ d }: { d: LeagueWrapped["draft_board"] }) {
  if (!d.steals && !d.busts) return <Caption>No draft data available.</Caption>;
  const grades = Object.entries(d.team_grades ?? {}).map(([team, g]) => ({ Team: team, "Steals 🔥": g["Steal 🔥"] ?? 0, "Value ✅": g["Value ✅"] ?? 0,
    "Fair ⚖️": g["Fair ⚖️"] ?? 0, "Miss 📉": g["Miss 📉"] ?? 0, "Busts 💀": g["Bust 💀"] ?? 0 })).sort((a, b) => b["Steals 🔥"] - a["Steals 🔥"]);
  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-2"><div className="font-bold text-accent">🔥 Top 5 steals</div>{(d.steals ?? []).map((p, i) => <PickCard key={i} p={p} accent={GREEN} />)}{!d.steals?.length && <Caption>No steals found.</Caption>}</div>
        <div className="space-y-2"><div className="font-bold text-[#f87171]">💀 Top 5 busts</div>{(d.busts ?? []).map((p, i) => <PickCard key={i} p={p} accent={RED} />)}{!d.busts?.length && <Caption>No busts found.</Caption>}</div>
      </div>
      {grades.length > 0 && <Tbl title="Draft grades by team" table={tbl(grades)} opts={{ positive: ["Steals 🔥", "Value ✅"], negative: ["Busts 💀", "Miss 📉"], sortable: false }} />}
    </div>
  );
}

function CountList({ title, rows, colour, label }: { title: string; rows: [string, number][]; colour: string; label: string }) {
  if (!rows.length) return null;
  return (
    <div className="overflow-hidden rounded-lg border border-border">
      <div className="flex justify-between bg-gradient-to-br from-[#37003c] to-[#5a0060] px-3 py-2 text-xs font-semibold uppercase text-accent"><span>{title}</span><span>{label}</span></div>
      {rows.map(([n, c], i) => <div key={n} className="flex items-center justify-between border-t border-rule px-3 py-1.5 text-sm odd:bg-white/[0.02]"><span>{i + 1}. {n}</span>
        <span className="rounded-full px-2.5 text-xs font-bold text-black" style={{ background: colour }}>{c}</span></div>)}
    </div>
  );
}

function TransferWindow({ t }: { t: LeagueWrapped["transfer_window"] }) {
  const per = Object.entries(t.per_team ?? {}).sort((a, b) => b[1] - a[1]);
  if (!per.length && !t.best_transfer) return <Caption>No transfer data available.</Caption>;
  const b = t.best_transfer, w = t.worst_transfer;
  return (
    <div className="space-y-4">
      {per.length > 0 && <Chart height={340} modebar={false} data={[{ type: "bar", x: per.map((p) => p[0]), y: per.map((p) => p[1]), text: per.map((p) => String(p[1])), textposition: "outside", marker: { color: PURPLE },
        hovertemplate: "%{x}: %{y} transfers<extra></extra>" }]} layout={{ title: { text: "Transfer Activity by Team" }, xaxis: { tickangle: -35 }, yaxis: { title: { text: "Transfers" }, range: [0, Math.max(...per.map((p) => p[1])) * 1.25] }, margin: { b: 110 } }} />}
      <div className="grid gap-3 lg:grid-cols-2">
        {b && <div className="rounded-xl border bg-panel-2 p-4" style={{ borderColor: GREEN }}><div className="font-bold text-accent">✅ Best transfer in</div>
          <div className="text-lg font-bold">{b.player_in} picked up for {b.player_out}</div>
          <div className="text-xs text-muted">{b.team}{b.gw != null && ` · GW${b.gw}`} · +{b.net} net pts{b.pts_in != null && ` (${b.pts_in} in vs ${b.pts_out} out)`}</div></div>}
        {w && <div className="rounded-xl border bg-panel-2 p-4" style={{ borderColor: RED }}><div className="font-bold text-[#f87171]">❌ Costliest drop</div>
          <div className="text-lg font-bold">{w.player_out} dropped for {w.player_in}</div>
          <div className="text-xs text-muted">{w.team}{w.gw != null && ` · GW${w.gw}`} · {w.player_out} went on to score {w.pts_out_after} pts</div></div>}
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        <CountList title="Most picked up" rows={t.most_in ?? []} colour={GREEN} label="Times in" />
        <CountList title="Most dropped" rows={t.most_out ?? []} colour={RED} label="Times out" />
      </div>
    </div>
  );
}

function LineupMgmt({ rows }: { rows: LeagueWrapped["lineup_management"] }) {
  if (!rows.length) return <Caption>No bench data available.</Caption>;
  const has = (c: string) => c in rows[0]!;
  const totals = rows.map((r) => ({ Team: r.Team, "Pts Scored": r["Pts Scored"], "Pts Possible": r["Pts Possible"], "Total Pts Lost": r["Total Pts Lost"],
    ...(has("Pts Scored") && has("Pts Possible") ? { "Efficiency %": Math.round(1000 * Number(r["Pts Scored"]) / Math.max(1, Number(r["Pts Possible"]))) / 10 } : {}) }))
    .sort((a, b) => Number(b["Pts Scored"]) - Number(a["Pts Scored"]));
  const detailCols = ["Team", "Avg Lost/GW", "Selection %", "Bench Mgmt Score", "Avg Bench/GW", "Worst GW"].filter(has);
  const detail = rows.map((r) => Object.fromEntries(detailCols.map((c) => [c, r[c]])));
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Tbl title="Points scored vs. optimal (season)" table={tbl(totals)} opts={{ positive: ["Pts Scored", "Efficiency %"], negative: ["Total Pts Lost"], formats: { "Efficiency %": "{:.1f}%" } }} />
      <Tbl title="Lineup management detail" table={tbl(detail, detailCols)} opts={{ positive: ["Bench Mgmt Score", "Selection %"], negative: ["Avg Lost/GW"], formats: { "Avg Lost/GW": "{:.1f}", "Selection %": "{:.1f}%", "Bench Mgmt Score": "{:.1f}", "Avg Bench/GW": "{:.1f}" } }} />
    </div>
  );
}

function LeagueTab() {
  const [season, setSeason] = useState<string | null>(null);
  const q = useQuery({ queryKey: ["wrapped", "league", season], queryFn: () => get<LeagueWrapped>(`/api/wrapped/league${season && season !== CURRENT ? `?season=${encodeURIComponent(season)}` : ""}`) });
  // Mid-season the live recap is locked: open on the latest archived season instead.
  const d0 = q.data;
  useEffect(() => {
    if (season === null && d0 && !d0.available && d0.archived_seasons.length) setSeason(d0.archived_seasons[d0.archived_seasons.length - 1]!);
  }, [season, d0]);
  return (
    <QueryState q={q} loading="Building League Wrapped… (the first visit after the season ends takes a while)">{(d) => {
      const chosen = season ?? CURRENT;
      return (
        <div className="space-y-8">
          <div className="flex flex-wrap items-center justify-between gap-3 print:hidden">
            <SeasonPicker seasons={d.archived_seasons} value={chosen} onChange={setSeason} current={d.current} />
            {d.available && <button onClick={() => window.print()} className="rounded-md border border-border px-3 py-1.5 text-sm hover:text-text">🖨️ Print / save as PDF</button>}
          </div>
          {!d.available ? <Unavailable reason={d.reason ?? "in_progress"} what="League Wrapped" archived={d.archived_seasons.length} /> : (
            <>
              <div className="text-muted">The complete {d.season} Draft season, league-wide.{d.archived && " (archived)"}</div>
              <Part icon="🏆" title="League Champion" sub={`The ${d.season} final standings`}><Champion standings={d.standings} /></Part>
              <Part icon="📈" title="Season Journey" sub="The points race and league position over the season"><Journey rows={d.journey} /></Part>
              <Part icon="🌟" title="Season's Top Players" sub={`The FPL stars of ${d.season}, and who in your league owned them`}><TopPlayers d={d.top_players} /></Part>
              <Part icon="🎖️" title="League Awards" sub="The best (and worst) of the season">
                {d.league_awards.length ? <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">{d.league_awards.map((a, i) => <Award key={i} {...a} accent={a.accent ?? PURPLE} />)}</div> : <Caption>No league awards data available.</Caption>}
              </Part>
              <Part icon="⚡" title="Gameweek Highlights" sub="The most memorable moments"><Highlights4 h={d.gw_highlights} /></Part>
              <Part icon="⚔️" title="Head-to-Head Records" sub="Every matchup's W-D-L"><H2H m={d.h2h_matrix} /></Part>
              <Part icon="🃏" title="Draft Board Retrospective" sub="League-wide draft steals and busts"><DraftBoard d={d.draft_board} /></Part>
              <Part icon="🔀" title="Transfer Window" sub="Who was most active, and who won the waiver game"><TransferWindow t={d.transfer_window} /></Part>
              <Part icon="🧩" title="Lineup Management" sub="Bench points missed: who managed their squad best?"><LineupMgmt rows={d.lineup_management} /></Part>
            </>
          )}
        </div>
      );
    }}</QueryState>
  );
}

// ======================================================================= Team
interface Overview { team: string; num_teams: number; final_rank: number | string; total_pts: number; avg_pts: number; wdl: string; seasons_played: number;
  team_history: { gw: number; gw_points: number; total_points: number; league_position: number }[];
  best_gw: { gw: number; points: number } | null; worst_gw: { gw: number; points: number } | null; best_rank: number; worst_rank: number;
  total_transfers: number; perfect_gws: number; pts_lost_total: number; worst_lineup_gw: { gw: number; points_lost: number } | null }
interface Tx { gw?: number; player_in: string; player_out: string; pts_in: number; pts_out: number; net: number; pts_in_5gw?: number; pts_out_5gw?: number; net_5gw?: number }
interface MyPick { round: number; pick: number; overall_pick?: number; player: string; pts: number; avg_round_pts?: number; delta: number; grade: string }
interface TeamWrapped {
  archived_seasons: string[]; available: boolean; reason?: string; archived?: boolean; season?: string | null; teams?: string[]; team?: string;
  overview: Overview; max_gw: number; formation_counts: Record<string, number>; transfers: Tx[];
  draft_data: { my_picks: MyPick[]; retention_count: number; retention_total: number } | null;
  superlatives: Record<string, { team: string; value: string | number }> | null;
  draft_history: { season: string; total_points: number; rank: number; wins: number; draws: number; losses: number }[];
  highlights: Highlights | null; bench: Bench | null;
}

function TeamOverview({ o }: { o: Overview }) {
  const h = o.team_history ?? [];
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 rounded-2xl border border-[#7B2FBE] bg-gradient-to-br from-[#1a1a2e] via-[#2d1b69] to-[#1a1a2e] p-6 text-center sm:grid-cols-4">
        <div><div className="text-4xl font-extrabold" style={{ color: GOLD }}>#{o.final_rank}<span className="text-lg text-muted"> / {o.num_teams}</span></div><div className="text-xs uppercase text-muted">Final rank</div></div>
        <div><div className="text-4xl font-extrabold text-accent">{o.total_pts.toLocaleString()}</div><div className="text-xs uppercase text-muted">Total points</div></div>
        <div><div className="text-4xl font-extrabold text-[#b388ff]">{o.avg_pts}</div><div className="text-xs uppercase text-muted">Avg pts / GW</div></div>
        <div><div className="text-4xl font-extrabold">{o.wdl}</div><div className="text-xs uppercase text-muted">Record · {o.seasons_played} season{o.seasons_played === 1 ? "" : "s"} of Draft</div></div>
      </div>
      {h.length > 0 && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Chart height={320} modebar={false} data={[{ type: "bar", x: h.map((r) => r.gw), y: h.map((r) => r.gw_points), marker: { color: PURPLE }, hovertemplate: "GW %{x}: %{y} pts<extra></extra>" }]}
            layout={{ title: { text: "Your Season Journey" }, xaxis: { title: { text: "Gameweek" } }, yaxis: { title: { text: "Points" } } }} />
          <Chart height={320} modebar={false} data={[{ type: "scatter", mode: "lines+markers", x: h.map((r) => r.gw), y: h.map((r) => r.league_position), line: { color: GREEN }, hovertemplate: "GW %{x}: #%{y}<extra></extra>" }]}
            layout={{ title: { text: "Your League Position Over the Season" }, xaxis: { title: { text: "Gameweek" } }, yaxis: { title: { text: "League Position" }, autorange: "reversed", dtick: 1 } }} />
        </div>
      )}
      <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
        <Stat label="Best GW" value={o.best_gw ? `${o.best_gw.points} pts` : "—"} sub={o.best_gw ? `GW${o.best_gw.gw}` : undefined} />
        <Stat label="Worst GW" value={o.worst_gw ? `${o.worst_gw.points} pts` : "—"} sub={o.worst_gw ? `GW${o.worst_gw.gw}` : undefined} colour="#f87171" />
        <Stat label="Best league rank" value={o.best_rank ? `#${o.best_rank}` : "—"} />
        <Stat label="Worst league rank" value={o.worst_rank ? `#${o.worst_rank}` : "—"} colour="#f87171" />
        <Stat label="Transfers" value={o.total_transfers} colour={PURPLE} />
        <Stat label="Perfect GWs" value={o.perfect_gws} sub="Optimal lineup set" />
        <Stat label="Points lost to bench" value={o.pts_lost_total} colour="#f87171" />
        <Stat label="Worst lineup GW" value={o.worst_lineup_gw ? `${o.worst_lineup_gw.points_lost} pts` : "—"} sub={o.worst_lineup_gw ? `GW${o.worst_lineup_gw.gw}` : undefined} colour="#f87171" />
      </div>
    </div>
  );
}

function Formations({ counts, maxGw }: { counts: Record<string, number>; maxGw: number }) {
  const rows = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  if (!rows.length) return <Caption>Formation data not available.</Caption>;
  return <Tbl title="Formations used" table={tbl(rows.map(([f, n]) => ({ Formation: f, GWs: n, Share: Math.round(1000 * n / Math.max(1, maxGw)) / 10 })))} opts={{ positive: ["GWs"], formats: { Share: "{:.1f}%" }, sortable: false }} />;
}

function TeamTransfers({ tx }: { tx: Tx[] }) {
  if (!tx.length) return <Caption>No transfers made this season.</Caption>;
  const best = [...tx].sort((a, b) => b.net - a.net)[0]!;
  const worst = tx.some((t) => t.pts_out_5gw != null) ? [...tx].sort((a, b) => (b.pts_out_5gw ?? 0) - (a.pts_out_5gw ?? 0))[0]! : null;
  const rows = tx.map((t) => ({ GW: t.gw ?? null, "Player In": t.player_in, "Player Out": t.player_out, "In (Season)": t.pts_in, "Out (Season)": t.pts_out, "Net (Season)": t.net,
    ...(t.net_5gw != null ? { "In (5 GW)": t.pts_in_5gw, "Out (5 GW)": t.pts_out_5gw, "Net (5 GW)": t.net_5gw } : {}) }));
  return (
    <div className="space-y-3">
      <div className="grid gap-3 lg:grid-cols-2">
        <Award icon="✅" title="Best transfer in" team={best.player_in} detail={`+${best.pts_in} pts rest of season (net ${best.net >= 0 ? "+" : ""}${best.net})`} accent={GREEN} />
        {worst && <Award icon="❌" title="Worst transfer out (5 GW)" team={worst.player_out} detail={`${worst.pts_out_5gw} pts in the 5 GWs after you dropped them`} accent={RED} />}
      </div>
      <Caption>Best in is the highest net (points in minus points out, rest of season). Worst out is the most points in the five gameweeks after the drop, capped so early and late drops compare fairly.</Caption>
      <Tbl title="All transfers this season" table={tbl(rows)} opts={{ positive: ["Net (Season)", "Net (5 GW)"], maxHeight: 420 }} />
    </div>
  );
}

function DraftRetro({ d }: { d: TeamWrapped["draft_data"] }) {
  if (!d || !d.my_picks?.length) return <Caption>Draft analysis data not available.</Caption>;
  const picks = d.my_picks;
  const avg = picks.reduce((s, p) => s + p.delta, 0) / picks.length;
  const top = [...picks].sort((a, b) => b.delta - a.delta);
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Retention rate" value={`${d.retention_count}/${d.retention_total}`} sub="Original picks still on your roster" />
        <Stat label="Avg pick delta" value={`${avg >= 0 ? "+" : ""}${avg.toFixed(1)} pts`} sub="vs. league average for the round" colour={avg >= 0 ? GREEN : "#f87171"} />
        <Stat label="Best pick" value={top[0]!.player} sub={`${top[0]!.pts} pts (${top[0]!.delta >= 0 ? "+" : ""}${Math.round(top[0]!.delta)} vs avg)`} />
        <Stat label="Worst pick" value={top[top.length - 1]!.player} sub={`${top[top.length - 1]!.pts} pts (${Math.round(top[top.length - 1]!.delta)} vs avg)`} colour="#f87171" />
      </div>
      <Tbl title="Full draft board" table={tbl(picks.map((p) => ({ Round: p.round, "Pick in Round": p.pick, "Overall Pick": p.overall_pick ?? null, Player: p.player, "Season Pts": p.pts,
        "Avg for Round": p.avg_round_pts ?? null, Delta: p.delta, Grade: p.grade })))} opts={{ positive: ["Delta"], formats: { Delta: "{:+.0f}", "Avg for Round": "{:.0f}" } }} />
    </div>
  );
}

const SUPERLATIVES: [string, string, string, string][] = [["most_active", "🔄", "Most Active Manager", PURPLE], ["best_mgr", "🧠", "Best Lineup Manager", GREEN],
  ["best_drafter", "🎯", "Best Drafter", GOLD], ["luckiest", "🍀", "Luckiest Manager", BLUE], ["unluckiest", "😤", "Most Unlucky Manager", RED]];

function TeamTab() {
  const [season, setSeason] = useState<string | null>(null);
  const [team, setTeam] = useState<string | null>(null);
  const params = new URLSearchParams();
  if (season && season !== CURRENT) params.set("season", season);
  if (team) params.set("team", team);
  const q = useQuery({ queryKey: ["wrapped", "team", season, team], queryFn: () => get<TeamWrapped>(`/api/wrapped/team?${params}`) });
  return (
    <QueryState q={q} loading="Building your Season Wrapped…">{(d) => (
      <div className="space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-3 print:hidden">
          <div className="flex flex-wrap gap-4">
            <SeasonPicker seasons={d.archived_seasons} value={season ?? CURRENT} onChange={(s) => { setSeason(s); setTeam(null); }} />
            {d.teams && d.teams.length > 1 && (
              <label className="flex items-center gap-2 text-sm text-muted">Team
                <select value={d.team} onChange={(e) => setTeam(e.target.value)} className="rounded border border-border bg-panel-2 px-2 py-1 text-text">
                  {d.teams.map((t) => <option key={t}>{t}</option>)}
                </select></label>
            )}
          </div>
          {d.available && <button onClick={() => window.print()} className="rounded-md border border-border px-3 py-1.5 text-sm hover:text-text">🖨️ Print / save as PDF</button>}
        </div>
        {!d.available ? <Unavailable reason={d.reason ?? "in_progress"} what="Season Wrapped" archived={d.archived_seasons.length} /> : (
          <>
            <div className="text-muted">{d.team}'s {d.season} Draft season in review.{d.archived && " (archived)"}</div>
            <Part icon="📊" title="The Season Overview" sub="How did the season play out?"><TeamOverview o={d.overview} /></Part>
            <Part icon="⚽" title="Your Squad" sub="The players who defined your season"><SeasonHighlights h={d.highlights} /></Part>
            <Part icon="🧠" title="Your Decisions" sub="How well did you manage the team each week?">
              <Formations counts={d.formation_counts ?? {}} maxGw={d.max_gw} />
              <BenchView b={d.bench} />
            </Part>
            <Part icon="🔄" title="Transfer Window" sub="How your waiver moves shaped the season"><TeamTransfers tx={d.transfers ?? []} /></Part>
            <Part icon="🧬" title="Draft Retrospective" sub="How did your pre-season draft hold up?"><DraftRetro d={d.draft_data} /></Part>
            <Part icon="📅" title="Looking Back" sub="This season against your previous ones">
              {d.archived ? <Caption>Cross-season comparison is shown on the current season only.</Caption>
                : d.draft_history.length ? <Tbl title="Your Draft seasons" table={tbl(d.draft_history.map((h) => ({ Season: h.season, Rank: h.rank, Points: h.total_points, W: h.wins, D: h.draws, L: h.losses })))} opts={{ positive: ["Points"], negative: ["Rank"], sortable: false }} />
                  : <Caption>No other seasons found for this team name. Add past seasons on League Setup.</Caption>}
            </Part>
            <Part icon="🏆" title="League Awards" sub="Who stood out across the whole league">
              {d.superlatives && Object.keys(d.superlatives).length ? (
                <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">{SUPERLATIVES.filter(([k]) => d.superlatives![k]).map(([k, icon, title, accent]) =>
                  <Award key={k} icon={icon} title={title} team={d.superlatives![k]!.team} detail={String(d.superlatives![k]!.value)} accent={accent} />)}</div>
              ) : <Caption>League superlatives could not be computed.</Caption>}
            </Part>
          </>
        )}
      </div>
    )}</QueryState>
  );
}

const TABS = ["🏆 League Wrapped", "🎬 My Team Wrapped"] as const;

export default function Wrapped() {
  const [tab, setTab] = useState<(typeof TABS)[number]>(TABS[0]);
  return (
    <div className="mx-auto max-w-[1300px] space-y-5">
      <div className="print:hidden">
        <h1 className="text-3xl font-bold">🎬 Season Wrapped</h1>
        <p className="text-sm text-muted">Your Draft league's end-of-season recap. The current season unlocks after the final gameweek; each completed season is archived on this machine so it outlives the league ID.</p>
      </div>
      <div className="print:hidden"><Segmented value={tab} onChange={setTab} options={TABS} /></div>
      {tab === TABS[0] ? <LeagueTab /> : <TeamTab />}
    </div>
  );
}
