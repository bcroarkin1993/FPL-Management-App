/**
 * Availability -- injuries, transfer risk and transfer headlines: everything
 * that decides whether a player is on the pitch to score you points. The tab
 * the calendar makes urgent leads: Tracker while a window is open, Injuries
 * when none is. From fpl/availability_service, the module the legacy page
 * renders from.
 */
import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiFetch, get, type Row, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Notice, QueryState, SectionTitle, Segmented, Skeleton } from "../../components/ui";

interface Evidence { player: string; display: string; team: string; risk: number; note: string; market: string | null; slug: string }
interface Page {
  window: { open: boolean; headline: string; parts: { kind: "open" | "shut"; text: string }[] };
  scan: { players: number; cached: number; missing: number; seconds: number };
  board: { table: Table | null; reason: string | null; evidence: Evidence[] };
  headlines: Table | null;
  tiers: { label: string; colour: string }[];
  injuries: Table | null;
  pl_disagreements: Table | null;
}
interface LadderGroup { Destination: string; Probability: number; Members?: { Destination: string; Fractional: string | null; Implied: number }[] }
interface Ladder { icon: string; band: string; age_days: number; overround: number; groups: LadderGroup[] }

const BUCKET_COLOUR: Record<string, string> = { Out: "#e74c3c", Doubtful: "#e67e22", Questionable: "#f1c40f", Likely: "#2ecc71", Available: "#27ae60" };
const POSITIONS = ["G", "D", "M", "F"];
const IMPORTANCE_HELP = "0–100: the average of his league-wide rank on season points, price and ownership, so a star who has stopped scoring while injured still ranks high.";
const TRACKER_HELP: Record<string, string> = {
  Importance: IMPORTANCE_HELP,
  "Leaves PL %": "Chance he leaves the Premier League in the next window: the news model blended with bookmaker odds, the odds discounted by how old the quote is. 100 = FPL confirms he has gone. A move to another PL club is not a departure (shown —).",
  Status: "At risk: linked with leaving the PL. Departed: FPL confirms he has left. PL link: rumoured move to another PL club. Moving: a PL move FPL confirms.",
  Destination: "Club most often named in the headlines or the betting.",
  "Best odds": "Shortest bookmaker price on him moving anywhere.",
  "Bookmaker %": "The probability that price implies, before discounting for its age.",
  "Odds age": "Days since the bookmaker last updated the quote. Old quotes count for little.",
  Sources: "Distinct outlets reporting a bid, talks or more. 0 = rumour only.",
};
const SEVERITY: Record<string, number> = { Out: 0, Doubtful: 1, Questionable: 2, Likely: 3, Available: 4 };
/** "2026-10-21T20:30:09Z" -> "21 Oct". */
const shortDate = (v: unknown) => {
  const d = new Date(String(v));
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
};

async function post<T>(url: string): Promise<T> {
  const r = await apiFetch(url, { method: "POST" });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json() as Promise<T>;
}

function Banner({ w }: { w: Page["window"] }) {
  return (
    <div className="rounded-md border-l-4 px-4 py-3" style={{ background: w.open ? "#052e16" : "#2a1215", borderColor: w.open ? "#00ff87" : "#ff6b6b" }}>
      <div className="font-bold">{w.headline}</div>
      <div className="mt-0.5 flex flex-wrap gap-x-4 text-xs text-muted">
        {w.parts.map((p, i) => <span key={i}>{p.kind === "open" ? "🟢" : "🔴"} {p.text}</span>)}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- Injuries
function Injuries({ t, pl }: { t: Table | null; pl: Table | null }) {
  const [teams, setTeams] = useState<string[]>([]);
  const [positions, setPositions] = useState<string[]>([]);
  const [minPlay, setMinPlay] = useState(0);
  const [showAll, setShowAll] = useState(false);
  // Players who have left the league were over half the flagged rows (104 of
  // 197 at GW14): not injuries, and not pickable.
  const [showDeparted, setShowDeparted] = useState(false);
  const allTeams = useMemo(() => [...new Set((t?.rows ?? []).map((r) => String(r.Team)))].sort(), [t]);
  if (!t) return <Notice kind="warning" text="No data from FPL. Try again in a bit." />;
  const departed = (r: Row) => r.Basis === "left the club";
  const rows = t.rows.filter((r) => (showAll || r._flagged) && (showDeparted || !departed(r))
    && (!teams.length || teams.includes(String(r.Team)))
    && (!positions.length || positions.includes(String(r.Position))) && Number(r.PlayPct ?? 0) >= minPlay)
    // Most important players first (the service's order); severity breaks ties.
    .sort((a, b) => Number(b.Importance ?? -1) - Number(a.Importance ?? -1)
      || (SEVERITY[String(a.StatusBucket)] ?? 9) - (SEVERITY[String(b.StatusBucket)] ?? 9))
    .map((r) => ({ Player: r.Player, Club: r.Team, Pos: r.Position, Importance: r.Importance, Pts: r.Pts, "Own %": r["Own %"],
      "Chance to play %": r.PlayPct, Status: r.StatusBucket,
      "Out For": r["Out For"], Basis: r.Basis, ...(t.columns.includes("PL Injury") ? { "PL Injury": r["PL Injury"] } : {}),
      News: r.News, Updated: shortDate(r.News_Added) } as Row));
  const nDeparted = t.rows.filter((r) => (showAll || r._flagged) && departed(r)).length;
  return (
    <div className="space-y-3">
      {pl && (
        <details className="rounded-lg border border-[#e67e22]/50 px-3 py-2 text-sm">
          <summary className="cursor-pointer">⚠️ Premier League reports a knock, FPL rates them available ({pl.rows.length})</summary>
          <Caption>premierleague.com's injury desk and FPL update independently, so each can lag the other. A watchlist, not a correction.</Caption>
          <StyledTable table={pl} opts={{ maxHeight: 340 }} />
        </details>
      )}
      <div className="flex flex-wrap items-end gap-6 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-muted">Positions</span>
          {POSITIONS.map((p) => {
            const on = !positions.length || positions.includes(p);
            return <button key={p} onClick={() => setPositions(on && positions.length ? positions.filter((x) => x !== p) : on ? POSITIONS.filter((x) => x !== p) : [...positions, p])}
              className={`rounded-full border px-2.5 py-0.5 ${on ? "border-accent text-accent" : "border-border text-muted"}`}>{p}</button>;
          })}
        </div>
        <ClubPicker clubs={allTeams} value={teams} onChange={setTeams} />
        <label className="flex flex-col text-muted">Min chance to play <span className="text-text">{minPlay}%</span>
          <input type="range" min={0} max={100} step={5} value={minPlay} onChange={(e) => setMinPlay(Number(e.target.value))} className="accent-[#ff4757]" />
        </label>
        <label className="flex items-center gap-1.5"><input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> Show fit players too</label>
        <label className="flex items-center gap-1.5"><input type="checkbox" checked={showDeparted} onChange={(e) => setShowDeparted(e.target.checked)} /> Include players who left the league ({nDeparted})</label>
      </div>
      <StyledTable table={{ columns: rows.length ? Object.keys(rows[0]!) : ["Player"], rows }} opts={{
        positive: ["Chance to play %", "Importance"], range: { "Chance to play %": [0, 100], Importance: [0, 100] }, maxHeight: 620,
        help: { Importance: IMPORTANCE_HELP, "Chance to play %": "FPL's chance he plays his club's next match.",
          "Out For": "Gameweeks he misses. A plain number comes from a return date in FPL's news; ~ is a guess from the status; 'due back' means his stated date has arrived.",
          Basis: "stated: FPL's news gives a date. no stated date: the length is a guess.", Updated: "When FPL last changed his news." }, left: ["News", "Out For", "Basis"], keyColumns: ["Club", "Status", "Out For"],
        cell: { Status: (v) => <span className="rounded px-1.5 text-xs font-semibold text-white" style={{ background: BUCKET_COLOUR[String(v)] ?? "#555" }}>{String(v)}</span> },
      }} />
      <Caption>{rows.length} players{showAll ? "" : " with something to report"}{showDeparted ? "" : ", excluding those who have left the league"}; most important first. <b>Importance</b> (0–100) averages each player's league-wide rank on season points, price and ownership, so a star who has stopped scoring while injured still ranks high. Click a heading to sort. <b>Out For</b> is a stated return where FPL's news gives one, and a hedged guess (~) where it does not; a departure reads "season".</Caption>
    </div>
  );
}

// ---------------------------------------------------------------- Tracker
function LadderPanel({ e }: { e: Evidence }) {
  const [fetch, setFetch] = useState(false);
  const q = useQuery({ queryKey: ["availability", "ladder", e.slug, fetch], enabled: !!e.slug,
    queryFn: () => get<{ ladder: Ladder | null }>(`/api/fpl/availability/ladder?player=${encodeURIComponent(e.player)}&slug=${encodeURIComponent(e.slug)}&fetch=${fetch}`) });
  if (!e.slug) return <Caption>No market published for this player.</Caption>;
  if (q.isPending) return <Skeleton label="Reading the market…" />;
  const l = q.data?.ladder;
  if (!l) return fetch ? <Caption>No odds available.</Caption> : (
    <button onClick={() => setFetch(true)} className="rounded border border-border px-2 py-1 text-xs">Load destination odds</button>
  );
  return (
    <div className="space-y-1 text-xs">
      <Caption>{l.icon} Quote is <b>{l.band}</b> ({l.age_days} days old) · book overround {Math.round(l.overround)}% · shares are given that he moves, not odds of moving.</Caption>
      {l.groups.map((g) => (
        <div key={g.Destination}>
          <div className="flex items-center gap-2"><span className="w-40 truncate">{g.Destination}</span>
            <span className="h-2 rounded bg-accent" style={{ width: `${Math.max(2, g.Probability * 200)}px` }} /><span>{Math.round(g.Probability * 100)}%</span></div>
          {(g.Members ?? []).map((m) => <div key={m.Destination} className="pl-4 text-muted">└ {m.Destination} — {m.Fractional ?? "—"} ({Math.round(m.Implied * 100)}% raw)</div>)}
        </div>
      ))}
    </div>
  );
}

/** A club picker shared by the Injuries and Tracker filters. */
function ClubPicker({ clubs, value, onChange }: { clubs: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <details className="relative">
      <summary className="cursor-pointer rounded border border-border px-3 py-1.5 text-muted">Clubs: <span className="text-text">{value.length ? value.join(", ") : "all"}</span></summary>
      <div className="absolute z-20 mt-1 grid w-72 max-md:fixed max-md:inset-x-3 max-md:w-auto grid-cols-3 gap-x-3 gap-y-0.5 rounded-lg border border-border bg-panel p-3">
        {clubs.map((c) => <label key={c} className="flex items-center gap-1.5"><input type="checkbox" checked={value.includes(c)} onChange={() => onChange(value.includes(c) ? value.filter((x) => x !== c) : [...value, c])} />{c}</label>)}
        {value.length > 0 && <button onClick={() => onChange([])} className="col-span-3 mt-1 text-left text-accent">Clear — show all</button>}
      </div>
    </details>
  );
}

function Tracker({ p }: { p: Page }) {
  const qc = useQueryClient();
  // Players still in the league are the question; a confirmed departure is
  // settled, and those were the whole default view.
  const [showDeparted, setShowDeparted] = useState(false);
  // A link to another PL club is not a departure: the player stays in the
  // game, so the chance of leaving the league is 0 by definition.
  const [showPlLinks, setShowPlLinks] = useState(false);
  const [clubs, setClubs] = useState<string[]>([]);
  const [positions, setPositions] = useState<string[]>([]);
  const [minExit, setMinExit] = useState(0);
  const scan = useMutation({ mutationFn: () => post("/api/fpl/availability/scan"), onSuccess: () => qc.invalidateQueries({ queryKey: ["availability", "page"] }) });
  const b = p.board;
  const all = b.table?.rows ?? [];
  const departedRows = all.filter((r) => r.Status === "Departed");
  const inPl = (r: Row) => r.Status === "PL link" || r.Status === "Moving";
  const plRows = all.filter(inPl);
  const rows = all.filter((r) => (showDeparted || r.Status !== "Departed") && (showPlLinks || !inPl(r))
    && (!clubs.length || clubs.includes(String(r.Club)))
    && (!positions.length || positions.includes(String(r.Pos)))
    && Number(r["Leaves PL %"] ?? 0) >= minExit)
    .map((r) => (inPl(r) ? { ...r, "Leaves PL %": "—" } : r));
  const clubOptions = [...new Set(all.map((r) => String(r.Club)))].sort();
  const posOptions = [...new Set(all.map((r) => String(r.Pos)))];
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <button disabled={scan.isPending} onClick={() => scan.mutate()} className="rounded-md bg-[#ff4757] px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-60">
          {scan.isPending ? "Scanning…" : "🔍 Scan transfer news"}
        </button>
        <Caption>{p.scan.cached} of {p.scan.players} players cached. A scan fetches the missing {p.scan.missing} (~{p.scan.seconds}s).</Caption>
      </div>
      {scan.isError && <Notice kind="warning" text={(scan.error as Error).message} />}
      {!b.table ? (
        b.reason === "empty" && p.scan.missing ? <Notice kind="info" text="Nothing cached yet — press **Scan transfer news** to fill the board." />
          : <Notice kind="success" text="No transfer activity found for any player right now." />
      ) : (
        <>
          <div className="flex flex-wrap items-end gap-6 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-muted">Positions</span>
              {posOptions.map((ps) => {
                const on = !positions.length || positions.includes(ps);
                return <button key={ps} onClick={() => setPositions(on && positions.length ? positions.filter((x) => x !== ps) : on ? posOptions.filter((x) => x !== ps) : [...positions, ps])}
                  className={`rounded-full border px-2.5 py-0.5 ${on ? "border-accent text-accent" : "border-border text-muted"}`}>{ps}</button>;
              })}
            </div>
            <ClubPicker clubs={clubOptions} value={clubs} onChange={setClubs} />
            <label className="flex flex-col text-muted">Min chance to leave PL <span className="text-text">{minExit}%</span>
              <input type="range" min={0} max={100} step={5} value={minExit} onChange={(e) => setMinExit(Number(e.target.value))} className="accent-[#ff4757]" />
            </label>
            <label className="flex items-center gap-1.5"><input type="checkbox" checked={showDeparted} onChange={(e) => setShowDeparted(e.target.checked)} /> Include confirmed departures ({departedRows.length})</label>
            <label className="flex items-center gap-1.5" title="Rumoured or completed moves to another Premier League club. The player stays in the game, so he has no chance of leaving it."><input type="checkbox" checked={showPlLinks} onChange={(e) => setShowPlLinks(e.target.checked)} /> Include moves between PL clubs ({plRows.length})</label>
          </div>
          {rows.length === 0 ? (
            <Notice kind="info" text={showDeparted || departedRows.length < all.length
              ? "No player matches these filters."
              : p.scan.missing
                ? `No player still in the league is linked with a move in the cached news, and ${p.scan.missing} of ${p.scan.players} players have not been scanned yet — press **Scan transfer news**.`
                : "No player still in the league is linked with a move right now."} />
          ) : (
            <StyledTable table={{ columns: ["Player", "Club", "Pos", "Importance", "Pts", "Own %", ...b.table.columns.filter((c) => !["Player", "Club", "Pos", "Importance", "Pts", "Own %"].includes(c))], rows }} opts={{ positive: ["Leaves PL %", "Importance"], range: { "Leaves PL %": [0, 100], Importance: [0, 100] }, maxHeight: 520, help: TRACKER_HELP }} />
          )}
          <Caption>{rows.length} players{showDeparted ? "" : " still in the league"}, most important first. Click <b>Leaves PL %</b> to rank by risk instead; hover a heading for what it means.</Caption>
          <dl className="grid grid-cols-[max-content_1fr] gap-x-3 gap-y-0.5 text-xs text-muted">
            {Object.entries(TRACKER_HELP).map(([k, v]) => <div key={k} className="contents"><dt className="font-semibold text-text">{k}</dt><dd>{v}</dd></div>)}
          </dl>
          <SectionTitle>Evidence</SectionTitle>
          {b.evidence.length === 0 ? <Caption>Nothing unresolved to explain — every move on the board is already confirmed in the FPL data.</Caption> : (
            <div className="space-y-2">
              <Caption>Players still in play. Confirmed departures are settled and sit in the table above.</Caption>
              {b.evidence.map((e) => (
                <details key={e.player} className="rounded-lg border border-border px-3 py-2 text-sm">
                  <summary className="cursor-pointer"><b>{e.display}</b> · {e.team} — {Math.round(e.risk * 100)}%</summary>
                  <div className="mt-2 space-y-1.5"><div className="font-semibold">{e.note}</div>{e.market && <Caption>{e.market}</Caption>}<LadderPanel e={e} /></div>
                </details>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- Headlines
function Headlines({ t, tiers }: { t: Table | null; tiers: Page["tiers"] }) {
  const [tierSel, setTierSel] = useState<string[]>([]);
  const [club, setClub] = useState("");
  const [query, setQuery] = useState("");
  if (!t) return <Notice kind="info" text="No headlines cached yet. Use **Scan transfer news** on the Tracker tab." />;
  if (!t.rows.length) return <Notice kind="info" text="Nothing in the cache carries a transfer signal right now." />;
  const clubs = [...new Set(t.rows.map((r) => String(r.Club)).filter(Boolean))].sort();
  const q = query.trim().toLowerCase();
  const feed = t.rows.filter((r: Row) => (!tierSel.length || tierSel.includes(String(r.Tier))) && (!club || r.Club === club)
    && (!q || String(r.Headline).toLowerCase().includes(q) || String(r.Player).toLowerCase().includes(q)));
  return (
    <div className="space-y-3">
      <Caption>Every transfer headline in the cache, newest first. Tiers come from the classifier that drives the risk score, so what you read here is what the model read.</Caption>
      <div className="flex flex-wrap items-center gap-3 text-xs">
        {tiers.map((tr) => {
          const on = !tierSel.length || tierSel.includes(tr.label);
          return <button key={tr.label} onClick={() => setTierSel(on && tierSel.length ? tierSel.filter((x) => x !== tr.label) : on ? tiers.map((x) => x.label).filter((x) => x !== tr.label) : [...tierSel, tr.label])}
            className="rounded-full border px-2.5 py-0.5 font-semibold" style={{ borderColor: tr.colour, color: on ? tr.colour : "#666" }}>{tr.label}</button>;
        })}
        <select value={club} onChange={(e) => setClub(e.target.value)} className="rounded border border-border bg-panel px-2 py-1"><option value="">All clubs</option>{clubs.map((c) => <option key={c}>{c}</option>)}</select>
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search headlines" className="w-64 rounded border border-border bg-panel px-2 py-1" />
        <span className="text-muted">{feed.length} headlines</span>
      </div>
      <div className="space-y-1.5">
        {feed.slice(0, 120).map((r, i) => (
          <div key={i} className="rounded border-l-[3px] bg-panel px-3 py-2 text-sm" style={{ borderColor: String(r.Colour) }}>
            <span className="rounded px-1.5 text-[11px] font-bold text-[#0b0b16]" style={{ background: String(r.Colour) }}>{String(r.Tier)}</span>{" "}
            <b>{String(r.Player)}</b> <span className="text-muted">{String(r.Club)}</span>
            <div>{r.URL ? <a href={String(r.URL)} target="_blank" rel="noreferrer" className="hover:underline">{String(r.Headline)}</a> : String(r.Headline)}</div>
            <div className="text-xs text-muted">{String(r.Source)} · {String(r.Age)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function Availability() {
  const q = useQuery({ queryKey: ["availability", "page"], queryFn: () => get<Page>("/api/fpl/availability/page") });
  const [tab, setTab] = useState<string | null>(null);
  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div>
        <h1 className="text-3xl font-bold">🚦 Availability</h1>
        <p className="text-sm text-muted">Injuries, transfer news and market odds — everything that decides whether a player is yours to pick next week.</p>
      </div>
      <QueryState q={q} loading="Loading availability…">{(p) => {
        // Whichever question the calendar makes urgent goes first.
        const order = p.window.open ? ["📈 Tracker", "📰 Headlines", "🏥 Injuries"] as const : ["🏥 Injuries", "📈 Tracker", "📰 Headlines"] as const;
        const current = tab ?? order[0];
        return (
          <>
            <Banner w={p.window} />
            <Segmented options={order} value={current as (typeof order)[number]} onChange={setTab} />
            {current === "🏥 Injuries" ? <Injuries t={p.injuries} pl={p.pl_disagreements} />
              : current === "📈 Tracker" ? <Tracker p={p} /> : <Headlines t={p.headlines} tiers={p.tiers} />}
          </>
        );
      }}</QueryState>
    </div>
  );
}
