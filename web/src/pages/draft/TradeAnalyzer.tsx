/**
 * The Draft Trade Analyzer -- trades that lift your best XI in expected points
 * without weakening theirs, best first (trade_service.xi_proposals, the engine
 * Draft My Week uses). Selecting a proposal opens what that manager has spare,
 * where their XI is thin, and every trade open with them. Explore and the
 * regression watch still read the weighted trade values.
 */
import { useEffect, useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable, { pyFormats } from "../../components/StyledTable";
import { Caption, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";
import { Chip, CopyButton, GHOST_BTN, PageHeader, PRIMARY_BTN, StatusStrip, Tabs, type Note } from "../../components/decision";

interface Context {
  window: { cards: { icon: string; value: string; label: string; note: string; tone: string }[]; unknown_note: string | null } | null;
  teams: { id: number; label: string }[];
  default_team: number;
  trade_types: string[];
  default_types: string[];
  weights: Record<string, number>;
  fdr_weeks: number;
}
interface XPlayer { code: number; name: string; position: string; team: string; rate: number }
interface Proposal {
  opp: number; opp_name: string; my_gain: number; their_gain: number;
  send: XPlayer[]; receive: XPlayer[]; trade_type: string; accept_label: "Likely" | "Toss-up";
}
interface OpponentNotes { name: string; spare: { name: string; position: string; team: string; rate: number }[]; gap: { position: string; below_league: number } | null }
interface Analysis {
  team_id: number; stats_error: string | null; excluded: string[];
  profile: { teams: number; cards: { position: string; points: number; rank: number; need: number; flag: string | null }[];
    chart: { positions: string[]; mine: number[]; league_avg: number[] } };
  proposals_status: "ok" | "unknown"; proposals_reason: string | null;
  proposals: Proposal[]; opponent_notes: Record<string, OpponentNotes>; total_found: number;
  regression: { any_players: boolean; buy_low: Table | null; sell_high: Table | null; formats: Record<string, string> };
  opponents: { id: number; name: string }[];
}
interface Explore {
  mine: Side; theirs: Side; formats: Record<string, string>;
}
interface Side { team_name: string; positions: { position: string; need: number; table: Table | null }[] }

const WEIGHT_LABELS: [string, string][] = [["w_season", "Season Pts"], ["w_regr", "Regression"], ["w_form", "Form"], ["w_fdr", "FDR Ease"], ["w_minutes", "Minutes"]];
const needColour = (n: number) => (n >= 0.6 ? "#e74c3c" : n <= 0.3 ? "#4ecca3" : "#ffa726");
const TABS = ["Proposals", "Explore teams", "Buy low, sell high"] as const;
type TabName = (typeof TABS)[number];
const XI_TYPES = ["1-for-1", "2-for-2"];
const SHOWN = 6;

export default function TradeAnalyzer() {
  const ctxQ = useQuery({ queryKey: ["trades", "context"], queryFn: () => get<Context>("/api/draft/trades/context") });
  return (
    <div className="mx-auto max-w-[1216px] space-y-5">
      <QueryState q={ctxQ} loading="Reading the league's rosters and trade rules…">{(ctx) => <Page ctx={ctx} />}</QueryState>
    </div>
  );
}

function Page({ ctx }: { ctx: Context }) {
  const [team, setTeam] = useState(ctx.default_team);
  const [types, setTypes] = useState(ctx.default_types.filter((t) => XI_TYPES.includes(t)));
  const [fdr, setFdr] = useState(ctx.fdr_weeks);
  const [weights, setWeights] = useState(ctx.weights);
  const [tab, setTab] = useState<TabName>("Proposals");
  const [exploreOpp, setExploreOpp] = useState<number | undefined>(undefined);
  const params = `team_id=${team}&fdr_weeks=${fdr}&` + WEIGHT_LABELS.map(([k]) => `${k}=${weights[k]}`).join("&");
  const q = useQuery({
    queryKey: ["trades", "analysis", params, types],
    queryFn: () => get<Analysis>(`/api/draft/trades/analysis?${params}&types=${types.join(",")}`),
    placeholderData: keepPreviousData,
  });
  const deadline = ctx.window?.cards.find((c) => /deadline/i.test(c.label));
  const notes: Note[] = [];
  if (ctx.window?.unknown_note) notes.push({ kind: "warning", text: ctx.window.unknown_note });
  if (q.data?.stats_error) notes.push({ kind: "warning", text: q.data.stats_error });
  if (q.data?.excluded.length) notes.push({ kind: "caption", text: `Left out of the search because they are already in an accepted trade (a second offer would be invalidated): ${q.data.excluded.join(", ")}` });
  const seeSquad = (opp: number) => { setExploreOpp(opp); setTab("Explore teams"); };

  return (
    <>
      <PageHeader context={`Draft${deadline ? ` · trades close ${deadline.value}` : ""}`} title="Trades">
        <label className="flex flex-col gap-1 text-xs text-muted">Team
          <select value={team} onChange={(e) => setTeam(Number(e.target.value))} className="min-h-11 rounded-lg border border-border bg-strip px-3 text-base text-text">
            {ctx.teams.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
          </select>
        </label>
      </PageHeader>
      {ctx.window && (
        <StatusStrip cells={ctx.window.cards.map((c) => ({ label: c.label, value: c.value, title: c.note }))} notes={notes} />
      )}
      {!ctx.window && notes.length > 0 && <StatusStrip cells={[]} notes={notes} />}
      <Tabs tabs={TABS} value={tab} onChange={setTab} />

      {q.isPending ? (
        <Skeleton label="Searching every trade in the league — about ten seconds cold…" />
      ) : q.isError ? (
        <Notice kind="warning" text={(q.error as Error).message} />
      ) : tab === "Proposals" ? (
        <div className={`flex flex-wrap items-start gap-5 ${q.isFetching ? "opacity-70" : ""}`}>
          <aside className="flex min-w-0 flex-[1_1_280px] flex-col gap-4">
            <Strength a={q.data} />
            <div className="flex flex-col gap-2.5 rounded-2xl border border-border bg-strip p-5">
              <b className="text-[15px]">Show</b>
              <div className="flex flex-wrap gap-1.5">
                {XI_TYPES.map((t) => {
                  const on = types.includes(t);
                  return (
                    <button key={t} aria-pressed={on} onClick={() => setTypes(on ? types.filter((x) => x !== t) : [...types, t])}
                      className={`min-h-9 rounded-full px-3.5 text-[13px] font-semibold ${on ? "bg-[#1f2a3d] text-[#f4f6fa]" : "border border-border text-muted"}`}>{t}</button>
                  );
                })}
              </div>
              <Caption>The search covers 1-for-1 and 2-for-2 swaps (FPL allows any N-for-N).</Caption>
            </div>
          </aside>
          <section className="flex min-w-0 flex-[999_1_640px] flex-col gap-3">
            <Proposals a={q.data} onSeeSquad={seeSquad} />
          </section>
        </div>
      ) : (
        <div className="space-y-4">
          <details className="rounded-xl border border-border bg-strip px-4 py-3 text-sm">
            <summary className="cursor-pointer font-semibold">Trade value weights</summary>
            <div className="mt-3 flex flex-wrap items-center gap-6">
              <label className="flex items-center gap-2">Fixture lookahead (weeks)
                <input type="number" min={1} max={8} value={fdr} onChange={(e) => setFdr(Number(e.target.value))} className="min-h-10 w-16 rounded-lg border border-border bg-panel px-2 text-base" />
              </label>
            </div>
            <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-5">
              {WEIGHT_LABELS.map(([k, label]) => (
                <Weight key={k} label={label} value={weights[k] ?? 0} onChange={(v) => setWeights({ ...weights, [k]: v })} />
              ))}
            </div>
            <Caption>These shape the trade values in the tables below. Proposals are ranked on expected points instead, so the weights do not move them.</Caption>
          </details>
          {tab === "Explore teams" ? <ExploreTab a={q.data} params={params} initial={exploreOpp} /> : <RegressionTab r={q.data.regression} />}
        </div>
      )}
    </>
  );
}

function Weight({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  // Committed on release, so a drag runs one search rather than twenty.
  const [v, setV] = useState(value);
  useEffect(() => setV(value), [value]);
  return (
    <label className="flex flex-col text-xs text-muted">
      {label} <span className="text-text">{v.toFixed(2)}</span>
      <input type="range" min={0} max={1} step={0.05} value={v} onChange={(e) => setV(Number(e.target.value))}
        onMouseUp={() => onChange(v)} onKeyUp={() => onChange(v)} onTouchEnd={() => onChange(v)} className="accent-[#00ff87]" />
    </label>
  );
}

/** Your season points by position against the league average, as a diverging bar. */
function Strength({ a }: { a: Analysis }) {
  const ch = a.profile.chart;
  const diffs = ch.positions.map((p, i) => ({ pos: p, d: (ch.mine[i] ?? 0) - (ch.league_avg[i] ?? 0), rank: a.profile.cards[i]?.rank }));
  const span = Math.max(1, ...diffs.map((x) => Math.abs(x.d)));
  const strong = a.profile.cards.filter((c) => c.flag === "strength").map((c) => c.position);
  const weak = a.profile.cards.filter((c) => c.flag === "need").map((c) => c.position);
  const and = (xs: string[]) => xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}` : xs[0] ?? "";
  const line = strong.length || weak.length
    ? `${strong.length ? `Strong at ${and(strong)}` : "No standout strength"}${weak.length ? `, thin at ${and(weak)}` : ""}.`
    : "Close to the league average everywhere.";
  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-border bg-strip p-5">
      <b className="text-base">Where you're strong</b>
      <div className="text-xs text-muted">Season points by position, against the league average</div>
      {diffs.map((x) => {
        const w = (Math.abs(x.d) / span) * 50;
        return (
          <div key={x.pos} className="grid grid-cols-[40px_minmax(0,1fr)_48px] items-center gap-2.5 text-[13px]" title={x.rank ? `#${x.rank} of ${a.profile.teams}` : undefined}>
            <span className="text-muted">{x.pos}</span>
            <div className="relative h-2.5 rounded bg-[#262c3a]">
              <div className="absolute top-0 h-2.5" style={{ left: x.d >= 0 ? "50%" : `${50 - w}%`, width: `${w}%`, background: x.d >= 0 ? "var(--color-accent)" : "var(--color-out)", borderRadius: x.d >= 0 ? "0 5px 5px 0" : "5px 0 0 5px" }} />
              <div className="absolute left-1/2 top-[-3px] h-4 w-px bg-[#4b5563]" />
            </div>
            <b className="text-right" style={{ color: x.d >= 0 ? "var(--color-accent)" : "var(--color-out)" }}>{x.d >= 0 ? "+" : "−"}{Math.abs(Math.round(x.d))}</b>
          </div>
        );
      })}
      <div className="border-t border-border pt-2.5 text-sm text-[#c9d0dc]">{line}</div>
    </div>
  );
}

const offerText = (p: Proposal) =>
  `Trade offer to ${p.opp_name}: I send ${p.send.map((x) => `${x.name} (${x.position})`).join(", ")}; I receive ${p.receive.map((x) => `${x.name} (${x.position})`).join(", ")}.`;

function Proposals({ a, onSeeSquad }: { a: Analysis; onSeeSquad: (opp: number) => void }) {
  const [open, setOpen] = useState(0);
  const [all, setAll] = useState(false);
  useEffect(() => setOpen(0), [a]);
  const byOpp = useMemo(() => {
    const m = new Map<number, Proposal[]>();
    for (const p of a.proposals) m.set(p.opp, [...(m.get(p.opp) ?? []), p]);
    return m;
  }, [a.proposals]);
  if (a.proposals_status !== "ok") return <Notice kind="warning" text={a.proposals_reason ?? "The trade search could not run."} />;
  if (!a.proposals.length) return <Notice kind="success" text="No trade lifts your XI without weakening theirs right now. Nothing here is worth a message." />;
  const list = all ? a.proposals : a.proposals.slice(0, SHOWN);
  const span = Math.max(...a.proposals.map((p) => Math.max(p.my_gain, p.their_gain)), 0.5);
  return (
    <>
      <div className="text-sm text-muted">
        {a.proposals.length} trade{a.proposals.length !== 1 ? "s" : ""} with {byOpp.size} manager{byOpp.size !== 1 ? "s" : ""} lift your XI without weakening theirs, best first. Gains are expected points a gameweek, averaged over the next three.
      </div>
      {list.map((p, i) => i === open
        ? <OpenProposal key={i} rank={i + 1} p={p} span={span} notes={a.opponent_notes[String(p.opp)]} others={byOpp.get(p.opp) ?? []} onSeeSquad={onSeeSquad} />
        : (
          <button key={i} type="button" onClick={() => setOpen(i)}
            className="flex flex-wrap items-center justify-between gap-2.5 rounded-2xl border border-border bg-strip px-5 py-3.5 text-left hover:border-gain-line">
            <div className="text-[15px]">
              <b className="text-muted">{i + 1}</b> <b className="ml-1.5">With {p.opp_name}</b>
              <span className="text-muted"> · send</span> {p.send.map((x) => x.name).join(", ")}
              <span className="text-muted"> get</span> <b>{p.receive.map((x) => x.name).join(", ")}</b>
            </div>
            <div className="flex items-center gap-3.5 text-sm">
              <span>You <b className="text-accent">+{p.my_gain.toFixed(2)}</b></span>
              <span className="text-muted">Them +{p.their_gain.toFixed(2)}</span>
              <Chip tone={p.accept_label === "Likely" ? "gain" : "warn"}>{p.accept_label}</Chip>
            </div>
          </button>
        ))}
      {a.proposals.length > SHOWN && (
        <button className="self-start text-sm text-[#9cc0ff]" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show ${a.proposals.length - SHOWN} more`}</button>
      )}
    </>
  );
}

function Side({ label, colour, players }: { label: string; colour: string; players: XPlayer[] }) {
  return (
    <div className="min-w-0 rounded-xl bg-gain-deep px-3.5 py-2.5">
      <div className="text-xs font-semibold" style={{ color: colour }}>{label}</div>
      {players.map((x) => (
        <div key={x.code} className="text-[15px]"><b>{x.name}</b> <span className="text-[13px] text-muted">{x.position} · {x.team} · {x.rate.toFixed(1)}/GW</span></div>
      ))}
    </div>
  );
}

function OpenProposal({ rank, p, span, notes, others, onSeeSquad }: {
  rank: number; p: Proposal; span: number; notes?: OpponentNotes; others: Proposal[]; onSeeSquad: (opp: number) => void;
}) {
  const bar = (v: number, colour: string) => (
    <div className="mt-1.5 h-2 rounded bg-[#1b3a2d]"><div className="h-2 rounded" style={{ width: `${Math.max(2, (v / span) * 100)}%`, background: colour }} /></div>
  );
  return (
    <article className="flex flex-col gap-4 rounded-2xl border border-gain-line bg-gain-bg p-5 lg:p-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-base"><b className="text-accent">{rank}</b> <b className="ml-1.5">With {p.opp_name}</b> <span className="text-muted">· {p.trade_type}</span></div>
        <Chip tone={p.accept_label === "Likely" ? "gain" : "warn"}
          title={p.accept_label === "Likely" ? "Their XI gains too, so the trade is in their interest." : "Their XI is no worse off, but barely gains: it is up to them."}>
          {p.accept_label === "Likely" ? "Likely accepted" : "Toss-up"}
        </Chip>
      </div>
      <div className="grid items-center gap-3 sm:grid-cols-[minmax(0,1fr)_30px_minmax(0,1fr)]">
        <Side label="You send" colour="var(--color-out)" players={p.send} />
        <svg width="30" height="20" viewBox="0 0 30 20" aria-hidden="true" className="hidden sm:block"><path d="M2 6h24M21 2l5 4-5 4M28 14H4M9 10l-5 4 5 4" stroke="#6b7a90" strokeWidth="2" fill="none" /></svg>
        <Side label="You get" colour="#6ff0b4" players={p.receive} />
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        <div><div className="flex justify-between text-[13px]"><span className="text-[#c9d0dc]">Your best XI, pts/GW</span><b className="text-accent">+{p.my_gain.toFixed(2)}</b></div>{bar(p.my_gain, "var(--color-accent)")}</div>
        <div><div className="flex justify-between text-[13px]"><span className="text-[#c9d0dc]">Their best XI, pts/GW</span><b className="text-[#c9d0dc]">+{p.their_gain.toFixed(2)}</b></div>{bar(p.their_gain, "#8fa3bf")}</div>
      </div>
      {notes && (
        <div className="grid gap-5 border-t border-gain-line pt-4 sm:grid-cols-2">
          <div className="flex flex-col gap-2">
            <div className="text-[13px] font-semibold text-gain-text">Spare in their squad</div>
            {notes.spare.length ? (
              <div className="flex flex-wrap gap-1.5">
                {notes.spare.map((s) => <span key={s.name} className="rounded-full border border-gain-line bg-gain-deep px-2.5 py-0.5 text-xs font-semibold">{s.name} {s.position} · {s.rate.toFixed(1)}/GW</span>)}
              </div>
            ) : <div className="text-sm text-muted">Nobody outside their best XI.</div>}
          </div>
          <div className="flex flex-col gap-2">
            <div className="text-[13px] font-semibold text-gain-text">Their gap</div>
            <div className="text-sm text-[#c9d0dc]">
              {notes.gap ? `${notes.gap.position}: their XI there scores ${notes.gap.below_league.toFixed(1)} pts/GW below the league average.` : "No position below the league average."}
            </div>
          </div>
        </div>
      )}
      {others.length > 1 && (
        <div>
          <div className="mb-1 text-[13px] font-semibold text-gain-text">Every trade with {p.opp_name}</div>
          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-0 text-sm">
              <thead><tr className="text-left text-xs text-muted">
                <th scope="col" className="border-b border-gain-line px-2.5 py-2 font-semibold">You send</th>
                <th scope="col" className="border-b border-gain-line px-2.5 py-2 font-semibold">You get</th>
                <th scope="col" className="border-b border-gain-line px-2.5 py-2 text-right font-semibold">You</th>
                <th scope="col" className="border-b border-gain-line px-2.5 py-2 text-right font-semibold">Them</th>
                <th scope="col" className="border-b border-gain-line px-2.5 py-2 font-semibold">Odds</th>
              </tr></thead>
              <tbody>
                {others.map((o, i) => (
                  <tr key={i} className={o === p ? "bg-gain-deep" : ""}>
                    <td className="border-b border-[#173d2e] px-2.5 py-2.5">{o.send.map((x) => x.name).join(", ")} <span className="text-muted">{o.send.map((x) => x.position).join(", ")}</span></td>
                    <td className="border-b border-[#173d2e] px-2.5 py-2.5"><b>{o.receive.map((x) => x.name).join(", ")}</b></td>
                    <td className="border-b border-[#173d2e] px-2.5 py-2.5 text-right font-bold text-accent">+{o.my_gain.toFixed(2)}</td>
                    <td className="border-b border-[#173d2e] px-2.5 py-2.5 text-right">+{o.their_gain.toFixed(2)}</td>
                    <td className="border-b border-[#173d2e] px-2.5 py-2.5"><Chip tone={o.accept_label === "Likely" ? "gain" : "warn"}>{o.accept_label}</Chip></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <div className="flex flex-wrap gap-2.5">
        <CopyButton text={offerText(p)} label="Copy this offer" className={PRIMARY_BTN} />
        <button className={GHOST_BTN} onClick={() => onSeeSquad(p.opp)}>See their whole squad</button>
      </div>
    </article>
  );
}

function ExploreTab({ a, params, initial }: { a: Analysis; params: string; initial?: number }) {
  const [opp, setOpp] = useState(initial ?? a.opponents[0]?.id);
  useEffect(() => { if (initial != null) setOpp(initial); }, [initial]);
  const q = useQuery({
    queryKey: ["trades", "explore", params, opp],
    queryFn: () => get<Explore>(`/api/draft/trades/explore?${params}&opp_id=${opp}`),
    enabled: opp != null,
  });
  if (!a.opponents.length) return <Notice kind="info" text="No opponent teams found." />;
  return (
    <div className="space-y-3">
      <select value={opp} onChange={(e) => setOpp(Number(e.target.value))} className="min-h-11 rounded-lg border border-border bg-panel px-2 text-base">
        {a.opponents.map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
      </select>
      <QueryState q={q} loading="Comparing squads…">
        {(e) => (
          <div className="grid gap-5 md:grid-cols-2">
            {([["Your Team", e.mine], ["Opponent", e.theirs]] as const).map(([label, side]) => (
              <div key={label}>
                <div className="mb-2 rounded-lg border border-border bg-strip px-3 py-2 font-semibold">{label}: {side.team_name}</div>
                {side.positions.map((p) => (
                  <div key={p.position} className="mb-2">
                    <div className="my-1 text-sm font-bold" style={{ color: needColour(p.need) }}>
                      {p.need >= 0.6 ? "⚠ " : ""}{p.position} (Need: {(p.need * 100).toFixed(0)}%)
                    </div>
                    {p.table && <StyledTable table={p.table} opts={{ positive: ["Trade Value", "Form"], format: pyFormats(e.formats) }} />}
                  </div>
                ))}
              </div>
            ))}
          </div>
        )}
      </QueryState>
    </div>
  );
}

function RegressionTab({ r }: { r: Analysis["regression"] }) {
  if (!r.any_players) return <Notice kind="info" text="No player data available." />;
  return (
    <div className="space-y-3">
      <SectionTitle>Buy Low Targets</SectionTitle>
      <Caption>Players owned by opponents who are underperforming their expected stats — likely to improve.</Caption>
      {r.buy_low ? <StyledTable table={r.buy_low} opts={{ positive: ["Trade Value"], format: pyFormats(r.formats) }} /> : <Notice kind="info" text="No significant underperformers found among opponents' players." />}
      <SectionTitle>Sell High Candidates</SectionTitle>
      <Caption>Your players who are overperforming their expected stats — may regress downward.</Caption>
      {r.sell_high ? <StyledTable table={r.sell_high} opts={{ positive: ["Trade Value"], format: pyFormats(r.formats) }} /> : <Notice kind="info" text="None of your players are significantly overperforming." />}
    </div>
  );
}
