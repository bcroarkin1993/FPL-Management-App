/**
 * The Draft Trade Analyzer -- trades that strengthen your weak positions,
 * which the other manager is likely to accept and the league unlikely to
 * veto. Every proposal and table comes from trade_service, the module the
 * legacy page renders from.
 */
import { useEffect, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import type { Data } from "plotly.js";
import { get, type Table } from "../../lib/api";
import StyledTable, { pyFormats } from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Md, Notice, QueryState, SectionTitle, Skeleton } from "../../components/ui";

interface Context {
  window: { cards: { icon: string; value: string; label: string; note: string; tone: string }[]; unknown_note: string | null } | null;
  teams: { id: number; label: string }[];
  default_team: number;
  trade_types: string[];
  default_types: string[];
  weights: Record<string, number>;
  fdr_weeks: number;
}
interface TPlayer { name: string; position: string; team: string; trade_value: number; form: number; gi_minus_xgi: number }
interface Proposal {
  trade_type: string; opp_name: string; accept_label: string; description: string;
  send: TPlayer[]; receive: TPlayer[]; fairness: number; veto_risk: number | null; drop_suggestion: string | null;
}
interface Analysis {
  team_id: number; stats_error: string | null; excluded: string[];
  profile: { teams: number; cards: { position: string; points: number; rank: number; need: number; flag: string | null }[];
    chart: { positions: string[]; mine: number[]; league_avg: number[] } };
  proposals: Proposal[]; total_found: number;
  regression: { any_players: boolean; buy_low: Table | null; sell_high: Table | null; formats: Record<string, string> };
  opponents: { id: number; name: string }[];
}
interface Explore {
  mine: Side; theirs: Side; formats: Record<string, string>;
}
interface Side { team_name: string; positions: { position: string; need: number; table: Table | null }[] }

const TONES: Record<string, string> = { green: "#4ecca3", blue: "#3498db", orange: "#ff9800" };
const POS_COLOURS: Record<string, string> = { GK: "#f0c040", DEF: "#4caf50", MID: "#2196f3", FWD: "#e91e63" };
const ACCEPT: Record<string, [string, string]> = { High: ["#1a472a", "#4ecca3"], Medium: ["#4a3728", "#ffa726"], Low: ["#5f2121", "#e74c3c"] };
const WEIGHT_LABELS: [string, string][] = [["w_season", "Season Pts"], ["w_regr", "Regression"], ["w_form", "Form"], ["w_fdr", "FDR Ease"], ["w_minutes", "Minutes"]];
const needColour = (n: number) => (n >= 0.6 ? "#e74c3c" : n <= 0.3 ? "#4ecca3" : "#ffa726");

export default function TradeAnalyzer() {
  const ctxQ = useQuery({ queryKey: ["trades", "context"], queryFn: () => get<Context>("/api/draft/trades/context") });
  return (
    <div className="mx-auto max-w-[1400px] space-y-5">
      <div>
        <h1 className="text-3xl font-bold">Trade Analyzer</h1>
        <p className="text-sm text-muted">Find trades that strengthen your weak positions by targeting undervalued players due for positive regression.</p>
      </div>
      <QueryState q={ctxQ} loading="Reading the league's rosters and trade rules…">{(ctx) => <Page ctx={ctx} />}</QueryState>
    </div>
  );
}

function Page({ ctx }: { ctx: Context }) {
  const [team, setTeam] = useState(ctx.default_team);
  const [types, setTypes] = useState(ctx.default_types);
  const [fdr, setFdr] = useState(ctx.fdr_weeks);
  const [weights, setWeights] = useState(ctx.weights);
  const [tab, setTab] = useState<"Recommended Trades" | "Explore Teams" | "Regression Watch">("Recommended Trades");
  const params = `team_id=${team}&fdr_weeks=${fdr}&` + WEIGHT_LABELS.map(([k]) => `${k}=${weights[k]}`).join("&");
  const q = useQuery({
    queryKey: ["trades", "analysis", params, types],
    queryFn: () => get<Analysis>(`/api/draft/trades/analysis?${params}&types=${types.join(",")}`),
    placeholderData: keepPreviousData,
  });

  return (
    <>
      {ctx.window && (
        <>
          <div className="grid grid-cols-3 gap-3">
            {ctx.window.cards.map((c) => (
              <div key={c.label} className="card items-center text-center">
                <div className="text-xl">{c.icon}</div>
                <div className="font-bold" style={{ color: TONES[c.tone] }}>{c.value}</div>
                <div className="text-sm">{c.label}</div>
                <div className="text-xs text-dim">{c.note}</div>
              </div>
            ))}
          </div>
          {ctx.window.unknown_note && <Caption><Md text={ctx.window.unknown_note} /></Caption>}
        </>
      )}
      <label className="flex w-80 flex-col gap-1 text-sm">
        <span className="text-xs text-muted">Your Team</span>
        <select value={team} onChange={(e) => setTeam(Number(e.target.value))} className="rounded-md border border-border bg-panel px-2 py-1.5">
          {ctx.teams.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
        </select>
      </label>
      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer font-semibold">Filters &amp; Weights</summary>
        <div className="mt-2 flex flex-wrap items-center gap-6">
          <div className="flex items-center gap-2" title="FPL requires both sides to move the same number of players in the same positions — any size is allowed. 3-for-3 is off by default because it finds many more combinations, not because it is disallowed.">
            Trade Types
            {ctx.trade_types.map((t) => (
              <button key={t} onClick={() => setTypes(types.includes(t) ? types.filter((x) => x !== t) : [...types, t])}
                className={`rounded border px-2 py-0.5 text-xs ${types.includes(t) ? "border-accent-alt text-accent-alt" : "border-border text-muted"}`}>{t}</button>
            ))}
          </div>
          <label className="flex items-center gap-2">FDR Lookahead (weeks)
            <input type="number" min={1} max={8} value={fdr} onChange={(e) => setFdr(Number(e.target.value))} className="w-14 rounded border border-border bg-panel px-1" />
          </label>
        </div>
        <div className="mt-3 font-semibold">Trade Value Weights:</div>
        <div className="mt-1 grid grid-cols-5 gap-3">
          {WEIGHT_LABELS.map(([k, label]) => (
            <Weight key={k} label={label} value={weights[k] ?? 0} onChange={(v) => setWeights({ ...weights, [k]: v })} />
          ))}
        </div>
      </details>

      {q.isPending ? (
        <Skeleton label="Searching every trade in the league — about ten seconds cold…" />
      ) : q.isError ? (
        <Notice kind="warning" text={(q.error as Error).message} />
      ) : (
        <>
          {q.data.stats_error && <Notice kind="warning" text={q.data.stats_error} />}
          {q.data.excluded.length > 0 && (
            <Caption>Excluded from trade search — already part of an accepted trade, so a second offer involving them would be invalidated: {q.data.excluded.join(", ")}</Caption>
          )}
          <Profile a={q.data} />
          <div className="flex gap-1 border-b border-border">
            {(["Recommended Trades", "Explore Teams", "Regression Watch"] as const).map((t) => (
              <button key={t} onClick={() => setTab(t)}
                className={`-mb-px border-b-2 px-4 py-2 text-sm ${tab === t ? "border-bad text-text" : "border-transparent text-muted hover:text-text"}`}>{t}</button>
            ))}
          </div>
          {tab === "Recommended Trades" ? (
            q.data.proposals.length ? (
              <div className="space-y-3">
                <Caption>
                  Showing top {q.data.proposals.length} of {q.data.total_found} proposals found. You can have several of these open at once — FPL allows the same player in multiple offers, and accepting one invalidates the others.
                </Caption>
                {q.data.proposals.map((p, i) => <ProposalCard key={i} p={p} />)}
              </div>
            ) : (
              <Notice kind="info" text="No beneficial trade proposals found. Try adjusting the weights or enabling more trade types." />
            )
          ) : tab === "Explore Teams" ? (
            <ExploreTab a={q.data} params={params} />
          ) : (
            <RegressionTab r={q.data.regression} />
          )}
        </>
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
        onMouseUp={() => onChange(v)} onKeyUp={() => onChange(v)} onTouchEnd={() => onChange(v)} className="accent-[#ff4757]" />
    </label>
  );
}

function Profile({ a }: { a: Analysis }) {
  const ch = a.profile.chart;
  const data: Data[] = [
    { type: "bar", name: "Your Team", x: ch.positions, y: ch.mine, marker: { color: "#00ff87" }, text: ch.mine.map(String), textposition: "outside" },
    { type: "bar", name: "League Avg", x: ch.positions, y: ch.league_avg, marker: { color: "#5a0060" }, text: ch.league_avg.map(String), textposition: "outside" },
  ];
  return (
    <section className="space-y-3">
      <SectionTitle>Your Positional Profile</SectionTitle>
      <div className="grid grid-cols-4 gap-3">
        {a.profile.cards.map((c) => (
          <div key={c.position} className="card items-center text-center" style={{ border: `2px solid ${c.flag === "need" ? "#e74c3c" : c.flag === "strength" ? "#4ecca3" : "#444"}` }}>
            <div className="text-xs font-bold" style={{ color: POS_COLOURS[c.position] }}>{c.position}</div>
            <div className="text-2xl font-extrabold text-white">{c.points}</div>
            <div className="text-xs text-[#999]">pts</div>
            <div className="mt-1 text-sm">#{c.rank}/{a.profile.teams} {c.flag === "need" ? "⚠️" : c.flag === "strength" ? "✅" : ""}</div>
          </div>
        ))}
      </div>
      <Chart data={data} layout={{ barmode: "group", title: { text: "Points by Position: You vs League Average" },
        yaxis: { range: [0, Math.max(...ch.mine, ...ch.league_avg, 1) * 1.15] } }} height={400} />
    </section>
  );
}

function ProposalCard({ p }: { p: Proposal }) {
  const [bg, fg] = ACCEPT[p.accept_label] ?? ["#333", "#999"];
  const side = (players: TPlayer[], right: boolean) =>
    players.map((pl) => {
      const gi = pl.gi_minus_xgi;
      return (
        <div key={pl.name} className={`mb-1 rounded-lg bg-[#0d1117] px-2.5 py-2 ${right ? "text-right" : ""}`}>
          <div className="font-bold">{pl.name}</div>
          <div className="text-xs text-[#999]">
            {pl.position} • {pl.team} • Trade Value: {pl.trade_value.toFixed(2)} • Form: {pl.form.toFixed(1)} •{" "}
            <span style={{ color: gi > 0.5 ? "#e74c3c" : gi < -0.5 ? "#4ecca3" : "#999" }}>GI-xGI: {(gi >= 0 ? "+" : "") + gi.toFixed(1)}</span>
          </div>
        </div>
      );
    });
  return (
    <div className="card">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="rounded-full bg-[#0f3460] px-2.5 py-0.5 text-xs font-bold">{p.trade_type}</span>
          <span className="font-bold text-white">Trade with {p.opp_name}</span>
        </div>
        <span className="rounded-full px-2.5 py-0.5 text-xs font-bold" style={{ background: bg, color: fg }}>{p.accept_label} Acceptance</span>
      </div>
      {p.description && <div className="mb-3 border-l-[3px] border-accent-alt bg-[rgba(78,204,163,0.05)] px-2 py-1.5 text-sm italic text-[#b0b0b0]">{p.description}</div>}
      <div className="flex items-start gap-4">
        <div className="flex-1">
          <div className="mb-1.5 text-xs font-bold text-[#e74c3c]">YOU SEND</div>
          {side(p.send, false)}
        </div>
        <div className="self-center text-3xl text-dim">↔</div>
        <div className="flex-1 text-right">
          <div className="mb-1.5 text-xs font-bold text-accent-alt">YOU RECEIVE</div>
          {side(p.receive, true)}
        </div>
      </div>
      <div className="mt-2 border-t border-border pt-2 text-sm text-[#aaa]">
        Fairness: {(p.fairness * 100).toFixed(0)}%
        {p.veto_risk != null && <> • <span style={{ color: p.veto_risk >= 0.2 ? "#e74c3c" : "#ffa726" }}>Veto risk: {(p.veto_risk * 100).toFixed(0)}%</span></>}
        {p.drop_suggestion && <> • <span className="text-[#ffa726]">Drop needed: {p.drop_suggestion}</span></>}
      </div>
    </div>
  );
}

function ExploreTab({ a, params }: { a: Analysis; params: string }) {
  const [opp, setOpp] = useState(a.opponents[0]?.id);
  const q = useQuery({
    queryKey: ["trades", "explore", params, opp],
    queryFn: () => get<Explore>(`/api/draft/trades/explore?${params}&opp_id=${opp}`),
    enabled: opp != null,
  });
  if (!a.opponents.length) return <Notice kind="info" text="No opponent teams found." />;
  return (
    <div className="space-y-3">
      <select value={opp} onChange={(e) => setOpp(Number(e.target.value))} className="rounded-md border border-border bg-panel px-2 py-1.5 text-sm">
        {a.opponents.map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
      </select>
      <QueryState q={q} loading="Comparing squads…">
        {(e) => (
          <div className="grid grid-cols-2 gap-5">
            {([["Your Team", e.mine], ["Opponent", e.theirs]] as const).map(([label, side]) => (
              <div key={label}>
                <div className="mb-2 rounded-lg bg-gradient-to-br from-[#37003c] to-[#5a0060] px-3 py-2 font-bold text-accent">{label}: {side.team_name}</div>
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
