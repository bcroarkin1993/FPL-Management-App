/**
 * Price Changes -- who FPL's own model has closest to a rise or fall, what
 * that does to your squad, and the season so far. Ordered by what a manager
 * can still act on: everything below the watchlist has already happened.
 * From fpl/price_changes_service, the module the legacy page renders from.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import Chart from "../../components/Chart";
import { Caption, Md, QueryState, SectionTitle } from "../../components/ui";

interface Watch { code: number; name: string; team: string; pos: string; price: string; pct: number | null; pct_text: string; width: number; rising: boolean; momentum: string; state: string; flag: { text: string; title: string } | null }
interface Change { name: string; team: string; pos: string; price: string; change: string }
interface Page {
  exposure: { rising: number; falling: number; tracked: number; near: Watch[] } | null;
  value: { value: number; bank: number; delta: number; first_gw: number; history: { event: number; squad: number; bank: number }[] } | null;
  watch: { risers: Watch[]; fallers: Watch[]; locked: number; calibrating: number } | null;
  gw: { risers: Change[]; fallers: Change[] };
  season: { risers: Table; fallers: Table };
  activity: { in: Table; out: Table };
}

const RISE = "#00ff87";
const FALL = "#ff4757";

function Stat({ value, label, colour = "#e0e0e0" }: { value: string | number; label: string; colour?: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel px-4 py-3">
      <div className="text-2xl font-bold" style={{ color: colour }}>{value}</div>
      <div className="text-xs text-muted">{label}</div>
    </div>
  );
}

/** One player: name, price, a bar to FPL's 100% threshold, and any flag that
 *  makes the bare percentage misleading. */
function WatchRow({ r }: { r: Watch }) {
  const colour = r.rising ? RISE : FALL;
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_3.5rem_6rem_3.5rem_4rem] items-center gap-2 border-b border-border/60 px-2 py-1.5 text-sm last:border-0">
      <div className="min-w-0 truncate">
        <b>{r.name}</b> <span className="text-xs text-muted">{r.team} · {r.pos}</span>
        {r.flag && <span title={r.flag.title} className="ml-1.5 cursor-help rounded border border-[#f1c40f]/60 px-1 text-[10px] font-semibold text-[#f1c40f]">{r.flag.text}</span>}
      </div>
      <span className="text-right text-muted">{r.price}</span>
      <span className="h-2 overflow-hidden rounded bg-[#2a2a40]"><span className="block h-full rounded" style={{ width: `${r.width}%`, background: colour }} /></span>
      <span className="text-right font-semibold" style={{ color: colour }}>{r.pct_text}</span>
      <span className="text-right text-xs text-muted" title="Net transfers an hour">{r.momentum}</span>
    </div>
  );
}

function WatchList({ title, rows, empty }: { title: string; rows: Watch[]; empty: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel">
      <div className="border-b border-border px-3 py-2 text-sm font-semibold">{title}</div>
      {rows.length ? rows.map((r) => <WatchRow key={r.code} r={r} />) : <div className="px-3 py-3 text-sm text-muted">{empty}</div>}
    </div>
  );
}

function ChangeList({ title, rows, rise }: { title: string; rows: Change[]; rise: boolean }) {
  return (
    <div className="rounded-lg border border-border bg-panel">
      <div className="border-b border-border px-3 py-2 text-sm font-semibold">{title} <span className="text-muted">({rows.length})</span></div>
      <div className="max-h-80 overflow-auto">
        {rows.length ? rows.map((r, i) => (
          <div key={i} className="flex items-center gap-2 border-b border-border/60 px-3 py-1.5 text-sm last:border-0">
            <b className="min-w-0 flex-1 truncate">{r.name}</b><span className="text-xs text-muted">{r.team} · {r.pos}</span>
            <span className="w-14 text-right text-muted">{r.price}</span>
            <span className="w-14 text-right font-semibold" style={{ color: rise ? RISE : FALL }}>{r.change}</span>
          </div>
        )) : <div className="px-3 py-3 text-sm text-muted">No {rise ? "risers" : "fallers"} this gameweek yet.</div>}
      </div>
    </div>
  );
}

export default function PriceChanges() {
  const q = useQuery({ queryKey: ["prices", "page"], queryFn: () => get<Page>("/api/fpl/prices/page") });
  const [n, setN] = useState(10);
  return (
    <div className="mx-auto max-w-[1400px] space-y-5">
      <div>
        <h1 className="text-3xl font-bold">💰 Price Changes</h1>
        <p className="text-sm text-muted">Who FPL's own model has closest to a rise or fall, what it does to your squad, and the season so far.</p>
      </div>
      <QueryState q={q} loading="Loading prices…">{(p) => (
        <>
          {(p.exposure || p.value) && (
            <div className="grid gap-4 lg:grid-cols-2">
              {p.exposure && (
                <div className="space-y-2">
                  <SectionTitle>Your squad tonight</SectionTitle>
                  <div className="grid grid-cols-3 gap-2">
                    <Stat value={p.exposure.rising} label="past the rise threshold" colour={RISE} />
                    <Stat value={p.exposure.falling} label="past the fall threshold" colour={FALL} />
                    <Stat value={p.exposure.tracked} label="squad players tracked" />
                  </div>
                  <WatchList title="Your six closest to a change" rows={p.exposure.near} empty="FPL is not publishing price-change progress for your squad." />
                  <Caption>Nearest a change first, not only those past the threshold. A <b>fall</b> takes £0.1m off your squad value; a rise on a player you already own is free. Selling prices need FPL sign-in (League Setup).</Caption>
                </div>
              )}
              {p.value && (
                <div className="space-y-2">
                  <SectionTitle>Your team value</SectionTitle>
                  <div className="grid grid-cols-3 gap-2">
                    <Stat value={`£${p.value.value.toFixed(1)}m`} label="squad value" />
                    <Stat value={`£${p.value.bank.toFixed(1)}m`} label="in the bank" />
                    <Stat value={`${p.value.delta >= 0 ? "+" : ""}£${p.value.delta.toFixed(1)}m`} label={`since GW${p.value.first_gw}`} colour={p.value.delta >= 0 ? RISE : FALL} />
                  </div>
                  <Chart height={250} modebar={false} data={[
                    { x: p.value.history.map((h) => h.event), y: p.value.history.map((h) => h.squad), name: "Squad value", type: "scatter", mode: "lines+markers", line: { color: RISE, width: 2 }, hovertemplate: "GW%{x}<br>Squad value £%{y:.1f}m<extra></extra>" },
                    { x: p.value.history.map((h) => h.event), y: p.value.history.map((h) => h.bank), name: "In the bank", type: "scatter", mode: "lines+markers", yaxis: "y2", line: { color: "#6CABDD", width: 2, dash: "dot" }, hovertemplate: "GW%{x}<br>Bank £%{y:.1f}m<extra></extra>" },
                  ]} layout={{ margin: { l: 70, r: 60, t: 10, b: 40 }, legend: { orientation: "h", y: 1.12, x: 0 }, hovermode: "x unified", xaxis: { title: { text: "Gameweek" }, dtick: 1 },
                    // Value sits near £100m and the bank near £0-2m: on one axis both lines are flat.
                    yaxis: { title: { text: "Squad value £m", font: { color: RISE }, standoff: 10 }, tickformat: ".1f", automargin: true },
                    yaxis2: { title: { text: "Bank £m", font: { color: "#6CABDD" }, standoff: 10 }, automargin: true, overlaying: "y", side: "right", showgrid: false, rangemode: "tozero", tickformat: ".1f" } }} />
                  <Caption>FPL's own two figures, each on its own axis (left, right) and not summed: whether squad value already includes the bank depends on whose convention you read.</Caption>
                </div>
              )}
            </div>
          )}

          <div className="space-y-2">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <SectionTitle>Closest to a change</SectionTitle>
              <label className="flex items-center gap-2 text-xs text-muted">Show <input type="range" min={5} max={25} value={n} onChange={(e) => setN(Number(e.target.value))} className="accent-[#ff4757]" /> <span className="w-5 text-text">{n}</span></label>
            </div>
            {!p.watch ? <Caption>FPL is not publishing price-change progress right now.</Caption> : (
              <>
                <div className="grid gap-4 lg:grid-cols-2">
                  <WatchList title="Heading for a rise" rows={p.watch.risers.slice(0, n)} empty="Nobody rising." />
                  <WatchList title="Heading for a fall" rows={p.watch.fallers.slice(0, n)} empty="Nobody falling." />
                </div>
                <Caption><Md text={`**100% is the threshold**: FPL's own published progress, not our estimate. The figure on the right is net transfers an hour, which says whether a player is accelerating or stalling; it is not turned into a countdown, because FPL does not say what 100% is worth in transfers.${p.watch.locked ? ` ${p.watch.locked} player${p.watch.locked === 1 ? " is" : "s are"} **LOCKED**: already changed today, so cannot move again until tomorrow.` : ""}${p.watch.calibrating ? ` ${p.watch.calibrating} **CALIBRATING**, where FPL says its figure is not yet settled.` : ""}`} /></Caption>
              </>
            )}
          </div>

          <div className="space-y-2">
            <SectionTitle>This gameweek's changes</SectionTitle>
            <div className="grid gap-4 lg:grid-cols-2">
              <ChangeList title="Risers" rows={p.gw.risers} rise />
              <ChangeList title="Fallers" rows={p.gw.fallers} rise={false} />
            </div>
          </div>

          <div className="space-y-2">
            <SectionTitle>Season so far</SectionTitle>
            <div className="grid gap-4 lg:grid-cols-2">
              <div><div className="mb-1 text-sm font-semibold">Biggest risers</div><StyledTable table={p.season.risers} opts={{ maxHeight: 460 }} /></div>
              <div><div className="mb-1 text-sm font-semibold">Biggest fallers</div><StyledTable table={p.season.fallers} opts={{ maxHeight: 460 }} /></div>
            </div>
          </div>

          <div className="space-y-2">
            <SectionTitle>Transfers this gameweek</SectionTitle>
            <div className="grid gap-4 lg:grid-cols-2">
              <div><div className="mb-1 text-sm font-semibold">Most transferred in</div><StyledTable table={p.activity.in} opts={{ maxHeight: 460 }} /></div>
              <div><div className="mb-1 text-sm font-semibold">Most transferred out</div><StyledTable table={p.activity.out} opts={{ maxHeight: 460 }} /></div>
            </div>
            <Caption>Net transfers drive FPL's progress figure above, which is the better guide to who moves next.</Caption>
          </div>
        </>
      )}</QueryState>
    </div>
  );
}
