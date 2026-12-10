/**
 * The blended board -- the number every other page scores on -- with the
 * sources that produced it on the same row. Ranks (#, Pos RK) arrive taken
 * over the whole board; filters here only narrow, so searching one player
 * never reports him as #1.
 */
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { Data } from "plotly.js";
import { get, type Blended, type Row, type Tile } from "../../lib/api";
import { nameMatches, uniqueSorted } from "../../lib/search";
import StyledTable from "../../components/StyledTable";
import Sparkline from "../../components/Sparkline";
import Chart from "../../components/Chart";
import { Caption, Md, Notice, QueryState } from "../../components/ui";

const ACCENT = "#00ff87";
const ACCENT_ALT = "#4ecca3";
const WARN = "#ffa502";
const BAD = "#ff4757";
const TONE: Record<string, string> = { bad: BAD, warn: WARN, ok: ACCENT };

export default function BlendedView() {
  const q = useQuery({ queryKey: ["hub", "blended"], queryFn: () => get<Blended>("/api/projections/blended") });
  return (
    <QueryState q={q} loading="Blending every source over the whole player pool…">
      {(d) => (d.status !== "ok" ? <Notice kind="warning" text={d.message} /> : <Board d={d} />)}
    </QueryState>
  );
}

function TileCard({ t }: { t: Tile }) {
  return (
    <div className="card">
      <div className="eyebrow">{t.label}</div>
      {!t.ok ? (
        <>
          <div className="text-[1.05em] font-bold text-muted">Not available</div>
          <div className="mt-1 text-sm text-muted">{t.reason}</div>
        </>
      ) : (
        <>
          <div className="text-lg font-bold leading-tight">
            {t.label === "Model trust" ? (
              <>
                <span style={{ color: t.value >= 0 ? ACCENT : BAD }}>{t.value.toFixed(0)}%</span>
                <span className="text-[0.68em] font-semibold text-muted"> of the way to perfect</span>
              </>
            ) : (
              <>
                {t.player}{" "}
                <span style={{ color: t.label === "Top of the board" ? ACCENT : WARN }}>
                  {t.label === "Top of the board" ? "" : "±"}
                  {t.value.toFixed(2)}
                </span>
              </>
            )}
          </div>
          <div className="mt-1 text-sm text-muted">{t.note}</div>
        </>
      )}
    </div>
  );
}

function Board({ d }: { d: Extract<Blended, { status: "ok" }> }) {
  const [search, setSearch] = useState("");
  const [positions, setPositions] = useState<string[]>([]);
  const [teams, setTeams] = useState<string[]>([]);
  const [disagree, setDisagree] = useState(false);
  const [showDetail, setShowDetail] = useState(false);

  const board = d.board.rows;
  const shown = useMemo(
    () =>
      board.filter(
        (r) =>
          nameMatches(r, search) &&
          (!positions.length || positions.includes(String(r.Pos))) &&
          (!teams.length || teams.includes(String(r.Team))) &&
          (!disagree || Number(r.Spread ?? 0) >= 1.5),
      ),
    [board, search, positions, teams, disagree],
  );
  const sp = d.sparklines;
  const hasSparks = !!sp.series && Object.keys(sp.series).length > 0;
  const table = useMemo(
    () => ({
      columns: hasSparks ? [...d.board.columns, "Next 6"] : d.board.columns,
      rows: shown.map((r) => ({ ...r, "Next 6": null })),
    }),
    [d.board.columns, shown, hasSparks],
  );

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-4">
        {d.tiles.map((t) => (
          <TileCard key={t.label} t={t} />
        ))}
      </div>

      {d.health && (
        <div className="card !py-2">
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[0.84em] text-muted">
            <span className="whitespace-nowrap font-bold" style={{ color: TONE[d.health.tone] }}>
              ● {d.health.verdict}
            </span>
            {d.health.segments.map((s) => (
              <span key={s.short} className="whitespace-nowrap">
                <span className="text-rule">│ </span>
                <b className="text-text">{s.short}</b> {s.weight}{" "}
                <span style={{ color: s.kind === "down" ? BAD : s.kind === "note" ? WARN : undefined }}>{s.text}</span>
              </span>
            ))}
            <button onClick={() => setShowDetail((v) => !v)} className="ml-auto text-xs text-accent-alt hover:underline">
              {showDetail ? "Hide" : "Source detail"}
            </button>
          </div>
        </div>
      )}
      {showDetail && (
        <div>
          <StyledTable table={d.sources} opts={{ sortable: false, left: ["Source", "Status", "Updated"] }} />
          <Caption>
            <Md text="Weight is each source's share of the blend where it prices a player; weights are renormalised over whichever sources are actually available, so a missing source does not shrink the projection. FPL's own expected points fills only players nobody else priced. **The projected XIs carry no points and no weight** - they decide *who starts*. Where they agree they decide it; **where they disagree, neither does** - the player keeps FFP's own start probability." />
          </Caption>
        </div>
      )}

      <div>
        <h4 className="text-lg font-semibold">GW{d.gameweek} Blended Projections</h4>
        <Caption>
          <Md text="**Proj** is expected points - what he is worth allowing for the chance he does not start. **If Starts** is the same projection assuming he does. **Spread** is the gap between the sources: a large one means they disagree about this player, not that he is a bad pick." />
        </Caption>
      </div>

      <div className="flex flex-wrap items-end gap-3 text-sm">
        <input
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search player — e.g. Mbeumo"
          className="w-64 rounded-md border border-border bg-panel px-2 py-1.5"
        />
        <Multi label="Position" options={["G", "D", "M", "F"]} value={positions} onChange={setPositions} />
        <Multi label="Team" options={uniqueSorted(board, "Team")} value={teams} onChange={setTeams} />
        <label className="flex items-center gap-1.5 text-muted" title="Where Rotowire and FFP are far apart the blend is doing real work.">
          <input type="checkbox" checked={disagree} onChange={(e) => setDisagree(e.target.checked)} className="accent-[#ff4757]" />
          Only where sources disagree by 1.5+
        </label>
      </div>

      {shown.length === 0 ? (
        <Notice kind="info" text="No players match those filters." />
      ) : (
        <>
          <StyledTable
            table={table}
            opts={{
              positive: ["Proj", "If Starts"],
              negative: ["Spread"],
              limit: 300,
              maxHeight: 600,
              format: {
                "#": (v) => v.toFixed(0),
                "Pos RK": (v) => v.toFixed(0),
                Proj: (v) => v.toFixed(2),
                "If Starts": (v) => v.toFixed(2),
                "Start %": (v) => `${v.toFixed(0)}%`,
                Rotowire: (v) => v.toFixed(2),
                FFP: (v) => v.toFixed(2),
                Spread: (v) => v.toFixed(2),
              },
              cell: hasSparks
                ? { "Next 6": (_v, row) => <Sparkline values={sp.series![String(row._pid)] ?? []} lo={sp.lo!} hi={sp.hi!} /> }
                : undefined,
            }}
          />
          <Caption>
            <Md
              text={
                `Showing ${Math.min(shown.length, 300)} of ${shown.length} projected players. **#** is his rank on **Proj** across the whole board and **Pos RK** his rank among every player at his position, both league-wide - neither changes when you filter. The per-source columns are on the *if he starts* basis, so they are directly comparable with each other and with **If Starts**.` +
                (hasSparks
                  ? " **Next 6** is his forecast over the next six gameweeks, on one scale for the whole board, so two lines are comparable. Its first point is the **Proj** on the same row."
                  : "")
              }
            />
          </Caption>
        </>
      )}

      <BoardCharts board={board} shown={shown} owned={d.owned} startPct={d.expected_to_start_pct} />
    </div>
  );
}

function Multi({ label, options, value, onChange }: { label: string; options: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <div className="flex flex-wrap items-center gap-1">
      <span className="mr-1 text-muted">{label}</span>
      {options.map((o) => {
        const on = value.includes(o);
        return (
          <button
            key={o}
            onClick={() => onChange(on ? value.filter((x) => x !== o) : [...value, o])}
            className={`rounded border px-1.5 py-0.5 text-xs ${on ? "border-accent-alt text-accent-alt" : "border-border text-muted hover:text-text"}`}
          >
            {o}
          </button>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Two charts, drawn from the whole board with the current filter ringed
// ---------------------------------------------------------------------------
const COMPACT = {
  height: 330,
  title: { text: "" },
  margin: { l: 62, r: 16, t: 16, b: 52 },
  font: { color: "#e0e0e0", size: 11 },
  showlegend: false,
};

function BoardCharts({ board, shown, owned, startPct }: { board: Row[]; shown: Row[]; owned: Extract<Blended, { status: "ok" }>["owned"]; startPct: number }) {
  const filtered = shown.length > 0 && shown.length < board.length;
  return (
    <section>
      <h5 className="mb-2 mt-4 font-semibold">What the table cannot say</h5>
      <div className="grid grid-cols-2 gap-6">
        <div>
          <div className="font-semibold">Where the two sources disagree</div>
          <Caption>
            <Md text="One dot per player, on the *if he starts* basis. On the dashed line they agree; **amber** is 1.5+ points apart, which is where the blend is doing real work." />
          </Caption>
          <Agreement board={board} shown={filtered ? shown : []} />
        </div>
        <div>
          <div className="font-semibold">Is 4.4 good? It depends on the slot</div>
          <Caption>
            <Md
              text={`Every player **at ${startPct.toFixed(0)}%+ to start**, by position, with the **median** marked. The four pools differ in size and in range, so the same number sits differently in each.${owned.some((o) => o.codes.length) ? " Your own players sit on their own row above each lane." : ""}`}
            />
          </Caption>
          <Strips board={board} shown={filtered ? shown : []} owned={owned} startPct={startPct} />
          <div className="mt-1 flex gap-4 text-[0.8em] text-muted">
            {owned.filter((o) => o.codes.length).map((o) => (
              <span key={o.key} className="whitespace-nowrap">
                <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: o.colour }} />
                {o.label}
              </span>
            ))}
          </div>
        </div>
      </div>
      <Caption>
        <Md text="Both are drawn from the **whole board** with your current filter ringed, not from the rows left after filtering - a scatter of one club against itself has no diagonal worth reading, and a field re-derived from a selection grades that selection against itself." />
      </Caption>
    </section>
  );
}

const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);

function Agreement({ board, shown }: { board: Row[]; shown: Row[] }) {
  const fig = useMemo(() => {
    const both = board.filter((r) => num(r.Rotowire) != null && num(r.FFP) != null);
    if (both.length < 10) return null;
    const xs = both.map((r) => r.Rotowire as number);
    const ys = both.map((r) => r.FFP as number);
    const pad = (a: number[]) => (Math.max(...a) - Math.min(...a)) * 0.05 || 0.5;
    const [xlo, xhi] = [Math.min(...xs) - pad(xs), Math.max(...xs) + pad(xs)];
    const [ylo, yhi] = [Math.min(...ys) - pad(ys), Math.max(...ys) + pad(ys)];
    const [dlo, dhi] = [Math.min(xlo, ylo), Math.max(xhi, yhi)];
    const far = both.filter((r) => Math.abs((r.Rotowire as number) - (r.FFP as number)) >= 1.5);
    const near = both.filter((r) => Math.abs((r.Rotowire as number) - (r.FFP as number)) < 1.5);
    const hover = "%{text}<br>Rotowire %{x:.2f} · FFP %{y:.2f}<extra></extra>";
    const pts = (rows: Row[], size: number, color: string): Data => ({
      type: "scatter", mode: "markers", x: rows.map((r) => r.Rotowire as number), y: rows.map((r) => r.FFP as number),
      text: rows.map((r) => String(r.Player)), hovertemplate: hover, marker: { size, color },
    });
    const data: Data[] = [
      { type: "scatter", mode: "lines", x: [dlo, dhi], y: [dlo, dhi], hoverinfo: "skip", line: { color: ACCENT_ALT, width: 1.4, dash: "dash" } },
      pts(near, 5.5, "#5d5a7a"),
    ];
    if (far.length) data.push(pts(far, 8.5, WARN));
    const ring = shown.filter((r) => num(r.Rotowire) != null && num(r.FFP) != null);
    if (ring.length && ring.length <= 60)
      data.push({
        type: "scatter", mode: "markers", x: ring.map((r) => r.Rotowire as number), y: ring.map((r) => r.FFP as number),
        text: ring.map((r) => String(r.Player)), hovertemplate: "%{text}<extra></extra>",
        marker: { size: 12, color: "rgba(0,0,0,0)", line: { width: 2, color: ACCENT } },
      });
    const span = dhi - dlo;
    const step = span <= 8 ? 1 : 2;
    const at = Math.min(xhi, yhi) - span * 0.06;
    return {
      data,
      layout: {
        ...COMPACT,
        xaxis: { range: [xlo, xhi] as [number, number], dtick: step, gridcolor: "#2a2a3e", title: { text: "Rotowire — points if he starts", font: { size: 11, color: "#9ca3af" } } },
        yaxis: { range: [ylo, yhi] as [number, number], dtick: step, gridcolor: "#2a2a3e", title: { text: "FFP — points if he starts", font: { size: 11, color: "#9ca3af" } } },
        annotations: [{ x: at, y: at, text: "they agree", showarrow: false, yshift: 6, font: { color: ACCENT_ALT, size: 10 } }],
      },
    };
  }, [board, shown]);
  if (!fig) return <Caption>Too few players are priced by both sources to compare them this gameweek.</Caption>;
  return <Chart data={fig.data} layout={fig.layout} height={330} />;
}

/** Seeded jitter, so the cloud does not reshuffle on every keystroke. */
function seeded(seed: number) {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) % 4294967296;
    return s / 4294967296;
  };
}

function Strips({ board, shown, owned, startPct }: { board: Row[]; shown: Row[]; owned: Extract<Blended, { status: "ok" }>["owned"]; startPct: number }) {
  const fig = useMemo(() => {
    // The field a number is read against: players at 50%+ to start. `Proj > 0`
    // is the wrong test -- a 2% starter off a 4.0 projection scores 0.08.
    const field = board.filter((r) => Number(r["Start %"] ?? 0) >= startPct);
    const order = ["G", "D", "M", "F"].filter((p) => field.some((r) => r.Pos === p));
    if (!order.length) return null;
    const lane = Object.fromEntries(order.map((p, i) => [p, order.length - i]));
    const rnd = seeded(0);
    const data: Data[] = [];
    const shapes: Partial<Plotly.Shape>[] = [];
    const ticks: number[] = [];
    const labels: string[] = [];
    for (const pos of order) {
      const rows = field.filter((r) => r.Pos === pos && num(r.Proj) != null);
      if (!rows.length) continue;
      const vals = rows.map((r) => r.Proj as number);
      const y0 = lane[pos]!;
      const sorted = [...vals].sort((a, b) => a - b);
      const mid = sorted.length % 2 ? sorted[(sorted.length - 1) / 2]! : (sorted[sorted.length / 2 - 1]! + sorted[sorted.length / 2]!) / 2;
      shapes.push({ type: "line", x0: Math.min(...vals), x1: Math.max(...vals), y0, y1: y0, layer: "below", line: { color: "#302c48", width: 7 } });
      shapes.push({ type: "line", x0: mid, x1: mid, y0: y0 - 0.26, y1: y0 + 0.26, line: { color: ACCENT_ALT, width: 2 } });
      data.push({
        type: "scatter", mode: "markers", x: vals, y: vals.map(() => y0 + (rnd() * 0.4 - 0.2)),
        text: rows.map((r) => String(r.Player)), hovertemplate: `%{text}<br>${pos} · %{x:.2f}<extra></extra>`,
        marker: { size: 4, color: "#6f6b90", opacity: 0.55 },
      });
      ticks.push(y0);
      labels.push(`${pos} · ${vals.length}`);
    }
    for (const o of owned) {
      const codes = new Set(o.codes);
      const mine = field.filter((r) => codes.has(Number(r._code)) && lane[String(r.Pos)] != null);
      if (!mine.length) continue;
      data.push({
        type: "scatter", mode: "markers", x: mine.map((r) => r.Proj as number), y: mine.map((r) => lane[String(r.Pos)]! + 0.3),
        text: mine.map((r) => String(r.Player)), hovertemplate: `%{text}<br>${o.label} · %{x:.2f}<extra></extra>`,
        marker: { size: 9, color: o.colour, line: { width: 1, color: "#12101e" } },
      });
    }
    const ring = shown.filter((r) => num(r.Proj) != null && lane[String(r.Pos)] != null);
    if (ring.length && ring.length <= 25)
      data.push({
        type: "scatter", mode: "markers", x: ring.map((r) => r.Proj as number), y: ring.map((r) => lane[String(r.Pos)]!),
        text: ring.map((r) => String(r.Player)), hovertemplate: "%{text}<br>%{x:.2f}<extra></extra>",
        marker: { size: 11, symbol: "diamond", color: ACCENT, line: { width: 1, color: "#06220f" } },
      });
    return {
      data,
      layout: {
        ...COMPACT,
        margin: { l: 52, r: 16, t: 16, b: 52 },
        shapes,
        yaxis: { tickvals: ticks, ticktext: labels, showgrid: false, range: [0.45, order.length + 0.55] as [number, number], tickfont: { color: "#e0e0e0", size: 11 } },
        xaxis: { rangemode: "tozero" as const, gridcolor: "#2a2a3e", title: { text: "Proj — expected points this gameweek", font: { size: 11, color: "#9ca3af" } } },
      },
    };
  }, [board, shown, owned, startPct]);
  if (!fig) return null;
  return <Chart data={fig.data} layout={fig.layout} height={330} />;
}
