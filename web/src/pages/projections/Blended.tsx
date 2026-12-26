/**
 * The blended board -- the number every other page scores on -- with the
 * sources that produced it on the same row. Ranks (#, Pos RK) arrive taken
 * over the whole board; filters here only narrow, so searching one player
 * never reports him as #1.
 */
import { useMemo, useState } from "react";
import { Link } from "react-router";
import { lastViewedPlayer } from "./Player";
import { useQuery } from "@tanstack/react-query";
import type { Data } from "plotly.js";
import { get, type AgreementChart, type Blended, type Row, type StripChart, type Tile } from "../../lib/api";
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
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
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
              keyColumns: ["Player", "Pos", "Proj", "Next 6"],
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
              // The player you came back from the drill-down to.
              highlight: (row) => row._code != null && String(row._code) === lastViewedPlayer(),
              cell: {
                // The name opens his drill-down, keyed on Player_Code.
                Player: (v, row) =>
                  row._code != null ? (
                    <Link to={`/projections/player/${row._code}`} className="hover:text-accent hover:underline">{String(v)}</Link>
                  ) : String(v),
                ...(hasSparks
                  ? { "Next 6": (_v: unknown, row: Row) => <Sparkline values={sp.series![String(row._pid)] ?? []} lo={sp.lo!} hi={sp.hi!} /> }
                  : {}),
              },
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

      <BoardCharts charts={d.charts} boardSize={board.length} shown={shown} />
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

function BoardCharts({ charts, boardSize, shown }: { charts: Extract<Blended, { status: "ok" }>["charts"]; boardSize: number; shown: Row[] }) {
  // The filter is the only thing React decides: which drawn points to ring.
  const filtered = shown.length > 0 && shown.length < boardSize;
  const ringed = useMemo(
    () => new Set(filtered ? shown.map((r) => Number(r._code)).filter((c) => Number.isFinite(c)) : []),
    [filtered, shown],
  );
  const strips = charts.strips;
  return (
    <section>
      <h5 className="mb-2 mt-4 font-semibold">What the table cannot say</h5>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div>
          <div className="font-semibold">Where the two sources disagree</div>
          <Caption>
            <Md text="One dot per player, on the *if he starts* basis. On the dashed line they agree; **amber** is 1.5+ points apart, which is where the blend is doing real work." />
          </Caption>
          <Agreement chart={charts.agreement} ringed={ringed} />
        </div>
        <div>
          <div className="font-semibold">Is 4.4 good? It depends on the slot</div>
          {strips && (
            <>
              <Caption>
                <Md
                  text={`Every player **at ${strips.start_pct.toFixed(0)}%+ to start**, by position, with the **median** marked. The four pools differ in size and in range, so the same number sits differently in each.${strips.owned.length ? " Your own players sit on their own row above each lane." : ""}`}
                />
              </Caption>
              <Strips chart={strips} ringed={ringed} />
              <div className="mt-1 flex gap-4 text-[0.8em] text-muted">
                {strips.owned.map((o) => (
                  <span key={o.key} className="whitespace-nowrap">
                    <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: o.colour }} />
                    {o.label}
                  </span>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
      <Caption>
        <Md text="Both are drawn from the **whole board** with your current filter ringed, not from the rows left after filtering - a scatter of one club against itself has no diagonal worth reading, and a field re-derived from a selection grades that selection against itself." />
      </Caption>
    </section>
  );
}

function Agreement({ chart, ringed }: { chart: AgreementChart; ringed: Set<number> }) {
  const fig = useMemo(() => {
    if (!chart.ok) return null;
    const hover = "%{text}<br>Rotowire %{x:.2f} · FFP %{y:.2f}<extra></extra>";
    const pts = (rows: typeof chart.points, size: number, color: string): Data => ({
      type: "scatter", mode: "markers", x: rows.map((r) => r.rotowire), y: rows.map((r) => r.ffp),
      text: rows.map((r) => r.player), hovertemplate: hover, marker: { size, color },
    });
    const [dlo, dhi] = chart.diagonal;
    const far = chart.points.filter((p) => p.far);
    const data: Data[] = [
      { type: "scatter", mode: "lines", x: [dlo, dhi], y: [dlo, dhi], hoverinfo: "skip", line: { color: ACCENT_ALT, width: 1.4, dash: "dash" } },
      pts(chart.points.filter((p) => !p.far), 5.5, "#5d5a7a"),
    ];
    if (far.length) data.push(pts(far, 8.5, WARN));
    const ring = chart.points.filter((p) => p.code != null && ringed.has(p.code));
    if (ring.length && ring.length <= 60)
      data.push({
        type: "scatter", mode: "markers", x: ring.map((r) => r.rotowire), y: ring.map((r) => r.ffp),
        text: ring.map((r) => r.player), hovertemplate: "%{text}<extra></extra>",
        marker: { size: 12, color: "rgba(0,0,0,0)", line: { width: 2, color: ACCENT } },
      });
    return {
      data,
      layout: {
        ...COMPACT,
        xaxis: { range: chart.x_range, dtick: chart.dtick, gridcolor: "#2a2a3e", title: { text: "Rotowire — points if he starts", font: { size: 11, color: "#9ca3af" } } },
        yaxis: { range: chart.y_range, dtick: chart.dtick, gridcolor: "#2a2a3e", title: { text: "FFP — points if he starts", font: { size: 11, color: "#9ca3af" } } },
        annotations: [{ x: chart.label_at, y: chart.label_at, text: "they agree", showarrow: false, yshift: 6, font: { color: ACCENT_ALT, size: 10 } }],
      },
    };
  }, [chart, ringed]);
  if (!fig) return <Caption>{chart.ok ? "" : chart.reason}</Caption>;
  return <Chart data={fig.data} layout={fig.layout} height={330} />;
}

function Strips({ chart, ringed }: { chart: StripChart; ringed: Set<number> }) {
  const fig = useMemo(() => {
    const data: Data[] = [];
    const shapes: Partial<Plotly.Shape>[] = [];
    for (const lane of chart.lanes) {
      shapes.push({ type: "line", x0: lane.lo, x1: lane.hi, y0: lane.y, y1: lane.y, layer: "below", line: { color: "#302c48", width: 7 } });
      shapes.push({ type: "line", x0: lane.median, x1: lane.median, y0: lane.y - 0.26, y1: lane.y + 0.26, line: { color: ACCENT_ALT, width: 2 } });
      data.push({
        type: "scatter", mode: "markers", x: lane.points.map((p) => p.proj), y: lane.points.map((p) => p.y),
        text: lane.points.map((p) => p.player), hovertemplate: `%{text}<br>${lane.pos} · %{x:.2f}<extra></extra>`,
        marker: { size: 4, color: "#6f6b90", opacity: 0.55 },
      });
    }
    for (const o of chart.owned)
      data.push({
        type: "scatter", mode: "markers", x: o.points.map((p) => p.proj), y: o.points.map((p) => p.y),
        text: o.points.map((p) => p.player), hovertemplate: `%{text}<br>${o.label} · %{x:.2f}<extra></extra>`,
        marker: { size: 9, color: o.colour, line: { width: 1, color: "#12101e" } },
      });
    const ring = chart.lanes.flatMap((lane) =>
      lane.points.filter((p) => p.code != null && ringed.has(p.code)).map((p) => ({ ...p, y: lane.y })));
    if (ring.length && ring.length <= 25)
      data.push({
        type: "scatter", mode: "markers", x: ring.map((r) => r.proj), y: ring.map((r) => r.y),
        text: ring.map((r) => r.player), hovertemplate: "%{text}<br>%{x:.2f}<extra></extra>",
        marker: { size: 11, symbol: "diamond", color: ACCENT, line: { width: 1, color: "#06220f" } },
      });
    return {
      data,
      layout: {
        ...COMPACT,
        margin: { l: 52, r: 16, t: 16, b: 52 },
        shapes,
        yaxis: { tickvals: chart.lanes.map((l) => l.y), ticktext: chart.lanes.map((l) => l.label), showgrid: false, range: [0.45, chart.lanes.length + 0.55] as [number, number], tickfont: { color: "#e0e0e0", size: 11 } },
        xaxis: { rangemode: "tozero" as const, gridcolor: "#2a2a3e", title: { text: "Proj — expected points this gameweek", font: { size: 11, color: "#9ca3af" } } },
      },
    };
  }, [chart, ringed]);
  return <Chart data={fig.data} layout={fig.layout} height={330} />;
}
