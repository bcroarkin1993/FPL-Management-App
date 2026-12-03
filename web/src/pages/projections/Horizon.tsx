/**
 * FFP's forecasts for the next six gameweeks as a player x gameweek grid. The
 * first column is the engine's blend -- the Blended board's number -- and the
 * rest are FFP's own. The server ranks (# on the sorted column, Pos RK on the
 * window Total) and fixes one colour range across every week before any
 * filter; changing the window or the sort refetches, filtering never does.
 */
import { useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { get, type HorizonData, type Row } from "../../lib/api";
import { nameMatches, uniqueSorted } from "../../lib/search";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, Segmented } from "../../components/ui";
import { ACCENT_FFP, Chips, SourceBanner } from "./Sources";

export default function HorizonView() {
  const [weeks, setWeeks] = useState(0);
  const [sort, setSort] = useState("Total");
  const [desc, setDesc] = useState(true);
  const q = useQuery({
    queryKey: ["hub", "horizon", weeks, sort, desc],
    queryFn: () => get<HorizonData>(`/api/projections/horizon?weeks=${weeks}&sort=${encodeURIComponent(sort)}&desc=${desc}`),
    placeholderData: keepPreviousData,
  });
  return (
    <QueryState q={q} loading="Laying out six gameweeks of forecasts…">
      {(d) => (
        <>
          <SourceBanner
            name="Fantasy Football Pundit — multi-gameweek forecasts"
            description="Expected points per gameweek for the next six gameweeks, with each week's fixture."
            accent={ACCENT_FFP}
            url={d.source_url}
            updated={d.updated}
          />
          {d.status !== "ok" ? (
            <Notice kind="warning" text={d.message} />
          ) : (
            <Grid d={d} setWeeks={setWeeks} setSort={setSort} desc={desc} setDesc={setDesc} />
          )}
        </>
      )}
    </QueryState>
  );
}

function Grid({ d, setWeeks, setSort, desc, setDesc }: {
  d: Extract<HorizonData, { status: "ok" }>;
  setWeeks: (n: number) => void;
  setSort: (s: string) => void;
  desc: boolean;
  setDesc: (b: boolean) => void;
}) {
  const [view, setView] = useState<"Points" | "Fixtures">("Points");
  const [search, setSearch] = useState("");
  const [positions, setPositions] = useState<string[]>([]);
  const [teams, setTeams] = useState<string[]>([]);
  const max = d.gameweeks.length;
  const labels = d.label_cols;

  // The two views come back in the same row order, so the fixture rows borrow
  // the legal name for searching and carry each week's FDR to colour by.
  const fixtureRows = useMemo(
    () =>
      d.fixtures.rows.map((r, i) => {
        const extra: Row = { _search_name: d.points.rows[i]?._search_name ?? "" };
        for (const c of labels) extra[`_fdr_${c}`] = d.fdr[c]?.[i] ?? null;
        return { ...r, ...extra };
      }),
    [d, labels],
  );
  const keep = (r: Row) =>
    nameMatches(r, search) &&
    (!positions.length || positions.includes(String(r.Pos))) &&
    (!teams.length || teams.includes(String(r.Team)));
  const points = d.points.rows.filter(keep);
  const fixtures = fixtureRows.filter(keep);
  const one = (v: number) => v.toFixed(1);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-5 text-sm">
        {max > 2 && (
          <label className="flex items-center gap-2 text-muted" title="How far ahead to show. The total is over exactly these weeks.">
            Gameweeks <span className="text-text">{d.weeks}</span>
            <input type="range" min={2} max={max} value={d.weeks} onChange={(e) => setWeeks(Number(e.target.value))} className="accent-[#ff4757]" />
          </label>
        )}
        <Segmented options={["Points", "Fixtures"] as const} value={view} onChange={setView} />
        <select value={d.sort} onChange={(e) => setSort(e.target.value)} className="rounded-md border border-border bg-panel px-2 py-1">
          {["Total", ...labels].map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
        <select value={desc ? "Highest first" : "Lowest first"} onChange={(e) => setDesc(e.target.value === "Highest first")} className="rounded-md border border-border bg-panel px-2 py-1">
          <option>Highest first</option>
          <option>Lowest first</option>
        </select>
      </div>
      <div className="flex flex-wrap items-center gap-4 text-sm">
        <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search by name — e.g. Salah" className="w-56 rounded-md border border-border bg-panel px-2 py-1.5" />
        <Chips options={uniqueSorted(d.points.rows, "Pos")} value={positions} onChange={setPositions} />
        <Chips options={uniqueSorted(d.points.rows, "Team")} value={teams} onChange={setTeams} />
      </div>

      <h4 className="text-lg font-semibold">
        GW{d.shown[0]}–GW{d.shown[d.shown.length - 1]} {view === "Points" ? "expected points" : "fixtures"}
      </h4>
      {points.length === 0 ? (
        <Notice kind="info" text="No players match those filters." />
      ) : view === "Points" ? (
        <StyledTable
          table={{ columns: d.points.columns, rows: points }}
          opts={{
            positive: [...labels, "Total"],
            range: d.span ? Object.fromEntries(labels.map((c) => [c, d.span!])) : undefined,
            limit: 300,
            maxHeight: 640,
            sortable: false,
            format: { ...Object.fromEntries(labels.map((c) => [c, one])), Total: one, "#": (v) => v.toFixed(0), "Pos RK": (v) => v.toFixed(0) },
          }}
        />
      ) : (
        <>
          <StyledTable
            table={{ columns: d.fixtures.columns, rows: fixtures }}
            opts={{
              positive: ["Total"],
              negative: [...labels, "Avg FDR"],
              colourBy: Object.fromEntries(labels.map((c) => [c, `_fdr_${c}`])),
              range: { ...Object.fromEntries(labels.map((c) => [c, [1, 5] as [number, number]])), "Avg FDR": [1, 5] },
              limit: 300,
              maxHeight: 640,
              sortable: false,
              format: { Total: one, "Avg FDR": (v) => v.toFixed(2), "#": (v) => v.toFixed(0), "Pos RK": (v) => v.toFixed(0) },
            }}
          />
          <Caption>
            <Md text="Each cell is the opponent, **H** home or **a** away, then FFP's own fixture difficulty — 1 easiest, 5 hardest, green to red. **—** is a blank gameweek; **×2** a double. **Total** is the same projected points as the Points view, and rows keep the order set above, so the two views read against each other line for line." />
          </Caption>
        </>
      )}
      <Caption>
        <Md text={[`Showing ${Math.min(points.length, 300)} of ${points.length} players.`, ...d.caption].join(" ")} />
      </Caption>
    </div>
  );
}
