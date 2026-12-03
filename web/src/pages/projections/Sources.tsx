/** The two sources behind the blend, each on its own terms: Rotowire's weekly
 *  rankings table and Fantasy Football Pundit's player data. */
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type FfpTab, type RotowireTab } from "../../lib/api";
import { lastUpdated } from "../../lib/format";
import { nameMatches, uniqueSorted } from "../../lib/search";
import StyledTable, { pyFormats } from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState } from "../../components/ui";

export const ACCENT_ROTOWIRE = "#38bdf8";
export const ACCENT_FFP = "#fbbf24";

export function SourceBanner({ name, description, accent, url, updated }: {
  name: string; description: string; accent: string; url?: string | null; updated?: string | null;
}) {
  return (
    <div className="card mb-3 !py-2.5" style={{ borderLeft: `4px solid ${accent}` }}>
      <div className="eyebrow">Data source</div>
      <div className="font-bold">
        {url ? (
          <a href={url} target="_blank" rel="noreferrer" style={{ color: accent }}>
            {name}
          </a>
        ) : (
          name
        )}
      </div>
      <div className="text-sm text-muted">{description}</div>
      {updated && <div className="text-sm text-muted">Updated {lastUpdated(updated)}</div>}
    </div>
  );
}

export function Chips({ options, value, onChange }: { options: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <div className="flex flex-wrap gap-1">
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

export function RotowireView() {
  const q = useQuery({ queryKey: ["hub", "rotowire"], queryFn: () => get<RotowireTab>("/api/projections/rotowire") });
  return (
    <QueryState q={q} loading="Loading Rotowire…">
      {(d) => (
        <>
          <SourceBanner
            name="Rotowire"
            description="Weekly gameweek projections based on expert analysis, matchups, and form."
            accent={ACCENT_ROTOWIRE}
            url="https://www.rotowire.com/soccer/"
            updated={d.updated}
          />
          {d.status !== "ok" || !d.table ? (
            <Notice kind={d.status === "failed" ? "warning" : "info"} text={d.message ?? ""} />
          ) : (
            <RotowireTable d={d as Required<RotowireTab>} />
          )}
        </>
      )}
    </QueryState>
  );
}

function RotowireTable({ d }: { d: Required<RotowireTab> }) {
  const rows = d.table.rows;
  const prices = rows.map((r) => Number(r.Price)).filter(Number.isFinite);
  const [search, setSearch] = useState("");
  const [positions, setPositions] = useState<string[]>([]);
  const [maxPrice, setMaxPrice] = useState(prices.length ? Math.max(...prices) : 0);
  const shown = useMemo(
    () =>
      rows.filter(
        (r) =>
          nameMatches(r, search, ["Player"]) &&
          (!positions.length || positions.includes(String(r.Position))) &&
          (!prices.length || Number(r.Price) <= maxPrice),
      ),
    [rows, search, positions, maxPrice, prices.length],
  );
  return (
    <>
      <div className="mb-3 flex flex-wrap items-center gap-4 text-sm">
        <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search by name — e.g. Salah" className="w-56 rounded-md border border-border bg-panel px-2 py-1.5" />
        <Chips options={uniqueSorted(rows, "Position")} value={positions} onChange={setPositions} />
        {prices.length > 0 && (
          <label className="flex items-center gap-2 text-muted">
            Max price £{maxPrice.toFixed(1)}m
            <input type="range" min={Math.min(...prices)} max={Math.max(...prices)} step={0.5} value={maxPrice} onChange={(e) => setMaxPrice(Number(e.target.value))} className="accent-[#ff4757]" />
          </label>
        )}
      </div>
      <h4 className="mb-2 text-lg font-semibold">GW{d.gameweek} Player Projections</h4>
      <StyledTable
        table={{ columns: d.table.columns, rows: shown }}
        opts={{
          positive: ["Points", "Value", "TSB %"],
          negative: ["Pos Rank", "Price"],
          left: ["Player", "Matchup"],
          maxHeight: 600,
          format: pyFormats({ Points: "{:.1f}", Value: "{:.2f}", Price: "{:.1f}", "TSB %": "{:.1f}" }),
        }}
      />
      <Caption>Showing {shown.length} of {rows.length} players. Data from Rotowire. Click a column heading to sort.</Caption>
    </>
  );
}

export function FfpView() {
  const q = useQuery({ queryKey: ["hub", "ffp"], queryFn: () => get<FfpTab>("/api/projections/ffp") });
  return (
    <QueryState q={q} loading="Loading Fantasy Football Pundit…">
      {(d) => (
        <>
          <SourceBanner
            name="Fantasy Football Pundit"
            description="Player data with start probability, ownership, and betting-derived probabilities."
            accent={ACCENT_FFP}
            url={d.source_url}
            updated={d.updated}
          />
          {d.messages.map((m, i) => (
            <div key={i} className="mb-3">
              <Notice {...m} />
            </div>
          ))}
          {d.show && d.table && <FfpTable d={d} />}
        </>
      )}
    </QueryState>
  );
}

function FfpTable({ d }: { d: FfpTab }) {
  const rows = d.table!.rows;
  const [search, setSearch] = useState("");
  const [positions, setPositions] = useState<string[]>([]);
  const [minStart, setMinStart] = useState(0);
  const shown = useMemo(
    () =>
      rows.filter(
        (r) =>
          nameMatches(r, search, ["Player", "Name", "Display_Name"]) &&
          (!positions.length || positions.includes(String(r.Position))) &&
          (minStart <= 0 || Number(r["Start %"] ?? 0) >= minStart),
      ),
    [rows, search, positions, minStart],
  );
  return (
    <>
      {d.notice && (
        <div className="mb-3">
          <Notice kind="info" text={d.notice} />
        </div>
      )}
      <div className="mb-3 flex flex-wrap items-center gap-4 text-sm">
        <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search by name — e.g. Salah" className="w-56 rounded-md border border-border bg-panel px-2 py-1.5" />
        <Chips options={uniqueSorted(rows, "Position")} value={positions} onChange={setPositions} />
        <label className="flex items-center gap-2 text-muted">
          Min start {minStart}%
          <input type="range" min={0} max={100} step={10} value={minStart} onChange={(e) => setMinStart(Number(e.target.value))} className="accent-[#ff4757]" />
        </label>
      </div>
      <h4 className="mb-2 text-lg font-semibold">GW{d.gameweek} Player Data</h4>
      <StyledTable
        table={{ columns: d.table!.columns, rows: shown }}
        opts={{ positive: d.gradient, left: ["Player", "Fixture"], maxHeight: 600, format: pyFormats(d.formats) }}
      />
      <Caption>
        <Md
          text={
            `Showing ${shown.length} of ${rows.length} players. Data from Fantasy Football Pundit` +
            (d.caption ? ` · ${d.caption}.` : ".") +
            (d.sort_col ? ` **Pos RK** is his rank on **${d.sort_col}** among every player at his position, and does not change when you filter.` : "")
          }
        />
      </Caption>
    </>
  );
}
