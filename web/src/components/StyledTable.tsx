import { useMemo, useState } from "react";
import {
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
  type ColumnDef,
  type SortingState,
} from "@tanstack/react-table";
import type { Cell, Row, Table } from "../lib/api";
import { valueRgb } from "../lib/colors";
import { usePhone } from "../lib/usePhone";

export interface TableOptions {
  /** Columns coloured red->green (high is good). */
  positive?: string[];
  /** Columns coloured green->red (high is bad). */
  negative?: string[];
  format?: Record<string, (v: number) => string>;
  /** Columns left-aligned; everything else is centred, as legacy renders it. */
  left?: string[];
  /** Render a cell yourself (streak pills, etc.). */
  cell?: Record<string, (v: Cell, row: Row) => React.ReactNode>;
  sortable?: boolean;
  /** A fixed colour range per column, instead of the rows' own min/max --
   *  one range across a grid's week columns, or a fixed 1-5 for FDR. */
  range?: Record<string, [number, number]>;
  /** Colour a column by another (usually hidden) column's value: a fixture
   *  cell coloured by its FDR rather than by its text. */
  colourBy?: Record<string, string>;
  /** Render at most this many rows (legacy shows the top 300). */
  limit?: number;
  /** Scroll vertically past this height, header pinned. */
  maxHeight?: number;
  /** What a column means, shown on hovering its heading (dotted underline). */
  help?: Record<string, string>;
  /** Mark one row (the player you came back from), scrolled into view. */
  highlight?: (row: Row) => boolean;
  /** Phone only: the columns shown until "All columns" is tapped. The first
   *  column and the sorted one always show. A name the table lacks is
   *  ignored here and fails `./app mobile-check` (docs/design/mobile.md). */
  keyColumns?: string[];
}

/** "{:.1f}" / "{:.0f}%" / "{:+.2f}" -- the legacy col_formats, as functions. */
export function pyFormat(spec: string): (v: number) => string {
  const m = spec.match(/^\{:(\+)?\.(\d+)f\}(%?)$/);
  if (!m) return (v) => String(v);
  const [, plus, digits, pct] = m;
  return (v) => (plus && v >= 0 ? "+" : "") + v.toFixed(Number(digits)) + (pct ?? "");
}
export function pyFormats(specs: Record<string, string> = {}): Record<string, (v: number) => string> {
  return Object.fromEntries(Object.entries(specs).map(([k, v]) => [k, pyFormat(v)]));
}

/** The dark table every legacy page draws with `render_styled_table`, on
 *  TanStack Table. Headers wrap and cells do not: in a half-width column a
 *  long header ("Best Unbeaten Run") otherwise forces a scroll that clips the
 *  last column. The colour range is fixed over the rows given, the same as
 *  legacy, so sorting never re-grades a column. */
export default function StyledTable({ table, opts = {} }: { table: Table; opts?: TableOptions }) {
  const [sorting, setSorting] = useState<SortingState>([]);
  const ranges = useMemo(() => {
    const out: Record<string, [number, number]> = {};
    for (const c of [...(opts.positive ?? []), ...(opts.negative ?? [])]) {
      if (opts.range?.[c]) {
        out[c] = opts.range[c];
        continue;
      }
      const src = opts.colourBy?.[c] ?? c;
      const vals = table.rows.map((r) => r[src]).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
      if (vals.length) out[c] = [Math.min(...vals), Math.max(...vals)];
    }
    return out;
  }, [table, opts.positive, opts.negative, opts.range, opts.colourBy]);
  const visible = useMemo(() => table.columns.filter((c) => !c.startsWith("_")), [table.columns]);
  const phone = usePhone();
  const [allColumns, setAllColumns] = useState(false);
  const missingKeys = useMemo(() => (opts.keyColumns ?? []).filter((c) => !visible.includes(c)), [opts.keyColumns, visible]);
  // The columns a phone shows before "All columns": the key ones, the first
  // (the row's subject, pinned) and whatever the table is sorted by. Fewer
  // than two found means the names have drifted, so everything shows.
  const keyed = useMemo(() => {
    if (!opts.keyColumns) return null;
    const want = new Set([visible[0], ...opts.keyColumns, ...sorting.map((s) => s.id)]);
    const shown = visible.filter((c) => want.has(c));
    return shown.length >= 2 && shown.length < visible.length ? shown : null;
  }, [opts.keyColumns, visible, sorting]);
  const trimmed = phone && keyed && !allColumns;
  const columnVisibility = useMemo(
    () => (trimmed ? Object.fromEntries(visible.map((c) => [c, keyed.includes(c)])) : {}),
    [trimmed, keyed, visible],
  );

  const columns = useMemo<ColumnDef<Row>[]>(
    () =>
      visible.map((c) => ({
        id: c,
        accessorFn: (r: Row) => r[c],
        header: c,
        sortUndefined: "last",
        cell: (info) => {
          const v = info.getValue() as Cell;
          const custom = opts.cell?.[c];
          if (custom) return custom(v, info.row.original);
          if (typeof v === "number") {
            const f = opts.format?.[c];
            return f ? f(v) : Number.isInteger(v) ? v : v.toFixed(1);
          }
          return v ?? "—";
        },
      })),
    [visible, opts.cell, opts.format],
  );

  const t = useReactTable({
    data: table.rows,
    columns,
    state: { sorting, columnVisibility },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    enableSorting: opts.sortable ?? true,
  });

  const colour = (c: string, v: Cell, row: Row) => {
    if (opts.colourBy?.[c]) v = row[opts.colourBy[c]] ?? null;
    if (typeof v !== "number" || !ranges[c]) return undefined;
    const [lo, hi] = ranges[c];
    const dir = opts.negative?.includes(c) ? "negative" : "positive";
    return valueRgb(v, lo, hi, dir) ?? undefined;
  };
  // Phone (docs/design/mobile.md): the first column -- the player or team the
  // row is about -- stays in sight while the stats scroll sideways. A sticky
  // cell needs an opaque background, so the striped rows' translucent panel is
  // given as its solid equivalent over the page ground.
  const first = visible[0];
  const pin = (c: string) => (c === first ? "max-md:sticky max-md:left-0 max-md:z-[1]" : "");
  const align = (c: string) => (opts.left?.includes(c) || c === "Player" || c === "Team" || c === "Manager" ? "text-left" : "text-center");

  const grid = (
    <div className="overflow-auto rounded-lg border border-border" style={opts.maxHeight ? { maxHeight: opts.maxHeight } : undefined}>
      <table className="w-full border-collapse text-sm">
        <thead>
          {t.getHeaderGroups().map((hg) => (
            <tr key={hg.id} className="sticky top-0 z-10 bg-panel-2">
              {hg.headers.map((h) => (
                <th
                  key={h.id}
                  onClick={h.column.getToggleSortingHandler()}
                  className={`select-none border-b border-border bg-panel-2 px-3 py-2 align-bottom font-semibold leading-tight text-accent-alt max-md:px-2 max-md:text-[13px] ${pin(h.id)} ${align(h.id)} ${h.column.getCanSort() ? "cursor-pointer" : ""}`}
                >
                  {opts.help?.[h.id]
                    ? <span title={opts.help[h.id]} className="cursor-help underline decoration-dotted underline-offset-4">{flexRender(h.column.columnDef.header, h.getContext())}</span>
                    : flexRender(h.column.columnDef.header, h.getContext())}
                  {{ asc: " ▲", desc: " ▼" }[h.column.getIsSorted() as string] ?? ""}
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
          {t.getRowModel().rows.slice(0, opts.limit ?? Infinity).map((r, i) => (
            <tr
              key={r.id}
              ref={opts.highlight?.(r.original) ? (el) => el?.scrollIntoView({ block: "nearest" }) : undefined}
              className={opts.highlight?.(r.original) ? "bg-accent/15 outline outline-1 -outline-offset-1 outline-accent/60" : i % 2 ? "bg-panel/60" : "bg-panel"}
            >
              {r.getVisibleCells().map((cell) => (
                <td
                  key={cell.id}
                  className={`whitespace-nowrap border-b border-rule px-3 py-1.5 max-md:px-2 max-md:text-[13px] ${pin(cell.column.id)} ${cell.column.id === first ? (opts.highlight?.(r.original) ? "max-md:bg-[#123329]" : i % 2 ? "max-md:bg-[#151625]" : "max-md:bg-panel") : ""} ${align(cell.column.id)}`}
                  style={{ color: colour(cell.column.id, cell.getValue() as Cell, r.original) }}
                >
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
  if (!opts.keyColumns) return grid;
  return (
    <div data-key-missing={missingKeys.length ? missingKeys.join("|") : undefined}>
      {phone && keyed && (
        <div className="mb-1.5 flex items-center justify-end gap-2 text-xs text-muted" data-testid="table-columns">
          <span>{allColumns ? `All ${visible.length} columns` : `${keyed.length} of ${visible.length} columns`}</span>
          <button
            onClick={() => setAllColumns(!allColumns)}
            className="rounded-full border border-border px-2.5 py-1 text-text active:bg-panel-2"
          >
            {allColumns ? "Key columns" : "All columns"}
          </button>
        </div>
      )}
      {grid}
    </div>
  );
}
