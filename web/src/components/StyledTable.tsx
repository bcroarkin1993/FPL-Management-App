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
      const vals = table.rows.map((r) => r[c]).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
      if (vals.length) out[c] = [Math.min(...vals), Math.max(...vals)];
    }
    return out;
  }, [table, opts.positive, opts.negative]);

  const columns = useMemo<ColumnDef<Row>[]>(
    () =>
      table.columns.map((c) => ({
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
    [table.columns, opts.cell, opts.format],
  );

  const t = useReactTable({
    data: table.rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    enableSorting: opts.sortable ?? true,
  });

  const colour = (c: string, v: Cell) => {
    if (typeof v !== "number" || !ranges[c]) return undefined;
    const [lo, hi] = ranges[c];
    const dir = opts.negative?.includes(c) ? "negative" : "positive";
    return valueRgb(v, lo, hi, dir) ?? undefined;
  };
  const align = (c: string) => (opts.left?.includes(c) || c === "Team" || c === "Manager" ? "text-left" : "text-center");

  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full border-collapse text-sm">
        <thead>
          {t.getHeaderGroups().map((hg) => (
            <tr key={hg.id} className="bg-panel-2">
              {hg.headers.map((h) => (
                <th
                  key={h.id}
                  onClick={h.column.getToggleSortingHandler()}
                  className={`select-none border-b border-border px-3 py-2 align-bottom font-semibold leading-tight text-accent-alt ${align(h.id)} ${h.column.getCanSort() ? "cursor-pointer" : ""}`}
                >
                  {flexRender(h.column.columnDef.header, h.getContext())}
                  {{ asc: " ▲", desc: " ▼" }[h.column.getIsSorted() as string] ?? ""}
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
          {t.getRowModel().rows.map((r, i) => (
            <tr key={r.id} className={i % 2 ? "bg-panel/60" : "bg-panel"}>
              {r.getVisibleCells().map((cell) => (
                <td
                  key={cell.id}
                  className={`whitespace-nowrap border-b border-rule px-3 py-1.5 ${align(cell.column.id)}`}
                  style={{ color: colour(cell.column.id, cell.getValue() as Cell) }}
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
}
