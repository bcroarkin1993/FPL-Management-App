/**
 * The page's name search, ported from projections_service._name_filter.
 *
 * Both sides are accent-stripped and lowercased, so "Guimaraes" typed on an
 * ASCII keyboard finds "Guimarães"; and the full legal name (`_search_name`)
 * is searched beside the rendered one, so a surname FPL abbreviates out of the
 * display name is still findable.
 */
import type { Row } from "./api";

export const fold = (s: string) =>
  s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();

export function nameMatches(row: Row, needle: string, cols = ["Player", "_search_name"]): boolean {
  const n = fold(needle.trim());
  if (!n) return true;
  return cols.some((c) => fold(String(row[c] ?? "")).includes(n));
}

export const uniqueSorted = (rows: Row[], col: string) =>
  [...new Set(rows.map((r) => r[col]).filter((v) => v != null && v !== ""))].map(String).sort();
