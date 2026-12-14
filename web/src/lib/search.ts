/**
 * The page's name search, ported from projections_service._name_filter.
 *
 * Both sides are accent-stripped and lowercased, so "Guimaraes" typed on an
 * ASCII keyboard finds "Guimarães"; and the full legal name (`_search_name`)
 * is searched beside the rendered one, so a surname FPL abbreviates out of the
 * display name is still findable.
 */
import type { Row } from "./api";

/** Letters NFD does not decompose into a base letter and an accent. */
const UNDECOMPOSED: Record<string, string> = {
  ø: "o", æ: "ae", œ: "oe", ß: "ss", ł: "l", đ: "d", ð: "d", þ: "th", ı: "i", ħ: "h",
};

export const fold = (s: string) =>
  s
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[øæœßłđðþıħ]/g, (c) => UNDECOMPOSED[c] ?? c);

export function nameMatches(row: Row, needle: string, cols = ["Player", "_search_name"]): boolean {
  const n = fold(needle.trim());
  if (!n) return true;
  return cols.some((c) => fold(String(row[c] ?? "")).includes(n));
}

export const uniqueSorted = (rows: Row[], col: string) =>
  [...new Set(rows.map((r) => r[col]).filter((v) => v != null && v !== ""))].map(String).sort();

/** One searchable player, from /api/projections/players. */
export interface IndexedPlayer {
  code: number; name: string; full_name: string; team: string | null; pos: string | null;
  proj: number | null; start_pct: number | null; rank: number | null; pos_rank: number | null;
}

/** Players matching every word of ``query``, best match first.
 *
 *  Each word must match the rendered name, the legal name or the club code.
 *  A row scores by its weakest word: the start of a name word beats the middle
 *  of one, the rendered name beats the legal name, and a club code comes last;
 *  ties go to the board's own order, so "son" lists the best Son first. */
export function searchPlayers(players: IndexedPlayer[], query: string, limit = 8): IndexedPlayer[] {
  const words = fold(query).split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const scored: [number, number, IndexedPlayer][] = [];
  for (const p of players) {
    const name = fold(p.name), full = fold(p.full_name), team = fold(p.team ?? "");
    let worst = 0;
    for (const w of words) {
      const s = startsWord(name, w) ? 0 : name.includes(w) ? 1 : startsWord(full, w) ? 2 : full.includes(w) ? 3 : team === w ? 4 : 99;
      worst = Math.max(worst, s);
      if (worst === 99) break;
    }
    if (worst < 99) scored.push([worst, p.rank ?? 1e9, p]);
  }
  scored.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return scored.slice(0, limit).map((s) => s[2]);
}

function startsWord(hay: string, w: string): boolean {
  return hay.startsWith(w) || hay.includes(` ${w}`) || hay.includes(`-${w}`);
}
