/** "Dec 1, 2026 1:00 PM ET (1 day ago)" -- the legacy format_last_updated,
 *  in the browser. A source's own publish stamp, with its age beside it,
 *  because a table written before the last team-news cycle is materially
 *  less reliable than one written after. */
export function lastUpdated(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const when = d.toLocaleString("en-US", {
    timeZone: "America/New_York", month: "short", day: "numeric", year: "numeric",
    hour: "numeric", minute: "2-digit",
  });
  return `${when} ET (${relativeAge(d)})`;
}

export function relativeAge(d: Date): string {
  const mins = Math.max(0, (Date.now() - d.getTime()) / 60000);
  if (mins < 60) return `${Math.round(mins)}m ago`;
  const hours = mins / 60;
  if (hours < 24) return `${Math.round(hours)}h ago`;
  const days = Math.floor(hours / 24);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}
