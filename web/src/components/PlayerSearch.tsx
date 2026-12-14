/**
 * Jump to any player's drill-down by typing his name. Searches the board's
 * index (/api/projections/players) in the browser: accent-free, rendered or
 * legal name, or club code. ↑/↓ to move, Enter to open, Esc to close, and "/"
 * anywhere on the page focuses it.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { get } from "../lib/api";
import { searchPlayers, type IndexedPlayer } from "../lib/search";
import { CLUB_COLOURS } from "../lib/clubs";

const POS_SHORT: Record<string, string> = { G: "GK", D: "DEF", M: "MID", F: "FWD" };

export default function PlayerSearch({ className = "", autoFocus = false }: { className?: string; autoFocus?: boolean }) {
  const navigate = useNavigate();
  const input = useRef<HTMLInputElement>(null);
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const idx = useQuery({
    queryKey: ["projections", "players"],
    queryFn: () => get<{ players: IndexedPlayer[] }>("/api/projections/players"),
    staleTime: 5 * 60_000,
  });
  const hits = useMemo(() => searchPlayers(idx.data?.players ?? [], q), [idx.data, q]);

  useEffect(() => setActive(0), [q]);

  // "/" focuses the search from anywhere that is not already a text field.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.key !== "/" || (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable))) return;
      e.preventDefault();
      input.current?.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const go = (p: IndexedPlayer) => {
    setQ("");
    setOpen(false);
    input.current?.blur();
    navigate(`/projections/player/${p.code}`);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setOpen(true); setActive((a) => Math.min(a + 1, hits.length - 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)); }
    else if (e.key === "Enter" && hits[active]) { e.preventDefault(); go(hits[active]!); }
    else if (e.key === "Escape") { setOpen(false); input.current?.blur(); }
  };

  const showList = open && q.trim().length > 0;
  return (
    <div className={`relative ${className}`}>
      <div className="flex items-center gap-2 rounded-lg border border-rule bg-panel px-3 focus-within:border-accent">
        <svg viewBox="0 0 20 20" className="h-4 w-4 shrink-0 text-muted" aria-hidden="true">
          <circle cx="8.5" cy="8.5" r="5.5" fill="none" stroke="currentColor" strokeWidth="2" />
          <path d="M13 13 L18 18" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
        <input
          ref={input}
          id="player-search"
          type="search"
          role="combobox"
          aria-expanded={showList}
          aria-controls="player-search-list"
          aria-activedescendant={showList && hits[active] ? `player-opt-${hits[active]!.code}` : undefined}
          autoComplete="off"
          autoFocus={autoFocus}
          placeholder={idx.isPending ? "Loading players…" : "Find a player…"}
          value={q}
          onChange={(e) => { setQ(e.target.value); setOpen(true); }}
          onFocus={() => setOpen(true)}
          onBlur={() => setTimeout(() => setOpen(false), 120)}
          onKeyDown={onKeyDown}
          className="h-10 w-full min-w-0 bg-transparent text-base text-text outline-none placeholder:text-dim"
        />
        <kbd className="hidden rounded border border-rule px-1.5 text-xs text-dim sm:inline">/</kbd>
      </div>
      {showList && (
        <ul id="player-search-list" role="listbox" className="absolute z-30 mt-1 max-h-96 w-full min-w-[20rem] overflow-y-auto rounded-lg border border-rule bg-[#14142a] py-1 shadow-2xl">
          {idx.isError && <li className="px-3 py-2 text-sm text-warn">The player list could not be loaded.</li>}
          {!idx.isError && hits.length === 0 && <li className="px-3 py-2 text-sm text-muted">No player on this gameweek's board matches “{q}”.</li>}
          {hits.map((p, i) => {
            const club = (p.team && CLUB_COLOURS[p.team]) || null;
            return (
              <li
                key={p.code}
                id={`player-opt-${p.code}`}
                role="option"
                aria-selected={i === active}
                onMouseDown={(e) => { e.preventDefault(); go(p); }}
                onMouseEnter={() => setActive(i)}
                className={`flex cursor-pointer items-center gap-3 px-3 py-2 text-sm ${i === active ? "bg-accent/15" : ""}`}
              >
                <span className="inline-block h-3 w-3 shrink-0 rounded-full" style={{ background: club?.bg ?? "#444", boxShadow: `inset 0 0 0 2px ${club?.fg ?? "#666"}55` }} />
                <span className="min-w-0 flex-1">
                  <span className="font-semibold text-text">{p.name}</span>
                  {p.full_name && p.full_name !== p.name && <span className="ml-1.5 truncate text-xs text-dim">{p.full_name}</span>}
                  <span className="block text-xs text-muted">{p.team} · {POS_SHORT[p.pos ?? ""] ?? p.pos}{p.pos_rank != null ? ` #${p.pos_rank}` : ""}</span>
                </span>
                <span className="text-right">
                  <span className="block font-semibold text-text">{p.proj != null ? p.proj.toFixed(2) : "—"}</span>
                  <span className="block text-xs text-muted">{p.start_pct != null ? `${Math.round(p.start_pct)}% start` : ""}</span>
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
