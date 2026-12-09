/**
 * Every page of the app, ported or not -- the sidebar is this list.
 *
 * Mirrors `main.SECTIONS`. A page whose `path` is null has not been ported
 * yet; the sidebar sends it to the legacy Streamlit app, which stays fully
 * working until the last page moves (Phase 6).
 */

export const LEGACY_URL = "http://localhost:8501";

export interface PageDef {
  label: string;
  icon: string;
  path: string | null;
}
export interface Section {
  key: string;
  label: string;
  pages: PageDef[];
}

const legacy = (icon: string, label: string): PageDef => ({ icon, label, path: null });

export const SECTIONS: Section[] = [
  {
    key: "fpl",
    label: "⚽ FPL App Home",
    pages: [
      { icon: "🏠", label: "Home", path: "/fpl" },
      { icon: "📋", label: "Gameweek Review", path: "/fpl/review" },
      { icon: "📅", label: "Gameweek Fixtures", path: "/fpl/fixtures" },
      { icon: "📋", label: "Projected Lineups", path: "/fpl/lineups" },
      { icon: "📊", label: "Projections Hub", path: "/projections" },
      { icon: "📈", label: "Player Statistics", path: "/fpl/player-stats" },
      { icon: "💰", label: "Price Changes", path: "/fpl/prices" },
      { icon: "🚦", label: "Availability", path: "/fpl/availability" },
      { icon: "⚙️", label: "Alert Settings", path: "/fpl/alerts" },
      { icon: "🆔", label: "League Setup", path: "/fpl/setup" },
    ],
  },
  {
    key: "draft",
    label: "📋 Draft",
    pages: [
      { icon: "🏠", label: "Home", path: "/draft" },
      { icon: "📅", label: "Fixture Projections", path: "/draft/fixtures" },
      { icon: "🔄", label: "Waiver Wire", path: "/draft/waivers" },
      { icon: "🔀", label: "Trade Analyzer", path: "/draft/trades" },
      { icon: "👥", label: "Team Analysis", path: "/draft/team" },
      { icon: "🏆", label: "League Analysis", path: "/draft/league" },
      { icon: "📝", label: "Draft Helper", path: "/draft/helper" },
      legacy("🎬", "Season Wrapped"),
      { icon: "💰", label: "Commish Mode", path: "/draft/commish" },
    ],
  },
  {
    key: "classic",
    label: "🏆 Classic",
    pages: [
      { icon: "🏠", label: "Home", path: "/classic" },
      { icon: "📅", label: "Fixture Projections", path: "/classic/fixtures" },
      { icon: "🔄", label: "Transfer Suggestions", path: "/classic/transfers" },
      { icon: "⚡", label: "Free Hit Optimizer", path: "/classic/free-hit" },
      { icon: "🃏", label: "Wildcard Optimizer", path: "/classic/wildcard" },
      { icon: "🎯", label: "Chip Strategy", path: "/classic/chips" },
      { icon: "🆕", label: "Initial Squad Optimizer", path: "/classic/initial-squad" },
      { icon: "👥", label: "Team Analysis", path: "/classic/team" },
      { icon: "🏆", label: "League Analysis", path: "/classic/league" },
    ],
  },
];

/** The ported route for a legacy (section, page) pair, if there is one.
 *  Week items name their fix by the legacy labels, e.g. "🔄  Transfer Suggestions". */
export function routeFor(sectionLabel: string, pageLabel: string): string | null {
  const norm = (s: string) => s.replace(/\s+/g, " ").trim();
  for (const s of SECTIONS) {
    if (norm(s.label) !== norm(sectionLabel)) continue;
    for (const p of s.pages) {
      if (norm(`${p.icon} ${p.label}`) === norm(pageLabel)) return p.path;
    }
  }
  return null;
}
