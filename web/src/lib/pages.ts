/**
 * Every page of the app, ported or not -- the sidebar is this list.
 *
 * Section and page labels are the legacy Streamlit app's (`main.SECTIONS`,
 * removed Dec 2026): My Week items still name their fix by them, and
 * `routeFor` maps each to its route. Every page has a `path`.
 */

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
      { icon: "🎬", label: "Season Wrapped", path: "/draft/wrapped" },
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

// ------------------------------------------------------------------ sidebar
/** The sidebar, grouped by job rather than mirroring the legacy sections.
 *  Every path in SECTIONS appears here exactly once (tests/test_sidebar_nav.py).
 *  One format's pages show at a time, chosen by the switcher at the top. */
export type Format = "draft" | "classic";
export interface NavItem { icon: string; label: string; path: string }
export interface NavGroup { label: string; items: NavItem[] }

export const DASHBOARD: NavItem = { icon: "⚽", label: "Dashboard", path: "/fpl" };

const FORMAT_GROUPS: Record<Format, { week: NavItem[]; league: NavItem[]; season: NavItem[] }> = {
  draft: {
    week: [
      { icon: "🏠", label: "Home", path: "/draft" },
      { icon: "📅", label: "Fixture Projections", path: "/draft/fixtures" },
      { icon: "🔄", label: "Waiver Wire", path: "/draft/waivers" },
      { icon: "🔀", label: "Trade Analyzer", path: "/draft/trades" },
    ],
    league: [
      { icon: "👥", label: "Team Analysis", path: "/draft/team" },
      { icon: "🏆", label: "League Analysis", path: "/draft/league" },
      { icon: "💰", label: "Commish Mode", path: "/draft/commish" },
    ],
    season: [
      { icon: "📝", label: "Draft Helper", path: "/draft/helper" },
      { icon: "🎬", label: "Season Wrapped", path: "/draft/wrapped" },
    ],
  },
  classic: {
    week: [
      { icon: "🏠", label: "Home", path: "/classic" },
      { icon: "📅", label: "Fixture Projections", path: "/classic/fixtures" },
      { icon: "🔄", label: "Transfer Suggestions", path: "/classic/transfers" },
      { icon: "🎯", label: "Chip Strategy", path: "/classic/chips" },
      { icon: "⚡", label: "Free Hit Optimizer", path: "/classic/free-hit" },
      { icon: "🃏", label: "Wildcard Optimizer", path: "/classic/wildcard" },
    ],
    league: [
      { icon: "👥", label: "Team Analysis", path: "/classic/team" },
      { icon: "🏆", label: "League Analysis", path: "/classic/league" },
    ],
    season: [
      { icon: "🆕", label: "Initial Squad Optimizer", path: "/classic/initial-squad" },
    ],
  },
};

const PLAYERS: NavItem[] = [
  { icon: "📊", label: "Projections Hub", path: "/projections" },
  { icon: "🚦", label: "Availability", path: "/fpl/availability" },
  { icon: "📈", label: "Player Statistics", path: "/fpl/player-stats" },
  { icon: "🧩", label: "Projected Lineups", path: "/fpl/lineups" },
  { icon: "💷", label: "Price Changes", path: "/fpl/prices" },
];
const GAMEWEEK: NavItem[] = [
  { icon: "🔍", label: "Gameweek Review", path: "/fpl/review" },
  { icon: "🗓️", label: "Gameweek Fixtures", path: "/fpl/fixtures" },
];
export const SETTINGS_NAV: NavItem[] = [
  { icon: "🆔", label: "League Setup", path: "/fpl/setup" },
  { icon: "⚙️", label: "Alert Settings", path: "/fpl/alerts" },
];

export function navFor(format: Format): NavGroup[] {
  const g = FORMAT_GROUPS[format];
  return [
    { label: "This week", items: g.week },
    { label: "My league", items: g.league },
    { label: "Players", items: PLAYERS },
    { label: "Gameweek", items: GAMEWEEK },
    { label: "Season", items: g.season },
  ];
}

/** The format a path belongs to, or null for a shared page. */
export function formatOf(path: string): Format | null {
  if (path === "/draft" || path.startsWith("/draft/")) return "draft";
  if (path === "/classic" || path.startsWith("/classic/")) return "classic";
  return null;
}

/** Where switching format should land: the same page in the other format
 *  where there is one (Team Analysis -> Team Analysis), else its Home. */
export function counterpart(path: string, to: Format): string {
  const from = formatOf(path);
  if (!from || from === to) return path;
  const all = (f: Format) => Object.values(FORMAT_GROUPS[f]).flat();
  const here = all(from).find((i) => i.path === path);
  return all(to).find((i) => i.label === here?.label)?.path ?? (to === "draft" ? "/draft" : "/classic");
}

/** The heading the phone's top bar shows for a path: the nav item's label,
 *  with Player pages under the Hub. */
export function pageTitle(path: string): string {
  if (path.startsWith("/projections/player/")) return "Player";
  if (path === DASHBOARD.path) return DASHBOARD.label;
  const f = formatOf(path);
  for (const fmt of (f ? [f] : ["draft", "classic"]) as Format[]) {
    for (const g of navFor(fmt)) {
      const hit = g.items.find((i) => i.path === path);
      if (hit) return f && hit.label === "Home" ? `${fmt === "draft" ? "Draft" : "Classic"} Home` : hit.label;
    }
  }
  return SETTINGS_NAV.find((i) => i.path === path)?.label ?? "FPL Management";
}
