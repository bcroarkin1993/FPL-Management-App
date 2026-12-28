/**
 * The API client and the response shapes.
 *
 * Every shape here mirrors a router in api/routers/. Keep them in step: the
 * server is the source of truth for every number, and this file only says what
 * arrives.
 */

import { OFFLINE_MESSAGE, WATCHDOG_MS, getOfflineSince, isGatewayFailure, markReachable, markUnreachable, probe } from "./reach";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

/**
 * Every request to the API goes through here (the pages' own small `post`
 * helpers included), so every one can tell "the server said no" from "the
 * server isn't there" (lib/reach.ts). A request still running after
 * WATCHDOG_MS triggers a probe of /api/ready: if that answers, the request
 * keeps waiting (some pages are slow); if not, it is abandoned as unreachable.
 * Unreachable is ApiError status 0; while it lasts, queries pause on their
 * last data and writes fail at once, never queued.
 */
export async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const write = (init.method ?? "GET").toUpperCase() !== "GET";
  const offline = () => new ApiError(0, write ? OFFLINE_MESSAGE : "Offline: the app isn't reachable.");
  // Already offline: one quick probe rather than a full watchdog wait.
  if (getOfflineSince() !== null && !(await probe())) throw offline();
  const ctl = new AbortController();
  init.signal?.addEventListener("abort", () => ctl.abort(init.signal?.reason));
  const watchdog = setTimeout(() => {
    void probe().then((up) => { if (!up) ctl.abort(); });
  }, WATCHDOG_MS);
  try {
    const res = await fetch(path, { ...init, signal: ctl.signal });
    if (isGatewayFailure(res.status)) {
      markUnreachable();
      throw offline();
    }
    markReachable();
    return res;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if (init.signal?.aborted) throw e; // the caller cancelled: not an outage
    markUnreachable();
    throw offline();
  } finally {
    clearTimeout(watchdog);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await apiFetch(path, {
    ...init,
    headers: { ...(init.body ? { "Content-Type": "application/json" } : {}), ...(init.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body: keep the status text */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const get = <T,>(path: string) => request<T>(path);
export const post = <T,>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", body: JSON.stringify(body) });
export const put = <T,>(path: string, body: unknown) =>
  request<T>(path, { method: "PUT", body: JSON.stringify(body) });
export const del = <T,>(path: string) => request<T>(path, { method: "DELETE" });

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------
export type Cell = string | number | boolean | null;
export type Row = Record<string, Cell>;
export interface Table {
  columns: string[];
  rows: Row[];
}

export interface LeagueOption {
  id: number;
  name: string;
  display: string;
}
export interface Leagues {
  leagues: LeagueOption[];
  gameweek: number;
  team_id: number | null;
}

export interface LeagueSummary {
  name: string;
  scoring_type: "H2H" | "Classic";
  managers: number;
  gameweek: number;
  my_rank: number | null;
  my_rank_text: string | null;
  my_total: number | null;
}
export interface League {
  league_id: number;
  summary: LeagueSummary;
  scoring_type: "H2H" | "Classic";
  has_next: boolean;
  entry_ids: number[];
  standings: Table;
  streaks: Table | null;
}

export type Odds =
  | { status: "ok"; table: Table; playoff_places: number; caption: string; notes: Message[] }
  | { status: "message"; messages: Message[] }
  | { status: "error"; error: string };
export interface Message {
  kind: "info" | "success" | "warning" | "caption";
  text: string;
}

// A type alias, not an interface: the shared LineChart takes rows with an
// index signature, which only an alias satisfies.
export type HistoryRow = {
  Team: string;
  Gameweek: number;
  GW_Points: number;
  Total_Points: number;
  Overall_Rank: number | null;
  GW_Rank: number | null;
  Points_vs_Avg: number;
  GW_Pts_vs_Avg: number;
};
export interface Progression {
  rows: HistoryRow[];
  teams_available: number;
}

export interface SeasonRecord {
  title: string;
  value: string;
  who: string;
  detail: string;
  accent: string;
}

export interface MyTeam {
  team_id: number;
  name: string;
  manager: string;
  loaded: boolean;
  total_points?: number | null;
  gameweek?: number | null;
  gw_points?: number | null;
  rank_text?: string;
  chips?: { name: string; event: number | null }[];
}

export type WeekStatus = "ok" | "unknown" | "warn" | "act";
export interface WeekItem {
  key: string;
  title: string;
  status: WeekStatus;
  verdict: string;
  detail: string;
  page: string;
  section: string;
  evidence: Record<string, unknown>;
  flagged: boolean;
  pill: string;
}
export interface PlanSummary {
  error?: string | null;
  hold?: boolean;
  gain_net?: number | null;
  n_changes?: number | null;
  horizon?: number | null;
  frontier?: Row[];
  legs?: { out: string; in: string; net: number }[];
}
export type Week =
  | { available: false; reason: "no_team" | "failed" }
  | {
      available: true;
      team_id: number;
      target_gw: number;
      authed: boolean;
      signature: string;
      caveat: string;
      deadline_stamp: string;
      can_confirm_xi: boolean;
      worst: WeekStatus;
      items: WeekItem[];
      flagged: string[];
      plan: PlanSummary;
    };

// ---------------------------------------------------------------------------
// Draft (api/routers/draft.py)
// ---------------------------------------------------------------------------
export interface DraftLeague {
  league_id: number;
  summary: { name: string; teams: number; gameweek: number; window_mode: string | null; window_label: string };
  season_complete: boolean;
  /** Set when the table is a placeholder, with the reason. */
  notice: string | null;
  standings: Table;
  streaks: Table | null;
  results_gameweek: number;
}
export interface DraftMe {
  team: {
    team: string;
    manager: string;
    rank: number;
    rank_text: string;
    record: string;
    points_for: number;
    waiver_pick: number | null;
  } | null;
}
export interface DraftResults {
  gameweek: number;
  results: Table | null;
  message: string;
}
export type DraftHistoryRow = {
  Team: string;
  Gameweek: number;
  GW_Points: number;
  Total_Points: number;
  League_Pts: number;
  League_Position: number;
  Points_vs_Avg: number;
  GW_Pts_vs_Avg: number;
};
export type DraftWeek =
  | { available: false; reason: "no_team" | "failed" }
  | {
      available: true;
      team_id: number;
      target_gw: number;
      signature: string;
      deadline_stamp: string;
      can_confirm_xi: boolean;
      claim_checked: boolean;
      claim_plan: Row[];
      items: WeekItem[];
      flagged: string[];
    };

// ---------------------------------------------------------------------------
// Projections Hub (api/routers/projections.py)
// ---------------------------------------------------------------------------
export type Tile =
  | { ok: false; label: string; reason: string }
  | { ok: true; label: string; player?: string; value: number; note: string; wide?: number };
export interface HealthSegment {
  short: string;
  weight: string | null;
  kind: "down" | "note" | "age" | null;
  text: string;
}
export type Blended =
  | { gameweek: number; status: "no_sources" | "no_pool"; message: string }
  | {
      gameweek: number;
      status: "ok";
      board: Table;
      tiles: Tile[];
      health: { tone: "bad" | "warn" | "ok"; verdict: string; segments: HealthSegment[] } | null;
      sources: Table;
      sparklines: { gws?: number[]; lo?: number; hi?: number; series?: Record<string, (number | null)[]> };
      charts: { agreement: AgreementChart; strips: StripChart | null };
    };
/** The board's charts, selected in `projections_service`: React only draws
 * them and rings the rows its filter keeps, by `code`. */
export type AgreementChart =
  | { ok: false; reason: string }
  | {
      ok: true;
      points: { code: number | null; player: string; rotowire: number; ffp: number; far: boolean }[];
      x_range: [number, number];
      y_range: [number, number];
      diagonal: [number, number];
      dtick: number;
      label_at: number;
      far_threshold: number;
    };
export interface StripPoint { code: number | null; player: string; proj: number; y: number }
export interface StripChart {
  lanes: { pos: string; y: number; n: number; label: string; median: number; lo: number; hi: number; points: StripPoint[] }[];
  owned: { key: string; label: string; colour: string; points: StripPoint[] }[];
  lane_y: Record<string, number>;
  start_pct: number;
}
export interface GateMessage {
  kind: "info" | "warning" | "success";
  text: string;
}
export interface RotowireTab {
  gameweek: number;
  status: "ok" | "no_url" | "stale" | "failed";
  message: string | null;
  url: string | null;
  updated: string | null;
  table?: Table;
}
export interface FfpTab {
  gameweek: number;
  source_url?: string;
  show: boolean;
  messages: GateMessage[];
  updated: string | null;
  table?: Table;
  formats?: Record<string, string>;
  gradient?: string[];
  sort_col?: string | null;
  notice?: string | null;
  caption?: string;
}
export type HorizonData =
  | { status: "unavailable" | "no_gameweeks" | "unresolved"; message: string; updated: string | null; source_url?: string }
  | {
      status: "ok";
      gameweek: number;
      gameweeks: number[];
      weeks: number;
      shown: number[];
      label_cols: string[];
      span: [number, number] | null;
      sort: string;
      desc: boolean;
      points: Table;
      fixtures: Table;
      fdr: Record<string, (number | null)[]>;
      caption: string[];
      updated: string | null;
      source_url?: string;
    };
export interface OddsTab {
  gameweek: number;
  source_url?: string;
  show: boolean;
  messages: GateMessage[];
  caption: string;
  table?: Table | null;
}
export interface MatchGroup {
  gameweek: number | null;
  matches: { home: string; away: string; kickoff_text: string; home_pct: number; draw_pct: number; away_pct: number }[];
}
export type MatchOdds = { status: "no_key" } | { status: "failed"; message: string } | { status: "ok"; groups: MatchGroup[] };

/** /api/projections/player/<code>: one player's projection explained. */
export interface PlayerStep { stage: string; value: number | null; text: string }
export interface PlayerSource { key: string; label: string; value: number | null; weight: number; share: number | null }
export interface PlayerWeek { gw: number; points: number | null; if_starts: number | null; fixtures: string[]; difficulty: number | null }
export interface SeasonStrip { key: string; label: string; value: number; display: string; pct: number; median: number; median_display: string; n: number }
export interface HistoryWeek { gw: number; proj: number | null; start_pct: number | null; points: number | null; minutes: number | null; started: boolean | null; snapshot: boolean }
export interface AltRow { code: number; name: string; team: string | null; price: number | null; start_pct: number | null; proj: number | null; next3: number | null; me: boolean; rank: number }
export interface NavPlayer { code: number; name: string }
export interface PlayerDetail {
  ok: true;
  gameweek: number;
  player: { code: number; name: string; full_name: string; team: string | null; pos: string | null; status: string | null; news: string | null; chance: number | null };
  verdict: string;
  projection: { proj: number | null; proj_start: number | null; start_pct: number | null; proj_next3: number | null; src: string | null; spread: number | null };
  sources: PlayerSource[];
  start: {
    pct: number | null; decided: string | null; origin: string | null; opinion: number | null; before_cap: number | null;
    implied_omission: number | null; ceiling: number | null;
    steps: PlayerStep[];
    xis: { key: string; label: string; vote: "in" | "out" | null }[];
  };
  run: { ok: boolean; reason: string | null; weeks?: PlayerWeek[]; next3?: number | null; next6?: number | null; board_next3?: number | null };
  season:
    | { ok: false; reason: string }
    | {
        ok: true; points: number | null; minutes: number | null; starts: number | null; form: number | null; ppg: number | null;
        pp90: number | null; goals: number | null; assists: number | null; clean_sheets: number | null; xgi: number | null;
        owned_pct: number | null; price: number | null; fpl_xp: number | null;
        field: string; field_min_minutes: number; strips: SeasonStrip[];
      };
  history: { ok: boolean; reason: string | null; weeks: HistoryWeek[]; missing: number[];
             summary: { n: number; mean_proj: number; mean_points: number; bias: number } | null };
  alternatives: { ok: boolean; reason?: string; rows: AltRow[]; band?: number; of?: number; price?: number; pos?: string };
  nav: { rank?: number | null; pos_rank?: number | null; of?: number; pos_of?: number; prev?: NavPlayer | null; next?: NavPlayer | null };
}

/** /api/projections/player/<code>/leagues */
export interface LeagueLink { to: string; label: string }
export interface PlayerLeagues {
  draft: { configured: false } | { configured: true; ok: false; reason: string }
    | { configured: true; ok: true; status: string; status_text: string; mine: boolean; owner: string | null; in_trade: boolean; headline: string; link: LeagueLink };
  classic: { configured: false } | { configured: true; ok: false; reason: string }
    | { configured: true; ok: true; mine: boolean; stale: boolean; headline: string; link: LeagueLink;
        mini_league?: { ok: true; name: string | null; owners: number; of: number } | { ok: false; name: string | null; reason: string } };
}
