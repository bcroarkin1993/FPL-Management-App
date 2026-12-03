"""Draft Home, computed: everything the page shows, as plain data.

The legacy Streamlit page (``scripts/draft/home.py``) and the React app (through
``api/routers/draft.py``) both render from these functions, and the golden
harness freezes them -- the same arrangement as ``classic/home_service.py``.

**Joined on the league entry id, never on the team name.** Three things on this
page were keyed by name -- the current-streak column, the "my team" card and the
progression charts -- which is exactly how Classic Home came to give two squads
both called "Change Name" each other's streak and one merged chart line. Every
join here uses ``league_entry`` (the ``id`` on ``league_entries``), and the one
place the configured team id crosses in, it is translated from the
``entry_id`` space first: the two id spaces sit on one payload and an empty
join between them reads as "you are not in this league".

Streamlit-free: caching is ``@memo`` and nothing renders. A placeholder table is
returned with the reason beside it rather than announced with ``st.info``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd

import config
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_draft_api import (
    get_draft_league_details,
    get_draft_transaction_window,
    get_league_waiver_order,
)
from scripts.common.luck_analysis import (
    calculate_all_play_standings,
    calculate_h2h_streaks,
    extract_draft_gw_scores,
)
from scripts.common.memo import memo
from scripts.common.season_sim import completed
from scripts.common.waiver_priority import my_waiver_pick

_logger = get_logger("fpl_app.draft.home")

STANDINGS_COLUMNS = ['Rank', 'Team', 'Player', 'W', 'D', 'L', 'PF', 'PA', 'Pts']

PLACEHOLDER_NOTICE = ("Season has not started yet (or standings incomplete). "
                      "Displaying placeholder league table.")

WINDOW_LABELS = {"waivers": "Waivers open", "free-agency": "Free agency"}


# ---------------------------------------------------------------------------
# Standings
# ---------------------------------------------------------------------------
def _placeholder(entries_df: pd.DataFrame, id_col: Optional[str]) -> pd.DataFrame:
    base = (entries_df[['Team', 'Player']].copy() if not entries_df.empty
            else pd.DataFrame(columns=['Team', 'Player']))
    for c in ('W', 'D', 'L', 'PF', 'PA', 'Pts'):
        base[c] = 0
    base['Rank'] = range(1, len(base) + 1)
    base['entry_id'] = (entries_df[id_col].tolist()
                        if id_col and not entries_df.empty else None)
    return base[STANDINGS_COLUMNS + ['entry_id']].set_index('Rank')


@memo(ttl=300)
def standings_result(draft_league_id) -> Tuple[pd.DataFrame, Optional[str]]:
    """``(standings indexed on Rank, notice)``, with an ``entry_id`` column.

    ``entry_id`` is the league-entry id -- the key every other frame on the
    page joins on. ``notice`` is None for a real table, and otherwise the reason
    a placeholder (every team on zero) was returned instead: before the season,
    or when the payload is missing what a table needs.
    """
    empty = pd.DataFrame(columns=STANDINGS_COLUMNS + ['entry_id']).set_index('Rank')
    league_response = get_draft_league_details(draft_league_id)
    if not league_response:
        return empty, "Failed to fetch league data."

    standings = league_response.get('standings', [])
    entries_df = pd.DataFrame(league_response.get('league_entries', []))
    id_col = next((c for c in ('id', 'entry_id') if c in entries_df.columns), None)

    if not entries_df.empty:
        first = entries_df['player_first_name'] if 'player_first_name' in entries_df else ''
        last = entries_df['player_last_name'] if 'player_last_name' in entries_df else ''
        entries_df['Player'] = (first.astype(str) + ' ' + last.astype(str)).str.strip()
        entries_df['Team'] = entries_df['entry_name'] if 'entry_name' in entries_df else ''

    standings_df = pd.DataFrame(standings)
    required = {'league_entry', 'matches_won', 'matches_drawn', 'matches_lost',
                'points_for', 'points_against'}
    if standings_df.empty or not required.issubset(standings_df.columns):
        return _placeholder(entries_df, id_col), PLACEHOLDER_NOTICE
    if id_col is None:
        return (_placeholder(entries_df, None),
                "League entries missing an ID field; showing placeholder table.")

    merged = standings_df.merge(entries_df, left_on='league_entry', right_on=id_col,
                                how='left')
    req_merge = {'entry_name', 'player_first_name', 'player_last_name',
                 'matches_won', 'matches_drawn', 'matches_lost', 'points_for',
                 'points_against'}
    if not req_merge.issubset(merged.columns):
        return (_placeholder(entries_df, id_col),
                "Merged standings missing fields; showing placeholder table.")

    out = merged[['entry_name', 'player_first_name', 'player_last_name',
                  'matches_won', 'matches_drawn', 'matches_lost', 'points_for',
                  'points_against', 'league_entry']].copy()
    out.columns = ['Team', 'First', 'Last', 'W', 'D', 'L', 'PF', 'PA', 'entry_id']
    out['Player'] = (out['First'].astype(str) + ' ' + out['Last'].astype(str)).str.strip()
    out.drop(columns=['First', 'Last'], inplace=True)
    out['Pts'] = out['W'] * 3 + out['D']
    out['Rank'] = out['Pts'].rank(ascending=False, method='min').astype(int)
    out = out.sort_values('Rank')
    return out[STANDINGS_COLUMNS + ['entry_id']].set_index('Rank'), None


def standings(draft_league_id) -> pd.DataFrame:
    """The table as the page shows it: no id column."""
    df, _ = standings_result(draft_league_id)
    return df.drop(columns=['entry_id'], errors='ignore')


def luck_adjusted(draft_league_id) -> pd.DataFrame:
    """All-play standings: every team against every other team, each gameweek.

    The actual standings are passed with ``team_id``, so the luck delta is
    joined on the entry rather than on a name two squads may share.
    """
    league_response = get_draft_league_details(draft_league_id)
    if not league_response:
        _logger.warning("Failed to fetch luck-adjusted standings")
        return pd.DataFrame()
    gw_scores = extract_draft_gw_scores(league_response)
    if gw_scores.empty:
        return pd.DataFrame()
    actual_df, _ = standings_result(draft_league_id)
    if actual_df.empty:
        return calculate_all_play_standings(gw_scores)
    actual = actual_df.reset_index()[['Rank', 'Team', 'Pts', 'entry_id']].rename(columns={
        'Rank': 'actual_rank', 'Pts': 'actual_pts', 'Team': 'team',
        'entry_id': 'team_id'})
    return calculate_all_play_standings(gw_scores, actual)


# ---------------------------------------------------------------------------
# Streaks and results
# ---------------------------------------------------------------------------
@memo(ttl=300)
def streaks_frame(league_id) -> pd.DataFrame:
    """Current and longest H2H runs per team, with ``Team_ID`` (the entry)."""
    league_data = get_draft_league_details(league_id)
    if not league_data:
        return pd.DataFrame()
    team_names = {e["id"]: e["entry_name"] for e in league_data.get("league_entries", [])}
    rows = []
    for m in league_data.get("matches", []):
        t1, t2 = m.get("league_entry_1"), m.get("league_entry_2")
        p1 = m.get("league_entry_1_points", 0)
        p2 = m.get("league_entry_2_points", 0)
        if not completed(m):           # unplayed, or still in progress
            continue
        gw = m.get("event")
        rows.extend([
            {"Team": team_names.get(t1, f"T{t1}"), "Team_ID": t1,
             "Gameweek": gw, "Points": p1, "Opp_Points": p2},
            {"Team": team_names.get(t2, f"T{t2}"), "Team_ID": t2,
             "Gameweek": gw, "Points": p2, "Opp_Points": p1},
        ])
    if not rows:
        return pd.DataFrame()
    return calculate_h2h_streaks(pd.DataFrame(rows))


def standings_with_streaks(standings_df: pd.DataFrame,
                           streaks: pd.DataFrame) -> pd.DataFrame:
    """The table with ``Streak`` after ``L``, joined on the entry id.

    Returns the frame indexed on Rank, without ``entry_id``.
    """
    df = standings_df.reset_index()
    if streaks is not None and not streaks.empty and "entry_id" in df.columns:
        streak_map = dict(zip(streaks["Team_ID"], streaks["Current_Streak"]))
        df["Streak"] = df["entry_id"].map(streak_map).fillna("-")
        cols = list(df.columns)
        cols.insert(cols.index("L") + 1, cols.pop(cols.index("Streak")))
        df = df[cols]
    return df.drop(columns=["entry_id"], errors="ignore").set_index("Rank")


def fixture_results(draft_league_id, gameweek) -> Tuple[Optional[pd.DataFrame], str]:
    """``(results, message)`` for one gameweek's fixtures.

    ``results`` is None with ``message`` saying why: no league data, no fixtures
    yet, or nothing played in that gameweek.
    """
    league_response = get_draft_league_details(draft_league_id)
    if not league_response:
        return None, "Could not load fixture results: no league data available."
    if not league_response.get('matches'):
        return None, "No fixture data available yet. The season might not have started."
    team_names = {e['id']: e['entry_name'] for e in league_response['league_entries']}
    rows = []
    for f in league_response['matches']:
        if f['event'] != gameweek:
            continue
        s1, s2 = f['league_entry_1_points'], f['league_entry_2_points']
        if s1 == 0 and s2 == 0:          # unplayed -- one side on 0 is a real score
            continue
        r1, r2 = ('W', 'L') if s1 > s2 else ('L', 'W') if s1 < s2 else ('D', 'D')
        rows.append({"Team 1": team_names.get(f['league_entry_1']),
                     "Team 1 Score": s1, "Team 1 Result": r1,
                     "Team 2": team_names.get(f['league_entry_2']),
                     "Team 2 Score": s2, "Team 2 Result": r2})
    if not rows:
        return None, f"No results available for Gameweek {gameweek}."
    return pd.DataFrame(rows), ""


def default_results_gameweek(current_gw) -> int:
    """The last completed gameweek: the one whose results are in."""
    if current_gw is None or current_gw > 38:
        return 38
    return max(int(current_gw) - 1, 1)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@memo(ttl=300)
def build_draft_history_df(draft_league_id) -> pd.DataFrame:
    """Per-team, per-gameweek history from the match data.

    Columns: Team, Gameweek, GW_Points, Total_Points, League_Pts,
    League_Position, entry_id. Season and League Wrapped read this too, by
    ``Team``.
    """
    league_response = get_draft_league_details(draft_league_id)
    if not league_response:
        return pd.DataFrame()
    team_names = {e['id']: e['entry_name'] for e in league_response.get('league_entries', [])}
    if not league_response.get('matches'):
        return pd.DataFrame()

    cum_points = {tid: 0 for tid in team_names}
    cum_league_pts = {tid: 0 for tid in team_names}
    gw_rows = {}
    for match in sorted(league_response['matches'], key=lambda m: m['event']):
        gw = match['event']
        p1 = match.get('league_entry_1_points', 0) or 0
        p2 = match.get('league_entry_2_points', 0) or 0
        # Over, not merely scored: a half-played gameweek counted its live
        # scores as wins and losses, so the chart disagreed with the table.
        if not completed(match):
            continue
        t1, t2 = match['league_entry_1'], match['league_entry_2']
        gw_rows.setdefault((t1, gw), {'gw_pts': 0})['gw_pts'] += p1
        gw_rows.setdefault((t2, gw), {'gw_pts': 0})['gw_pts'] += p2
        cum_points[t1] = cum_points.get(t1, 0) + p1
        cum_points[t2] = cum_points.get(t2, 0) + p2
        if p1 > p2:
            cum_league_pts[t1] = cum_league_pts.get(t1, 0) + 3
        elif p1 < p2:
            cum_league_pts[t2] = cum_league_pts.get(t2, 0) + 3
        else:
            cum_league_pts[t1] = cum_league_pts.get(t1, 0) + 1
            cum_league_pts[t2] = cum_league_pts.get(t2, 0) + 1
        for t in (t1, t2):
            gw_rows[(t, gw)]['total_pts'] = cum_points[t]
            gw_rows[(t, gw)]['league_pts'] = cum_league_pts[t]
    if not gw_rows:
        return pd.DataFrame()

    df = pd.DataFrame([{
        'Team': team_names.get(tid, f"Team {tid}"),
        'Gameweek': gw,
        'GW_Points': vals.get('gw_pts', 0),
        'Total_Points': vals.get('total_pts', 0),
        'League_Pts': vals.get('league_pts', 0),
        'entry_id': tid,
    } for (tid, gw), vals in gw_rows.items()])
    df = df.sort_values(['Gameweek', 'League_Pts', 'Total_Points'],
                        ascending=[True, False, False])
    df['League_Position'] = df.groupby('Gameweek').cumcount() + 1
    return df


def history_for_charts(draft_league_id) -> pd.DataFrame:
    """The history with a unique ``Team`` label and league-average columns.

    A chart draws one line per label, so two squads sharing a name were one
    line through both their points. A clashing name gets the manager's name.
    """
    df = build_draft_history_df(draft_league_id)
    if df.empty:
        return df
    df = df.copy()
    counts = df.drop_duplicates("entry_id")["Team"].value_counts()
    clash = set(counts[counts > 1].index)
    if clash:
        managers = {}
        for e in (get_draft_league_details(draft_league_id) or {}).get("league_entries", []):
            managers[e.get("id")] = ("%s %s" % (e.get("player_first_name", ""),
                                                e.get("player_last_name", ""))).strip()
        df["Team"] = [("%s (%s)" % (t, managers.get(eid) or eid)) if t in clash else t
                      for t, eid in zip(df["Team"], df["entry_id"])]
    by_gw = df.groupby("Gameweek")
    df["Points_vs_Avg"] = df["Total_Points"] - by_gw["Total_Points"].transform("mean")
    df["GW_Pts_vs_Avg"] = df["GW_Points"] - by_gw["GW_Points"].transform("mean")
    return df


def season_label_from_league_data(league_data: dict) -> str:
    """Season label ('YYYY/YY') from this league's own draft date when known.

    More accurate right around the Aug/Sep rollover than a calendar guess.
    Shared by League Wrapped and Season Wrapped.
    """
    try:
        drafts = league_data.get("league", {}).get("drafts") or []
        draft_dt_str = drafts[0].get("draft_dt") if drafts else None
        if draft_dt_str:
            from datetime import datetime
            dt = datetime.fromisoformat(draft_dt_str.replace("Z", "+00:00"))
            start_year = dt.year if dt.month >= 7 else dt.year - 1
            return f"{start_year}/{str(start_year + 1)[-2:]}"
    except Exception:
        pass
    return config.display_pl_season_label()


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
def league_summary(league_id, standings_df: Optional[pd.DataFrame], current_gw) -> dict:
    """Which league, how big, and which transaction window is open."""
    name, size = "Draft League", 0
    try:
        details = get_draft_league_details(league_id) or {}
        name = (details.get("league") or {}).get("name") or name
        size = len(details.get("league_entries") or [])
    except Exception:
        _logger.warning("Could not read league details", exc_info=True)
    if not size and standings_df is not None and not standings_df.empty:
        size = len(standings_df)
    try:
        window = get_draft_transaction_window(league_id) or {}
    except Exception:
        _logger.warning("Could not read the transaction window", exc_info=True)
        window = {}
    mode = window.get("mode")
    return {"name": name, "teams": size, "gameweek": current_gw,
            "window_mode": mode, "window_label": WINDOW_LABELS.get(mode, "Window unknown")}


def _league_entry_for(league_id, team_id) -> Optional[int]:
    """The configured team's league-entry id.

    ``FPL_DRAFT_TEAM_ID`` is an ``entry_id``; the standings and matches key on
    ``league_entries[].id``. Both sit on the same row, so this is exact.
    """
    for e in (get_draft_league_details(league_id) or {}).get("league_entries", []):
        if e.get("entry_id") is not None and str(e.get("entry_id")) == str(team_id):
            return e.get("id")
    return None


def waiver_pick(league_id, team_id) -> Optional[int]:
    try:
        return my_waiver_pick(get_league_waiver_order(league_id), team_id)
    except Exception:
        _logger.warning("Could not read the waiver order", exc_info=True)
        return None


def my_team_summary(league_id, team_id) -> Optional[dict]:
    """Your row of the standings, or None with no team (or no row) to show."""
    if not team_id:
        return None
    df, _ = standings_result(league_id)
    if df is None or df.empty:
        return None
    entry = _league_entry_for(league_id, team_id)
    frame = df.reset_index()
    row = frame[frame["entry_id"] == entry] if entry is not None else frame.iloc[0:0]
    if row.empty:
        return None
    row = row.iloc[0]
    return {"team": str(row["Team"]), "manager": str(row.get("Player", "")),
            "rank": int(row["Rank"]), "rank_text": _ordinal(row["Rank"]),
            "record": "%s-%s-%s" % (row.get("W"), row.get("D"), row.get("L")),
            "points_for": row.get("PF"),
            "waiver_pick": waiver_pick(league_id, team_id)}


def _ordinal(value) -> str:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return "—"
    if 10 <= n % 100 <= 20:
        return "%dth" % n
    return "%d%s" % (n, {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def entry_labels(league_id) -> Dict[int, str]:
    """``{league_entry_id: team name}``."""
    return {e["id"]: e.get("entry_name", "") for e in
            (get_draft_league_details(league_id) or {}).get("league_entries", [])}
