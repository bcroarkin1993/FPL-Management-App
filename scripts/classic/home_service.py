"""Classic Home, computed: everything the page shows, as plain data.

Two frontends render this: the legacy Streamlit page (``scripts/classic/home.py``)
and the React app through ``api/routers/classic.py``. Both call these functions,
so they cannot disagree about a standing, a streak or a probability -- the rule
the migration rests on. ``scripts/golden/figures.py`` calls them as well, and an
unchanged golden baseline is the proof that extracting them moved nothing.

Streamlit-free: caching is ``@memo``, and nothing here renders. Colours that
appear (the season-record accents) are the app's palette constants from
``cards``, which both frontends draw with.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

import config
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_classic_api import (
    get_all_h2h_league_matches,
    get_classic_bootstrap_static,
    get_classic_team_history,
    get_entry_details,
    get_league_standings,
)
from scripts.common.luck_analysis import (
    build_classic_h2h_weekly_scores,
    calculate_all_play_standings,
    calculate_h2h_streaks,
    extract_classic_h2h_gw_scores,
)
from scripts.common.memo import memo
from scripts.common.season_odds import (
    OddsResult,
    compute_classic_h2h_season_odds,
    compute_classic_points_season_odds,
)

_logger = get_logger("fpl_app.classic.home")

#: Record-tile accents (the app's green pair, formerly `cards.ACCENT` / `ACCENT_ALT`).
_ACCENT = "#00ff87"
_ACCENT_ALT = "#4ecca3"

CHIP_SHORT = {"wildcard": "WC", "freehit": "FH", "bboost": "BB", "3xc": "TC"}

#: The streaks frame's columns as the page labels them.
STREAK_LABELS = {
    "Current_Streak": "Current",
    "Longest_Win_Streak": "Best Win Run",
    "Longest_Unbeaten_Streak": "Best Unbeaten Run",
    "Longest_Loss_Streak": "Worst Loss Run",
}

#: How many managers' histories sample the noise term for a total-points
#: league's season odds. Sigma is league-level, so a sample is a sound basis.
SIGMA_SAMPLE_SIZE = 10


# ---------------------------------------------------------------------------
# Leagues and standings
# ---------------------------------------------------------------------------
def get_league_display_options() -> list:
    """Configured leagues as ``[{id, name, display}]``, for the selector."""
    leagues = config.FPL_CLASSIC_LEAGUE_IDS or []
    options = []
    for league in leagues:
        league_id = league["id"]
        if league.get("name"):
            name = league["name"]
        else:
            data = get_league_standings(league_id)
            if data and "league" in data:
                name = data["league"].get("name", f"League {league_id}")
            else:
                name = f"League {league_id}"
        options.append({"id": league_id, "name": name,
                        "display": f"{name} ({league_id})"})
    return options


def fetch_standings_data(league_id: int) -> Optional[dict]:
    """``{league_info, standings, scoring_type}``, or None when unreadable."""
    data = get_league_standings(league_id)
    if not data:
        return None
    league_info = data.get("league", {})
    standings_data = data.get("standings", {})
    league_type = league_info.get("league_type", "x")
    scoring = league_info.get("scoring", "c")
    scoring_type = "H2H" if (league_type == "s" or scoring == "h") else "Classic"
    if scoring_type == "H2H":
        standings_data = _with_points_against(league_id, standings_data)
    return {"league_info": league_info, "standings": standings_data,
            "scoring_type": scoring_type}


def h2h_points_against(league_id: int, results: List[dict]) -> Optional[Dict[int, int]]:
    """``{entry: points against}`` from the league's finished matches, or None.

    FPL's H2H standings publish ``points_for`` but no ``points_against``, so
    the PA column read 0 for every team (found 2026-12-28). It is summed from
    the match list over finished gameweeks -- the same matches that make
    ``points_for`` -- and **checked against FPL's own points_for for every
    team**: any mismatch means the match list is incomplete (a failed page)
    or counts a gameweek FPL does not, and the answer is None, never a
    plausible wrong number.
    """
    matches = get_all_h2h_league_matches(league_id)
    boot = get_classic_bootstrap_static() or {}
    finished = {e.get("id") for e in boot.get("events", []) if e.get("finished")}
    if not matches or not finished:
        _logger.warning("Points against for league %s: no %s", league_id,
                        "matches" if not matches else "finished gameweeks")
        return None
    pf: Dict[int, int] = {}
    pa: Dict[int, int] = {}
    for m in matches:
        if m.get("event") not in finished:
            continue
        a, b = m.get("entry_1_entry"), m.get("entry_2_entry")
        x, y = m.get("entry_1_points") or 0, m.get("entry_2_points") or 0
        if a:
            pf[a] = pf.get(a, 0) + x
            pa[a] = pa.get(a, 0) + y
        if b:
            pf[b] = pf.get(b, 0) + y
            pa[b] = pa.get(b, 0) + x
    off = [r.get("entry") for r in results
           if r.get("points_for") is not None and pf.get(r.get("entry"), 0) != r.get("points_for")]
    if off:
        _logger.warning("Points against for league %s: the match list does not "
                        "reproduce FPL's points_for for %d team(s) -- leaving PA unknown",
                        league_id, len(off))
        return None
    return {int(e): int(v) for e, v in pa.items()}


def _with_points_against(league_id: int, standings_data: dict) -> dict:
    """The standings with ``points_against`` on every row: FPL's where it
    publishes one, else `h2h_points_against`, else None (unknown, not 0)."""
    results = list(standings_data.get("results") or [])
    if not results or all("points_against" in r for r in results):
        return standings_data
    pa = h2h_points_against(league_id, results)
    rows = [dict(r, points_against=r.get("points_against",
                                         None if pa is None else pa.get(r.get("entry"))))
            for r in results]
    return dict(standings_data, results=rows)


def format_classic_standings(standings_data: dict) -> pd.DataFrame:
    """Total-points standings."""
    results = standings_data.get("results", [])
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([{
        "Rank": entry.get("rank", "-"),
        "Team": entry.get("entry_name", "Unknown"),
        "Manager": entry.get("player_name", "Unknown"),
        "GW Pts": entry.get("event_total", 0),
        "Total Pts": entry.get("total", 0),
        "entry_id": entry.get("entry", 0),
    } for entry in results])


def format_h2h_standings(standings_data: dict) -> pd.DataFrame:
    """Head-to-head standings."""
    results = standings_data.get("results", [])
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([{
        "Rank": entry.get("rank", "-"),
        "Team": entry.get("entry_name", "Unknown"),
        "Manager": entry.get("player_name", "Unknown"),
        "W": entry.get("matches_won", 0),
        "D": entry.get("matches_drawn", 0),
        "L": entry.get("matches_lost", 0),
        "PF": entry.get("points_for", 0),
        # None when it could not be checked (h2h_points_against), never 0.
        "PA": entry.get("points_against"),
        "Pts": entry.get("total", 0),
        "entry_id": entry.get("entry", 0),
    } for entry in results])



def format_standings(data: dict) -> pd.DataFrame:
    """The standings frame for whichever kind of league ``data`` is."""
    if data["scoring_type"] == "H2H":
        return format_h2h_standings(data["standings"])
    return format_classic_standings(data["standings"])


def get_classic_h2h_luck_adjusted(league_id: int, standings_data: dict) -> pd.DataFrame:
    """All-play standings for an H2H league (every team against every other)."""
    matches = get_all_h2h_league_matches(league_id)
    if not matches:
        return pd.DataFrame()
    gw_scores = extract_classic_h2h_gw_scores(matches)
    if gw_scores.empty:
        return pd.DataFrame()
    h2h_df = format_h2h_standings(standings_data)
    if h2h_df.empty:
        return calculate_all_play_standings(gw_scores)
    actual_standings = h2h_df[['entry_id', 'Team', 'Rank', 'Pts']].rename(columns={
        'entry_id': 'team_id', 'Team': 'team',
        'Rank': 'actual_rank', 'Pts': 'actual_pts',
    })
    return calculate_all_play_standings(gw_scores, actual_standings)


def h2h_weekly_and_streaks(league_id: int):
    """``(matches, weekly_scores, streaks or None)`` for an H2H league.

    Computed once per view: the table's streak column, the streaks panel and
    the records row all read it.
    """
    matches = get_all_h2h_league_matches(league_id)
    weekly = build_classic_h2h_weekly_scores(matches)
    streaks = calculate_h2h_streaks(weekly) if not weekly.empty else None
    return matches, weekly, streaks


def standings_with_streaks(df: pd.DataFrame, streaks: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The H2H table with a ``Streak`` column after ``L``, joined on entry id.

    On the entry id: two managers who never renamed their squad are both
    "Change Name", and a name join gave them each other's streak.
    """
    display_df = df.drop(columns=["entry_id"], errors="ignore")
    if streaks is None or streaks.empty:
        return display_df
    display_df = display_df.copy()
    if "Team_ID" in streaks.columns and "entry_id" in df.columns:
        streak_map = dict(zip(streaks["Team_ID"], streaks["Current_Streak"]))
        display_df["Streak"] = df["entry_id"].map(streak_map).fillna("-")
    else:
        streak_map = dict(zip(streaks["Team"], streaks["Current_Streak"]))
        display_df["Streak"] = display_df["Team"].map(streak_map).fillna("-")
    cols = list(display_df.columns)
    l_idx = cols.index("L")
    cols.insert(l_idx + 1, cols.pop(cols.index("Streak")))
    return display_df[cols]


# ---------------------------------------------------------------------------
# History and progression
# ---------------------------------------------------------------------------
@memo(ttl=600)
def fetch_team_histories(team_ids: List[int], team_names: Dict[int, str]) -> pd.DataFrame:
    """Gameweek history for several teams:
    ``Team, Gameweek, GW_Points, Total_Points, Overall_Rank, GW_Rank``."""
    all_data = []
    for team_id in team_ids:
        history = get_classic_team_history(team_id)
        if not history or not history.get("current"):
            continue
        team_name = team_names.get(team_id, f"Team {team_id}")
        for gw_data in history["current"]:
            all_data.append({
                "Team": team_name,
                "Gameweek": gw_data.get("event"),
                "GW_Points": gw_data.get("points", 0),
                "Total_Points": gw_data.get("total_points", 0),
                "Overall_Rank": gw_data.get("overall_rank"),
                "GW_Rank": gw_data.get("rank"),
            })
    return pd.DataFrame(all_data)


def with_league_average(history_df: pd.DataFrame) -> pd.DataFrame:
    """History plus ``Points_vs_Avg`` and ``GW_Pts_vs_Avg``.

    The average is over the teams in the frame -- the ones the chart shows.
    """
    if history_df.empty:
        return history_df
    df = history_df.copy()
    by_gw = df.groupby("Gameweek")
    df["Points_vs_Avg"] = df["Total_Points"] - by_gw["Total_Points"].transform("mean")
    df["GW_Pts_vs_Avg"] = df["GW_Points"] - by_gw["GW_Points"].transform("mean")
    return df


def unique_team_labels(standings_df: pd.DataFrame) -> Dict[int, str]:
    """``{entry_id: label}``, with a clashing team name disambiguated.

    The histories are keyed on this label, and the charts draw one line per
    label -- so two managers who never renamed their squad ("Change Name")
    were drawn as one line through both their points, and pooled as one
    manager in the total-points league's sigma sample. A name is not a join
    key; where two collide, the manager's name is added.
    """
    if standings_df is None or standings_df.empty:
        return {}
    counts = standings_df["Team"].value_counts()
    labels = {}
    for _, row in standings_df.iterrows():
        team = row["Team"]
        if counts.get(team, 0) > 1 and row.get("Manager"):
            team = "%s (%s)" % (team, row["Manager"])
        labels[row["entry_id"]] = team
    return labels


def progression(standings_df: pd.DataFrame, teams: int) -> pd.DataFrame:
    """The top ``teams`` managers' histories, with league-average columns."""
    top = standings_df.head(teams)
    history = fetch_team_histories(top["entry_id"].tolist(),
                                   unique_team_labels(top))
    return with_league_average(history)


# ---------------------------------------------------------------------------
# Season odds
# ---------------------------------------------------------------------------
def season_odds(league_id: int, current_gw: int, data: dict,
                standings_df: Optional[pd.DataFrame] = None,
                matches: Optional[list] = None) -> OddsResult:
    """The season-odds simulation for either kind of league.

    ``standings_df`` and ``matches`` may be passed when the caller already has
    them; otherwise they are fetched (both are cached).
    """
    standings = data["standings"]
    if standings_df is None:
        standings_df = format_standings(data)
    if data["scoring_type"] == "H2H":
        if matches is None:
            matches = get_all_h2h_league_matches(league_id)
        return compute_classic_h2h_season_odds(
            league_id, current_gw, standings.get("results") or [], matches or [])

    # Sigma is measured from a sample of manager histories, a cached fetch the
    # progression charts share. It is a league-level noise parameter, so a
    # sample is a sound basis for it -- unlike the means, which come from every
    # manager's own total.
    if standings_df.empty:
        return compute_classic_points_season_odds(league_id, current_gw, standings_df)
    ids = standings_df["entry_id"].head(SIGMA_SAMPLE_SIZE).tolist()
    names = unique_team_labels(standings_df)
    try:
        sample = fetch_team_histories(ids, names)
    except Exception:
        sample = None
    odds_df = standings_df.copy()
    odds_df.attrs["truncated"] = bool(standings.get("has_next"))
    return compute_classic_points_season_odds(league_id, current_gw, odds_df,
                                              sigma_sample=sample)


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
def league_summary(league_name: str, scoring_type: str, standings: dict,
                   current_gw: int, team_id=None) -> dict:
    """The league card: what it is, how big, and where you are in it."""
    results = (standings or {}).get("results") or []
    mine = None
    if team_id:
        mine = next((r for r in results if str(r.get("entry")) == str(team_id)), None)
    return {
        "name": league_name,
        "scoring_type": scoring_type,
        "managers": len(results),
        "gameweek": current_gw,
        "my_rank": (mine or {}).get("rank") if mine is not None else None,
        "my_rank_text": _ordinal(mine.get("rank")) if mine is not None else None,
        "my_total": (mine.get("total", 0) if mine is not None else None),
    }


def my_team_summary(team_id) -> Optional[dict]:
    """Your own team for the card, or None with no team configured.

    ``loaded`` is False when the history could not be read -- the card says so
    rather than showing zeros.
    """
    if not team_id:
        return None
    entry = get_entry_details(team_id) or {}
    history = get_classic_team_history(team_id) or {}
    weeks = history.get("current") or []
    latest = weeks[-1] if weeks else {}
    manager = ("%s %s" % (entry.get("player_first_name", ""),
                          entry.get("player_last_name", ""))).strip()
    out = {"team_id": int(team_id), "name": entry.get("name") or "Your team",
           "manager": manager, "loaded": bool(latest)}
    if not latest:
        return out

    overall = latest.get("overall_rank")
    # A rank means little without the field it is out of -- "2.1m" reads as bad
    # until you know it is 2.1m of 10.8m.
    total_players = _total_players()
    rank_text = _compact_rank(overall) if overall else "—"
    if overall and total_players:
        rank_text += " / %s" % _compact_rank(total_players)
    chips = history.get("chips") or []
    out.update({
        "total_points": latest.get("total_points"),
        "gameweek": latest.get("event"),
        "gw_points": latest.get("points"),
        "overall_rank": overall,
        "total_players": total_players or None,
        "rank_text": rank_text,
        "chips": [{"name": CHIP_SHORT.get(c.get("name"), c.get("name")),
                   "event": c.get("event")} for c in chips],
    })
    return out


def _season_records(weekly_scores: pd.DataFrame) -> list:
    """The season's superlatives, as ``(title, value, who, detail, accent)``.

    **"Closest win", not "closest match".** The row is the smallest *positive*
    margin, so a draw -- which is closer still -- cannot win the slot by
    construction. The old title claimed more than the data: it named a match
    when what it had found was a win.
    """
    if weekly_scores is None or weekly_scores.empty:
        return []
    ws = weekly_scores.copy()
    ws["Margin"] = ws["Points"] - ws["Opp_Points"]

    best = ws.loc[ws["Points"].idxmax()]
    worst = ws.loc[ws["Points"].idxmin()]
    records = [
        ("Highest GW score", "%d pts" % int(best["Points"]),
         "%s (GW%d)" % (best["Team"], int(best["Gameweek"])),
         "against %d" % int(best["Opp_Points"]), _ACCENT),
        ("Lowest GW score", "%d pts" % int(worst["Points"]),
         "%s (GW%d)" % (worst["Team"], int(worst["Gameweek"])),
         "against %d" % int(worst["Opp_Points"]), "#f87171"),
    ]
    wins = ws[ws["Margin"] > 0]
    if not wins.empty:
        big = wins.loc[wins["Margin"].idxmax()]
        close = wins.loc[wins["Margin"].idxmin()]
        records.append(
            ("Biggest win", "%d-%d" % (int(big["Points"]), int(big["Opp_Points"])),
             "%s (GW%d)" % (big["Team"], int(big["Gameweek"])),
             "+%d margin" % int(big["Margin"]), _ACCENT_ALT))
        records.append(
            ("Closest win", "%d-%d" % (int(close["Points"]), int(close["Opp_Points"])),
             "%s (GW%d)" % (close["Team"], int(close["Gameweek"])),
             "by %d pt%s" % (int(close["Margin"]),
                             "" if int(close["Margin"]) == 1 else "s"),
             "#facc15"))
    return records


def _total_players() -> int:
    """How many managers are playing; 0 when the bootstrap cannot be read."""
    try:
        return int((get_classic_bootstrap_static() or {}).get("total_players") or 0)
    except Exception:
        _logger.warning("Could not read the player count", exc_info=True)
        return 0


def _compact_rank(value) -> str:
    """412,345 -> 412k. An overall rank is read for its order of magnitude."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return "—"
    if n >= 1_000_000:
        return "%.1fm" % (n / 1_000_000)
    if n >= 10_000:
        return "%dk" % (n // 1_000)
    return "{:,}".format(n)


def _ordinal(value) -> str:
    """1 -> 1st."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return "—"
    if 10 <= n % 100 <= 20:
        return "%dth" % n
    return "%d%s" % (n, {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))
