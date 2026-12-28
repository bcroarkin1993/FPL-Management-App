"""
FPL Draft League API Functions.

All functions that interact with the FPL Draft API endpoints
(draft.premierleague.com/api/).
"""

import pandas as pd
import requests
from scripts.common.memo import memo
from typing import Dict, List, Any, Optional

import config
from scripts.common.cache import cached_api_call
from scripts.common.error_helpers import get_logger
from scripts.common.text_helpers import (
    normalize_apostrophes,
    position_converter,
    to_display_name,
)

_logger = get_logger("fpl_app.fpl_draft_api")


# =============================================================================
# GAMEWEEK & LEAGUE BASICS
# =============================================================================

def get_current_gameweek():
    """
    Fetches the current gameweek based on the game status from the FPL Draft API.

    Returns:
    - current_gameweek: An integer representing the current gameweek (max 38).
    """
    game_url = "https://draft.premierleague.com/api/game"
    try:
        response = requests.get(game_url, timeout=20)
        game_data = response.json()

        if game_data.get('current_event_finished'):
            next_ev = game_data.get('next_event')
            if next_ev is None:
                # Season complete — next_event is null after GW38 finishes.
                # Return the last played GW (current_event), not current_event+1,
                # so display contexts never show GW39.
                current_gameweek = int(game_data.get('current_event') or 38)
            else:
                current_gameweek = next_ev
        else:
            # NB: .get('current_event', 1) is not enough -- the key is present with
            # value null during the off-season, so the default never fires.
            current_gameweek = game_data.get('current_event')
            if current_gameweek is None:
                # Off-season: current_event stays null until GW1 goes live, and
                # next_event names the gameweek the season will open with.
                current_gameweek = game_data.get('next_event') or 1

        return int(current_gameweek)
    except Exception as e:
        _logger.warning("Failed to fetch current gameweek: %s", e)
        return config.CURRENT_GAMEWEEK


def is_season_complete() -> bool:
    """
    Returns True when the season has concluded (GW38 finished and no next event).
    Safe to call at any point in the season — returns False during normal play.
    """
    game_url = "https://draft.premierleague.com/api/game"
    try:
        response = requests.get(game_url, timeout=20)
        game_data = response.json()
        return bool(
            game_data.get('current_event_finished')
            and game_data.get('next_event') is None
        )
    except Exception:
        return False


def is_draft_league_reachable(league_id) -> bool:
    """
    Returns True if the given Draft league ID currently resolves to real
    league data via the FPL Draft API.

    Returns False for an unset league ID, or one that no longer resolves —
    most commonly because it's a prior season's league ID and this season's
    league hasn't been created yet (FPL Draft leagues don't carry over
    automatically; a new league must be created each season).
    """
    if not league_id:
        return False
    return bool(get_league_entries(league_id))


def get_draft_picks(league_id):
    """
    Fetches the draft picks for each team in the league and returns a dictionary with team_id as the key,
    including player names instead of player IDs.

    Note: This is an alias for get_starting_team_composition for backward compatibility.

    Parameters:
    - league_id: The ID of the FPL Draft league.

    Returns:
    - draft_picks: A dictionary where keys are team IDs, and values are dictionaries with team name and player names.
    """
    return get_starting_team_composition(league_id)


@memo(ttl=3600)
def get_fpl_player_mapping():
    """
    Fetches FPL player data from the FPL Draft API and returns it as a dictionary to link player ids to player names.

    Returns:
    - fpl_player_data: Dictionary with Player_ID as key and dict with 'Player',
      'Web_Name', 'Display_Name', 'Team', 'Position', 'Player_Code',
      'Draft_Rank'.
    """
    from scripts.common.text_helpers import to_display_name

    # Fetch data from the FPL Draft API
    player_url = "https://draft.premierleague.com/api/bootstrap-static"
    try:
        response = requests.get(player_url, timeout=30)
        player_data = response.json()
    except Exception as e:
        _logger.warning("Failed to fetch FPL player mapping: %s", e)
        return {}

    # Extract relevant player information
    players = player_data['elements']
    teams = player_data.get('teams', [])

    # Create a mapping of player IDs to player information
    fpl_player_map = {}

    for player in players:
        player_id = player.get('id')
        first_name = player.get('first_name', '')
        second_name = player.get('second_name', '')
        full_name = f"{first_name} {second_name}"

        web_name = player.get('web_name', '').strip()
        if not web_name or web_name == full_name:
            web_name = None  # treat as missing if it's the same as full name or blank

        team_index = player.get('team', 0) - 1  # team index is 1-based
        position_index = player.get('element_type', 1) - 1

        team_short_name = teams[team_index]['short_name'] if 0 <= team_index < len(teams) else 'Unknown'
        position = ['G', 'D', 'M', 'F'][position_index] if 0 <= position_index < 4 else 'Unknown'

        fpl_player_map[player_id] = {
            'Player': full_name,
            'Web_Name': web_name,
            # The name to *render*. `Player` is the full legal name that every
            # merge keys on and `Web_Name` is frequently an abbreviation, so
            # neither is presentable -- five Draft pages read this dict and
            # rendered one or the other. See "Player Display Names" in
            # CLAUDE.md.
            'Display_Name': to_display_name(first_name, second_name,
                                            player.get('web_name')),
            'Team': team_short_name,
            'Position': position,
            # The one id both APIs agree on. This dict is keyed by *Draft*
            # element id, so `code` is what lets a consumer reach Classic-keyed
            # data without the translation step -- and a code cannot be
            # mistaken for an element id, the ranges being disjoint. See
            # `scripts/common/element_ids.py`.
            'Player_Code': player.get('code'),
            # FPL's own board ordering, and the order an absent manager's picks are
            # auto-made in when they have set no watchlist. Published on every
            # element of the Draft bootstrap and discarded here for years.
            'Draft_Rank': player.get('draft_rank'),
        }

    return fpl_player_map


def get_gameweek_fixtures(league_id, gameweek):
    """
    Fetches gameweek fixtures for a draft league.

    Parameters:
    - league_id: The ID of the FPL Draft league.
    - gameweek: The gameweek number.

    Returns:
    - gameweek_fixtures: List of fixture strings.
    """
    # Draft League API URLs
    league_url = f"https://draft.premierleague.com/api/league/{league_id}/details"

    # Get league details, fixtures, and team details
    try:
        league_response = requests.get(league_url, timeout=30).json()
    except Exception as e:
        _logger.warning("Failed to fetch gameweek fixtures for league %s: %s", league_id, e)
        return []

    # Extract the standings and league_entries sections of the JSON
    fixtures = league_response['matches']
    league_entries = league_response['league_entries']

    # Create a dictionary mapping entry_ids to team names and managers
    team_info = {entry['id']: (entry['entry_name'], entry['player_first_name'] + ' ' + entry['player_last_name'])
                 for entry in league_entries}

    # Create an empty list to add gameweek fixtures to
    gameweek_fixtures = []

    # Iterate over the fixtures, filter for the current_gameweek, and then format and add the fixture to list
    for fixture in fixtures:
        if fixture['event'] == gameweek:
            team1_id = fixture['league_entry_1']
            team2_id = fixture['league_entry_2']
            team1_name, team1_manager = team_info.get(team1_id, ("Unknown Team", "Unknown Manager"))
            team2_name, team2_manager = team_info.get(team2_id, ("Unknown Team", "Unknown Manager"))
            gameweek_fixtures.append(f"{team1_name} ({team1_manager}) vs {team2_name} ({team2_manager})")

    return gameweek_fixtures


def get_historical_team_scores(league_id: int) -> pd.DataFrame:
    """
    Pull per-team weekly scores from the Draft league details endpoint.

    Returns a DataFrame with at least:
      ['event', 'entry_id', 'entry_name', 'points', 'total_points']
    (future GWs without scores are excluded)

    Notes:
    - Uses /api/league/{league_id}/details
    - Reads 'matches' -> league_entry_1/2(_points)
    """
    try:
        league_id = int(league_id)
    except (TypeError, ValueError):
        raise ValueError("league_id must be an integer")

    url = f"https://draft.premierleague.com/api/league/{league_id}/details"
    data = requests.get(url, timeout=30).json()

    entries = {}
    for e in data.get("league_entries", []) or []:
        # 'id' is the league-entry id in this payload
        eid = e.get("entry_id", e.get("id"))
        name = e.get("entry_name")
        if eid is not None and name:
            entries[int(eid)] = str(name)

    rows = []
    for m in data.get("matches", []) or []:
        gw = m.get("event")
        e1 = m.get("league_entry_1")
        e2 = m.get("league_entry_2")
        p1 = m.get("league_entry_1_points")
        p2 = m.get("league_entry_2_points")

        # Only record rows with realized points
        if isinstance(gw, int) and p1 is not None and e1 is not None:
            rows.append({
                "event": int(gw),
                "entry_id": int(e1),
                "entry_name": entries.get(int(e1), f"Team {e1}"),
                "points": float(p1),
            })
        if isinstance(gw, int) and p2 is not None and e2 is not None:
            rows.append({
                "event": int(gw),
                "entry_id": int(e2),
                "entry_name": entries.get(int(e2), f"Team {e2}"),
                "points": float(p2),
            })

    if not rows:
        return pd.DataFrame(columns=["event", "entry_id", "entry_name", "points", "total_points"])

    df = pd.DataFrame(rows)
    df["total_points"] = df["points"]  # alias used by the win-prob std estimator
    df = df.sort_values(["event", "entry_id"]).reset_index(drop=True)
    return df


@memo(ttl=600)
def get_league_entries(league_id):
    """
    Fetches the league entries and creates a mapping of entry IDs to team names.

    Parameters:
    - league_id: The ID of the league.

    Returns:
    - A dictionary where keys are entry IDs, and values are team names.
    """
    url = f"https://draft.premierleague.com/api/league/{league_id}/details"
    try:
        response = requests.get(url, timeout=30).json()
    except Exception as e:
        _logger.warning("Failed to fetch league entries for league %s: %s", league_id, e)
        return {}

    return {entry['entry_id']: entry['entry_name'] for entry in response['league_entries']}


@memo(ttl=300)
def get_league_player_ownership(league_id):
    """
    Fetch the current gameweek ownership for a Draft league and group by team (ID) and position.

    Returns:
      {
        <team_id>: {
          "team_name": <str>,
          "players": {"G": [..], "D":[..], "M":[..], "F":[..]}
        },
        ...
      }
    """
    # Endpoints
    element_status_url = f"https://draft.premierleague.com/api/league/{league_id}/element-status"
    league_details_url = f"https://draft.premierleague.com/api/league/{league_id}/details"

    # --- Fetch data
    try:
        element_status = requests.get(element_status_url, timeout=30).json().get("element_status", [])
        league_details = requests.get(league_details_url, timeout=30).json()
    except Exception as e:
        _logger.warning("Failed to fetch league ownership data for league %s: %s", league_id, e)
        return {}

    # --- Build owner (entry) map robustly
    # Try the helper first (preferred)
    owner_map = {}
    try:
        owner_map = get_league_entries(league_id)  # expected {entry_id: entry_name}
    except Exception:
        _logger.warning("Failed to fetch league ownership for league %s", league_id, exc_info=True)
        owner_map = {}

    # Fallback/augment from raw payload; handle both 'entry_id' and 'id'
    for entry in league_details.get("league_entries", []):
        eid = entry.get("entry_id", entry.get("id"))
        name = entry.get("entry_name")
        if eid is not None and name:
            owner_map.setdefault(eid, name)

    # --- Player mapping (id -> {Player, Team, Position})
    player_map = get_fpl_player_mapping()

    # --- Build ownership dict keyed by team_id
    league_ownership = {}  # not defaultdict to keep final structure explicit

    for status in element_status:
        owner_id = status.get("owner")
        player_id = status.get("element")

        # Skip unowned
        if owner_id is None:
            continue

        # Ensure container
        if owner_id not in league_ownership:
            team_name = owner_map.get(owner_id, f"Unknown Team ({owner_id})")
            league_ownership[owner_id] = {
                "team_name": team_name,
                "players": {"G": [], "D": [], "M": [], "F": []},
            }

        # Resolve player info
        pinfo = player_map.get(player_id, {"Player": f"Unknown ({player_id})", "Position": None})
        pname = pinfo.get("Player")
        pos = pinfo.get("Position")

        # Only add to valid buckets
        if pos in {"G", "D", "M", "F"}:
            league_ownership[owner_id]["players"][pos].append(pname)

    # Sort player names within each position (optional, nicer display)
    for blob in league_ownership.values():
        for pos in ("G", "D", "M", "F"):
            blob["players"][pos].sort()

    return league_ownership


@memo(ttl=300)
def get_league_rosters_with_ids(league_id):
    """
    Fetch current Draft league rosters keyed by team, keeping raw FPL element IDs.

    Sibling of :func:`get_league_player_ownership`, which resolves elements to player
    *name* strings.  This variant keeps the integer element ID so downstream joins
    against the bootstrap stats frame are exact — no fuzzy name matching, which is a
    documented recurring source of false positives in this codebase (e.g. Alex Palmer
    vs. Cole Palmer).

    Returns:
      {
        <team_id>: {"team_name": <str>, "player_ids": [<int>, ...]},
        ...
      }
    Returns {} if the league has not drafted yet or the API is unreachable.
    """
    element_status_url = f"https://draft.premierleague.com/api/league/{league_id}/element-status"
    league_details_url = f"https://draft.premierleague.com/api/league/{league_id}/details"

    try:
        element_status = requests.get(element_status_url, timeout=30).json().get("element_status", [])
        league_details = requests.get(league_details_url, timeout=30).json()
    except Exception as e:
        _logger.warning("Failed to fetch league rosters for league %s: %s", league_id, e)
        return {}

    # Build owner (entry) map robustly — handles both 'entry_id' and 'id' keys
    owner_map = {}
    try:
        owner_map = get_league_entries(league_id)  # {entry_id: entry_name}
    except Exception:
        _logger.warning("Failed to fetch league entries for league %s", league_id, exc_info=True)

    for entry in league_details.get("league_entries", []):
        eid = entry.get("entry_id", entry.get("id"))
        name = entry.get("entry_name")
        if eid is not None and name:
            owner_map.setdefault(eid, name)

    rosters = {}
    for status in element_status:
        owner_id = status.get("owner")
        player_id = status.get("element")
        if owner_id is None or player_id is None:
            continue
        if owner_id not in rosters:
            rosters[owner_id] = {
                "team_name": owner_map.get(owner_id, f"Unknown Team ({owner_id})"),
                "player_ids": [],
            }
        try:
            rosters[owner_id]["player_ids"].append(int(player_id))
        except (ValueError, TypeError):
            _logger.warning("Non-integer element id %r in league %s", player_id, league_id)

    return rosters


# =============================================================================
# LIVE POINTS & PICKS
# =============================================================================

@memo(ttl=3600)
def _get_draft_gw_live_points(gw: int) -> dict:
    """Returns {element_id (int): gw_points} from the Draft live endpoint for a single GW.

    The Draft live endpoint returns elements as a dict keyed by string IDs:
    {"1": {"stats": {"total_points": 10, ...}}, "2": {...}, ...}
    We normalise keys to int so they match the int element IDs from picks.
    """
    # Permanent SQLite cache for finished GWs; short TTL for current
    is_finished = gw < config.CURRENT_GAMEWEEK
    cache_ttl = None if is_finished else 300

    def _fetch():
        try:
            url = f"https://draft.premierleague.com/api/event/{gw}/live"
            resp = requests.get(url, timeout=30)
            data = resp.json()
            elements = data.get("elements", {})
            return {
                str(eid): edata.get("stats", {}).get("total_points", 0)
                for eid, edata in elements.items()
            }
        except Exception:
            _logger.warning("Failed to fetch draft GW %s live points", gw, exc_info=True)
            return None

    result = cached_api_call(f"draft_live_points:{gw}", _fetch, ttl=cache_ttl)
    if result is None:
        return {}
    # Convert string keys back to int (JSON serialization converts int keys to strings)
    return {int(k): v for k, v in result.items()}


@memo(ttl=60)  # Short TTL for live data
def get_live_gameweek_stats(gw: int) -> dict:
    """
    Returns live stats for all players in a gameweek.

    'has_played' means the player logged minutes. That alone cannot tell an unused
    substitute apart from someone whose match has not kicked off, so each player also
    carries the state of his own club's fixture: a 0-minute player whose match is over
    is finished for the week and must not be displayed (or scored) as still to come.

    Returns:
        dict: {element_id: {'points': int, 'minutes': int, 'has_played': bool,
                            'fixture_started': bool, 'fixture_finished': bool}}
    """
    from scripts.common.fpl_classic_api import (
        get_classic_bootstrap_static, get_gw_team_fixture_status,
    )

    try:
        url = f"https://fantasy.premierleague.com/api/event/{gw}/live/"
        resp = requests.get(url, timeout=30)
        data = resp.json()

        team_status = get_gw_team_fixture_status(gw)
        bootstrap = get_classic_bootstrap_static() or {}
        element_to_team = {p["id"]: p.get("team") for p in bootstrap.get("elements", [])}

        result = {}
        for elem in data.get("elements", []):
            stats = elem.get("stats", {})
            minutes = stats.get("minutes", 0)
            fixture = team_status.get(element_to_team.get(elem["id"])) or {}
            result[elem["id"]] = {
                'points': stats.get("total_points", 0),
                'minutes': minutes,
                'has_played': minutes > 0,
                'fixture_started': bool(fixture.get("started", False)),
                'fixture_finished': bool(fixture.get("finished", False)),
                'goals': stats.get("goals_scored", 0),
                'assists': stats.get("assists", 0),
                'bonus': stats.get("bonus", 0),
            }
        return result
    except Exception:
        _logger.warning("Failed to fetch live GW %s stats", gw, exc_info=True)
        return {}


@memo(ttl=300)
def is_gameweek_live(gw: int) -> bool:
    """
    Check if any fixtures in the gameweek have started (players have minutes).

    Returns:
        bool: True if at least one fixture has kicked off
    """
    live_stats = get_live_gameweek_stats(gw)
    if not live_stats:
        return False
    # Check if any player has played minutes
    return any(stats.get('has_played', False) for stats in live_stats.values())


@memo(ttl=3600)
def _get_draft_entry_picks_for_gw(entry_id: int, gw: int) -> list:
    """Returns list of element IDs for a Draft entry's picks in a single GW."""
    # Permanent SQLite cache for finished GWs; short TTL for current
    is_finished = gw < config.CURRENT_GAMEWEEK
    cache_ttl = None if is_finished else 300

    def _fetch():
        try:
            url = f"https://draft.premierleague.com/api/entry/{entry_id}/event/{gw}"
            resp = requests.get(url, timeout=30)
            data = resp.json()
            return [p["element"] for p in data.get("picks", [])]
        except Exception:
            _logger.warning("Failed to fetch draft entry %s picks for GW %s", entry_id, gw, exc_info=True)
            return None

    result = cached_api_call(f"draft_picks:{entry_id}:{gw}", _fetch, ttl=cache_ttl)
    return result if result is not None else []


@memo(ttl=3600)
def _get_draft_entry_full_picks_for_gw(entry_id: int, gw: int) -> list:
    """Returns full picks list (with 'element', 'position' keys) for a Draft entry in a single GW.

    Unlike _get_draft_entry_picks_for_gw which returns only element IDs,
    this returns the raw pick dicts needed for bench analysis (squad position info).
    """
    # Permanent SQLite cache for finished GWs; short TTL for current
    is_finished = gw < config.CURRENT_GAMEWEEK
    cache_ttl = None if is_finished else 300

    def _fetch():
        try:
            url = f"https://draft.premierleague.com/api/entry/{entry_id}/event/{gw}"
            resp = requests.get(url, timeout=30)
            data = resp.json()
            return data.get("picks", [])
        except Exception:
            _logger.warning("Failed to fetch draft full picks for entry %s GW %s", entry_id, gw, exc_info=True)
            return None

    result = cached_api_call(f"draft_full_picks:{entry_id}:{gw}", _fetch, ttl=cache_ttl)
    return result if result is not None else []


# =============================================================================
# POSITION DATA & POINTS
# =============================================================================

@memo(ttl=600)
def _fetch_draft_position_data(league_id: int) -> dict:
    """
    GW-by-GW position point accumulation for all teams in a Draft league.

    Iterates over every completed gameweek, fetching each team's actual roster
    and the points each player scored that week, so traded players are only
    counted for the weeks they were on a given team.

    Returns dict with:
    - 'team_data': {team_name: {'GK': pts, 'DEF': pts, 'MID': pts, 'FWD': pts}}
    - 'player_data': {team_name: [{'player': str, 'position': str, 'total_points': int, 'team': str}, ...]}
    """
    POS_DISPLAY = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}

    # Fetch bootstrap-static for element_type / name mapping
    bootstrap_url = "https://draft.premierleague.com/api/bootstrap-static"
    bootstrap_data = requests.get(bootstrap_url, timeout=30).json()
    elements = {p["id"]: p for p in bootstrap_data.get("elements", [])}
    teams_list = bootstrap_data.get("teams", [])
    teams_map = {t["id"]: t["short_name"] for t in teams_list}

    # League entries: {entry_id: team_name}
    owner_map = get_league_entries(league_id)

    # Determine range of completed GWs
    current_gw = get_current_gameweek()  # next GW if current finished, else current

    # Initialise accumulators
    team_data = {}
    player_accum = {}  # {team_name: {element_id: {...}}}
    for team_name in owner_map.values():
        team_data[team_name] = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
        player_accum[team_name] = {}

    # Iterate over completed gameweeks
    for gw in range(1, current_gw):
        live_points = _get_draft_gw_live_points(gw)

        for entry_id, team_name in owner_map.items():
            pick_ids = _get_draft_entry_picks_for_gw(entry_id, gw)

            for eid in pick_ids:
                elem = elements.get(eid, {})
                pos_short = position_converter(elem.get("element_type", 0))
                pos_display = POS_DISPLAY.get(pos_short, "Unknown")
                gw_pts = live_points.get(eid, 0)

                if pos_display in team_data[team_name]:
                    team_data[team_name][pos_display] += gw_pts

                if eid not in player_accum[team_name]:
                    player_accum[team_name][eid] = {
                        "element_id": eid,
                        # `player` stays web_name: the Wrapped pages join on
                        # it. `display` is what to render, `code` the key that
                        # crosses to the Classic bootstrap.
                        "player": elem.get("web_name", "Unknown"),
                        "display": to_display_name(elem.get("first_name"), elem.get("second_name"),
                                                   elem.get("web_name")) or elem.get("web_name", "Unknown"),
                        "code": elem.get("code"),
                        "position": pos_display,
                        "total_points": 0,
                        "gw_count": 0,
                        "team": teams_map.get(elem.get("team"), "???"),
                    }
                player_accum[team_name][eid]["total_points"] += gw_pts
                player_accum[team_name][eid]["gw_count"] += 1

    # Convert player accumulators to list format
    player_data = {
        team_name: list(players.values())
        for team_name, players in player_accum.items()
    }

    return {"team_data": team_data, "player_data": player_data}


def get_draft_points_by_position(league_id: int) -> pd.DataFrame:
    """
    Returns DataFrame with columns [Team, GK, DEF, MID, FWD, Total]
    showing season-to-date points by position for each team in the draft league.
    """
    data = _fetch_draft_position_data(league_id)
    team_data = data["team_data"]

    rows = []
    for team_name, positions in team_data.items():
        total = sum(positions.values())
        rows.append({
            "Team": team_name,
            "GK": positions["GK"],
            "DEF": positions["DEF"],
            "MID": positions["MID"],
            "FWD": positions["FWD"],
            "Total": total,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Total", ascending=False).reset_index(drop=True)
    return df


def get_draft_team_players_with_points(league_id: int) -> dict:
    """
    Returns {team_name: [{'player': str, 'position': str, 'total_points': int, 'team': str}, ...]}
    with per-player detail for each team in the draft league.
    """
    data = _fetch_draft_position_data(league_id)
    return data["player_data"]


def get_league_teams(league_id):
    """
    Fetches league entries from the FPL Draft API and stores them in config.LEAGUE_DATA if not already fetched.

    Note: This wraps get_league_entries with caching via config.LEAGUE_DATA.

    Returns:
    - team_dict: A dictionary mapping entry IDs to team names.
    """
    if config.LEAGUE_DATA is None:  # Fetch only if not already fetched
        config.LEAGUE_DATA = get_league_entries(league_id)

    return config.LEAGUE_DATA


# =============================================================================
# TEAM COMPOSITION & LINEUP
# =============================================================================

@memo(ttl=3600)
def get_starting_team_composition(league_id):
    """
    Fetches the draft picks for each team in the league and returns a dictionary with team_id as the primary key
    and the team_name field plus a player field with all the player names.

    Parameters:
    - league_id: The ID of the FPL Draft league.

    Returns:
    - draft_picks: A dictionary where keys are team IDs, and values are dictionaries with team name and player names.
    """
    # Endpoints for draft picks and player data
    draft_url = f"https://draft.premierleague.com/api/draft/{league_id}/choices"
    league_details_url = f"https://draft.premierleague.com/api/league/{league_id}/details"
    player_data_url = "https://draft.premierleague.com/api/bootstrap-static"

    # Fetch data
    try:
        draft_data = requests.get(draft_url, timeout=30).json()
        league_details = requests.get(league_details_url, timeout=30).json()
        player_data = requests.get(player_data_url, timeout=30).json()
    except Exception as e:
        _logger.warning("Failed to fetch team composition for league %s: %s", league_id, e)
        return {}

    # Create a mapping of entry ID to team name
    team_names = {entry['id']: entry['entry_name'] for entry in league_details['league_entries']}

    # Create a mapping of player ID to player name
    player_mapping = {
        player['id']: f"{player['first_name']} {player['second_name']}"
        for player in player_data['elements']
    }

    # Initialize the draft picks dictionary
    draft_picks = {}

    # Populate draft picks
    for choice in draft_data['choices']:
        team_id = choice['entry']         # Team ID
        team_name = choice['entry_name']  # Team name
        player_id = choice['element']     # Player ID

        # Ensure the team_id key exists in the dictionary
        if team_id not in draft_picks:
            draft_picks[team_id] = {
                'team_name': team_name,
                'players': []  # Initialize player list
            }

        # Add the player name to the list
        player_name = player_mapping.get(player_id, f"Unknown ({player_id})")
        draft_picks[team_id]['players'].append(player_name)

    return draft_picks


#: The pre-deadline roster frame's columns, declared so a guard test can read
#: them instead of grepping the function's source -- an exact-source assertion
#: fails on any legitimate addition, which is how adding `Player_Code` broke
#: `test_the_draft_roster_frame_publishes_the_element_id`.
_COMPOSITION_COLUMNS = ['Player', 'Team', 'Position', 'Player_ID', 'Player_Code']

#: Declared once so the empty-frame returns below cannot drift from the
#: populated one. A frame with the wrong columns raises only at the consumer,
#: which is where it is hardest to read.
_ACTUAL_LINEUP_COLUMNS = ['Player', 'Team', 'Position', 'Is_Starter',
                          'Player_ID', 'Player_Code', 'squad_position']


@memo(ttl=60)
def get_team_actual_lineup(team_id: int, gameweek: int) -> pd.DataFrame:
    """
    Get the actual starting 11 picks for a team in a specific gameweek.

    Uses the FPL Draft picks API to get the real lineup the manager selected,
    not an "optimal" calculated lineup.

    Parameters:
    - team_id: The team/entry ID
    - gameweek: The gameweek number

    Returns:
    - DataFrame with columns ['Player', 'Team', 'Position', 'Is_Starter',
      'Player_ID', 'Player_Code', 'squad_position'] for all 15 players. Is_Starter is True for positions 1-11, False for bench (12-15).
      squad_position is the raw position slot (1-15) from the FPL picks API.

    `Player_ID` is a **Classic** element id, like
    :func:`get_team_composition_for_gameweek`'s and for the same reason: the
    picks arrive in the Draft space, and every consumer is Classic-keyed. This
    frame's id reaches `simulate_auto_subs` beside `get_live_gameweek_stats`
    and a Classic `element_to_team`, so an untranslated id read another
    player's minutes and another club's finished state -- which is an auto-sub
    decision, not a cosmetic slip. See `scripts/common/element_ids.py`.
    """
    player_map = get_fpl_player_mapping()

    url = f"https://draft.premierleague.com/api/entry/{team_id}/event/{gameweek}"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        _logger.warning("Failed to fetch team picks for team %s GW %s: %s", team_id, gameweek, e)
        return pd.DataFrame(columns=_ACTUAL_LINEUP_COLUMNS)

    picks = data.get('picks', [])
    if not picks:
        return pd.DataFrame(columns=_ACTUAL_LINEUP_COLUMNS)

    rows = []
    for pick in picks:
        element_id = pick.get('element')
        position_slot = pick.get('position', 0)  # 1-11 = starters, 12-15 = bench
        is_starter = position_slot <= 11

        player_info = player_map.get(element_id, {})
        rows.append({
            'Player': player_info.get('Player', f'Unknown ({element_id})'),
            'Team': player_info.get('Team', '???'),
            'Position': player_info.get('Position', '?'),
            'Is_Starter': is_starter,
            'Player_ID': element_id,
            'Player_Code': player_info.get('Player_Code'),
            'squad_position': position_slot,
        })

    out = pd.DataFrame(rows)

    # Draft element ids -> Classic. The player_map lookup above is correctly in
    # the Draft space; only the published id crosses. An id with no counterpart
    # becomes None rather than passing through, which is what resolves it to the
    # wrong player.
    if not out.empty:
        from scripts.common.element_ids import draft_to_classic_ids
        _map = draft_to_classic_ids()
        if _map:
            out['Player_ID'] = [
                _map.get(int(pid)) if pid is not None and not pd.isna(pid) else None
                for pid in out['Player_ID']
            ]
        else:
            _logger.warning(
                "Element id translation unavailable; actual-lineup ids stay in "
                "the Draft space and may resolve to the wrong player.")
    return out


@memo(ttl=600)
def get_team_composition_for_gameweek(league_id, team_id, gameweek):
    """
    Determines the composition of a given FPL team for a specified gameweek.

    Parameters:
    - league_id (int): The ID of the league.
    - team_id (int): The team ID of the team to fetch.
    - gameweek (int | None): The gameweek for which to determine the team's composition.

    Returns:
    - DataFrame with columns ['Player', 'Team', 'Position', 'Player_ID',
      'Player_Code'] for the
      specified gameweek. ``Player_ID`` is the **Classic** FPL element id, and
      is None only for a roster name that could not be mapped back to the
      player map, or whose Draft id has no Classic counterpart.

    **The id is translated out of the Draft space before it is returned**, and
    that is load-bearing. It is resolved through ``get_fpl_player_mapping()``,
    i.e. the Draft bootstrap, but every consumer of this frame joins it against
    Classic-keyed data: the projection engine and its projected XIs, the
    Rotowire/FFP merges, and ``get_live_gameweek_stats`` (which reads
    ``fantasy.premierleague.com/api/event/{gw}/live/``). The two APIs number 64
    of 669 players differently, so an untranslated id does not fail to match --
    it matches the *wrong player*.

    Reported from the app: on Draft Fixture Projections, António João Silva
    (Draft 555, Classic 566) was benched as a "2nd Sub" projected 1.7 while the
    Projections Hub had him at 3.81 on a 90% start. Classic 555 is Remi
    Matthews, so the engine looked for Silva, found a different player, could
    not place him in any projected XI, and priced him as a non-starter.
    """
    # Coerce IDs and settle the gameweek
    try:
        league_id = int(league_id)
    except (TypeError, ValueError):
        raise ValueError("league_id must be an integer")

    try:
        team_id = int(team_id)
    except (TypeError, ValueError):
        raise ValueError("team_id must be an integer")

    if gameweek is None:
        # Fallback to your helper if you allow None
        try:
            gameweek = int(get_current_gameweek())
        except Exception:
            # If even that fails, treat as "no cap" on transactions
            gameweek = None
    else:
        try:
            gameweek = int(gameweek)
        except (TypeError, ValueError):
            gameweek = None

    # Player map: {player_id: {'Player', 'Team', 'Position'}}
    player_map = get_fpl_player_mapping()

    # Reverse map for fast name->id lookup (built from the same source as starting comp)
    name_to_id = {v['Player']: k for k, v in player_map.items()}

    # Starting composition (names)
    starting = get_starting_team_composition(league_id)  # {team_id: {'team_name':..., 'players': [names...]}, ...}
    team_start = starting.get(int(team_id), {})
    team_composition = set(team_start.get('players', []))  # set of player NAMES

    # Apply approved transactions up to gameweek (convert IDs -> names using player_map)
    transactions = get_waiver_transactions_up_to_gameweek(league_id, gameweek)
    for tx in transactions:
        if tx.get('entry') == int(team_id) and tx.get('result') == 'a':
            pid_in = tx.get('element_in')
            pid_out = tx.get('element_out')

            # Map IDs to FPL names; if missing, keep a label that won't break
            name_in = player_map.get(pid_in, {}).get('Player', f"Unknown ({pid_in})")
            name_out = player_map.get(pid_out, {}).get('Player', f"Unknown ({pid_out})")

            # Update the name-based composition defensively
            team_composition.discard(name_out)   # discard avoids KeyError if not present
            team_composition.add(name_in)

    # Build the output rows using the map; if a name can't be mapped back, fill Unknowns.
    #
    # `Player_ID` is emitted because this function is the *pre-deadline* roster
    # for both Draft Fixture Projections and Draft Team Analysis, and it had the
    # element id in hand and threw it away -- so both pages reached the
    # projection engine with a name-keyed frame and no id. Anything keyed on the
    # element id is then silently skipped: the Rotowire projected-XI start
    # signal was, which left Phil Foden rendering at the stale 4.2 on exactly
    # the pages anyone reads before a deadline. Note this is the same pair of
    # callsites the Matchup backfill missed, for the same reason.
    rows = []
    for name in sorted(team_composition):
        pid = name_to_id.get(name)
        if pid is not None and pid in player_map:
            rows.append({
                'Player': player_map[pid]['Player'],
                'Team':   player_map[pid]['Team'],
                'Position': player_map[pid]['Position'],
                'Player_ID': pid,
                'Player_Code': player_map[pid].get('Player_Code'),
            })
        else:
            rows.append({
                'Player': name,
                'Team':   'Unknown',
                'Position': 'Unknown',
                'Player_ID': None,
                'Player_Code': None,
            })

    out = pd.DataFrame(rows, columns=_COMPOSITION_COLUMNS)

    # Draft element ids -> Classic, because everything downstream is
    # Classic-keyed. An id with no counterpart becomes None, which is the
    # column's documented "could not resolve" value and degrades to name
    # matching -- passing a Draft id through is what resolves it to the wrong
    # player. See `scripts/common/element_ids.py`.
    if not out.empty:
        from scripts.common.element_ids import draft_to_classic_ids
        _map = draft_to_classic_ids()
        if _map:
            out['Player_ID'] = [
                _map.get(int(pid)) if pid is not None and not pd.isna(pid) else None
                for pid in out['Player_ID']
            ]
        else:
            _logger.warning(
                "Element id translation unavailable; roster ids stay in the "
                "Draft space and may resolve to the wrong player downstream.")
    return out


def get_team_id_by_name(league_id, team_name):
    """
    Converts a team name to its corresponding team ID in the specified FPL league.

    Parameters:
    - league_id (int): The ID of the FPL league.
    - team_name (str): The name of the team to search for.

    Returns:
    - team_id (int): The ID of the team with the given name.

    Raises:
    - ValueError: If the team name is not found in the league.
    """
    # Fetch league entries to map team names to IDs
    team_map = dict(get_league_entries(league_id))  # Ensure team_map is a dictionary

    # Normalize the input team name
    normalized_team_name = normalize_apostrophes(team_name)

    # Search for the team ID by normalized team name
    team_id = next((id for id, name in team_map.items() if normalize_apostrophes(name) == normalized_team_name), None)

    if team_id is None:
        raise ValueError(f"Team '{team_name}' not found in the league.")

    return team_id


def get_team_lineup(entry_id, gameweek):
    """
    Fetches the lineup for a given team (entry_id) for a given gameweek, linking player IDs to player names.

    Parameters:
    - entry_id: The team ID.
    - gameweek: The gameweek number.

    Returns:
    - lineup: A list of players with their details (name, position, captain status, multiplier, etc.).
    """
    # Fetch the team lineup from the API
    lineup_url = f"https://draft.premierleague.com/api/entry/{entry_id}/event/{gameweek}"
    try:
        lineup_response = requests.get(lineup_url, timeout=30)
        lineup_data = lineup_response.json()
    except Exception as e:
        _logger.warning("Failed to fetch team lineup for entry %s GW %s: %s", entry_id, gameweek, e)
        return {}

    # Get player data (ID to name mapping)
    player_dict = get_fpl_player_mapping()

    # Extract picks (player selections)
    picks = lineup_data['picks']

    # Create a list to store the lineup details
    lineup = []

    for pick in picks:
        player_id = pick['element']
        player_name = player_dict.get(player_id, "Unknown Player")
        position = pick['position']
        is_captain = pick['is_captain']
        is_vice_captain = pick['is_vice_captain']
        multiplier = pick['multiplier']

        # Append player details to the lineup list
        lineup.append({
            'Player Name': player_name,
            'Position': position,
            'Captain': 'Yes' if is_captain else 'No',
            'Vice Captain': 'Yes' if is_vice_captain else 'No',
            'Multiplier': multiplier
        })

    return lineup


def get_team_projections(player_rankings, league_id, team_id):
    """
    Fetches projected scores for the specified team from player rankings.

    Parameters:
    - player_rankings (df): DataFrame containing player rankings and projected points.
    - league_id (int): The ID of the FPL Draft league.
    - team_id (int): ID of the team (unique identifier for the FPL team).

    Returns:
    - DataFrame of the team's players with their projected points.
    """
    # Import here to avoid circular dependency
    from scripts.common.player_matching import merge_fpl_players_and_projections

    # Step 1: Fetch team composition using the team ID
    team_players_df = get_team_composition_for_gameweek(int(league_id), int(team_id), config.CURRENT_GAMEWEEK)

    # Step 2: Merge team players with player rankings using fuzzy matching
    team_projections_df = merge_fpl_players_and_projections(team_players_df, player_rankings)

    # Step 3: Return the relevant columns with proper formatting
    return team_projections_df[['Player', 'Position', 'Points']].sort_values(by='Points', ascending=False)


# =============================================================================
# TRANSACTIONS
# =============================================================================

# --- Player transaction states -------------------------------------------------
# The `element-status` endpoint publishes one of three states per player. These are
# the platform's own codes; see "Draft Transaction Rules" in CLAUDE.md for the rules
# they encode. Verified live against league 11347 (616 elements: 446 a / 150 o / 20 l).
ELEMENT_STATE_OWNED = "o"       # already in somebody's squad
ELEMENT_STATE_AVAILABLE = "a"   # claimable now (free agency) or at the next waiver
ELEMENT_STATE_LOCKED = "l"      # cannot be selected yet — most often just dropped

ELEMENT_STATE_LABELS = {
    ELEMENT_STATE_OWNED: "Owned",
    ELEMENT_STATE_AVAILABLE: "Available",
    ELEMENT_STATE_LOCKED: "Locked",
}

#: The two values FPL uses for a league's current transaction window.
TRANSACTION_MODE_WAIVERS = "waivers"
TRANSACTION_MODE_FREE_AGENCY = "free-agency"


# --- League trade setting ------------------------------------------------------
# `league.trades` on /api/league/{id}/details. FPL offers four settings — no trades,
# all trades (processed instantly), administrator approval, manager approval (vetoed
# by a 50% objection) — but publishes them as single-letter codes and documents none
# of them. Only one has ever been confirmed against a real league, so only one is
# mapped here: guessing the rest would put an invented label on the page, and the
# whole point of reading this field is to stop telling the manager things that are
# not true. An unrecognised code is reported as unknown and logged.
#
# The setting is fixed before the draft and cannot be changed afterwards, so it is a
# season constant — which is why it is safe to read it from the same cached payload
# as `transaction_mode`, a value that does change every gameweek.
TRADE_SETTING_ADMIN_APPROVAL = "a"   # verified live, league 11347 (admin confirmed)

TRADE_SETTING_LABELS = {
    TRADE_SETTING_ADMIN_APPROVAL: "Administrator approval",
}

#: Trade settings under which no trade can be proposed at all. Empty until the code
#: for "no trades" is observed — see the note above on not guessing.
#:
#: Being empty makes `trades_allowed()` constant True, so the "trading is disabled"
#: branches it guards (the Trade Analyzer's early return, and the notifier's skip)
#: are unreachable today. That is deliberate and is the lesser of the two errors: a
#: league with trading off currently sees proposals it cannot submit, whereas
#: guessing wrong would hide a working page from a league that can trade. Populating
#: this set is a one-line change the moment a second league's setting is confirmed.
TRADE_SETTINGS_DISABLED = frozenset()

#: Trade settings whose accepted trades can be vetoed, and which therefore move the
#: trade deadline 24h earlier than the waiver deadline.
TRADE_SETTINGS_REQUIRING_APPROVAL = frozenset({TRADE_SETTING_ADMIN_APPROVAL})


def trade_setting_label(trades_code):
    """Human-readable name for a `league.trades` code, or None if unrecognised.

    Callers must render the raw code when this returns None rather than substituting
    a plausible-looking label.
    """
    if trades_code is None:
        return None
    return TRADE_SETTING_LABELS.get(trades_code)


def trades_allowed(trades_code):
    """Whether trading is possible at all. True unless the code is a known 'no trades'.

    Returns True for an unrecognised code: three of the four settings permit trading,
    and hiding the Trade Analyzer on a code we simply do not recognise would remove a
    working page on no evidence.
    """
    return trades_code not in TRADE_SETTINGS_DISABLED


def requires_trade_approval(trades_code):
    """Whether accepted trades in this league need approval — True / False / None.

    None means the code is unrecognised. **Every caller must treat None as True**,
    because that is the direction that fails safe: approval moves the trade deadline
    24 hours earlier, so assuming it costs the manager nothing but a premature
    reminder, while assuming the opposite costs them the window entirely. Same
    reasoning as `WEIGHT_UNKNOWN` in the transfer-risk model — a value we could not
    read must never be presented as the reassuring one.
    """
    if trades_code is None:
        return None
    if trades_code in TRADE_SETTINGS_REQUIRING_APPROVAL:
        return True
    if trades_code in TRADE_SETTING_LABELS:
        return False
    _logger.warning(
        "Unrecognised league.trades code %r — only %r is verified. Treating as "
        "'approval required' (the safe direction) and rendering the raw code.",
        trades_code, TRADE_SETTING_ADMIN_APPROVAL,
    )
    return None


@memo(ttl=300)
def get_league_element_states(league_id):
    """Fetch every player's transaction state for a Draft league.

    A player dropped by another manager becomes *locked* — they are on nobody's
    roster but cannot be picked up until the next waiver round processes. Ownership
    data alone cannot distinguish them from a genuine free agent, which is how the
    Waiver Wire came to suggest a player the manager could not actually acquire.

    Returns:
        {element_id (int): {"status": "o"|"a"|"l",
                            "owner": int|None,
                            "in_accepted_trade": bool}}
        Empty dict if the league has not drafted yet or the API is unreachable —
        callers must treat that as "state unknown" and fall back to prior behaviour
        rather than hiding players.
    """
    url = f"https://draft.premierleague.com/api/league/{league_id}/element-status"
    try:
        payload = requests.get(url, timeout=30).json().get("element_status", [])
    except Exception as e:
        _logger.warning("Failed to fetch element states for league %s: %s", league_id, e)
        return {}

    states = {}
    for row in payload:
        element = row.get("element")
        if element is None:
            continue
        try:
            element = int(element)
        except (TypeError, ValueError):
            _logger.warning("Non-integer element id %r in league %s", element, league_id)
            continue
        states[element] = {
            "status": row.get("status"),
            "owner": row.get("owner"),
            "in_accepted_trade": bool(row.get("in_accepted_trade", False)),
        }
    return states


@memo(ttl=300)
def get_league_waiver_order(league_id):
    """The league's waiver queue for the next round, best pick first.

    Reads the same `/api/league/{id}/details` payload `get_draft_transaction_window`
    already fetches, so this costs one request rather than new data. Returns
    `parse_waiver_order()`'s rows, or `[]` when the order cannot be read — which
    callers must treat as "unknown", never as "there is no order".
    """
    from scripts.common.waiver_priority import parse_waiver_order

    url = f"https://draft.premierleague.com/api/league/{league_id}/details"
    try:
        payload = requests.get(url, timeout=30).json()
    except Exception as e:
        _logger.warning("Failed to fetch waiver order for league %s: %s", league_id, e)
        return []
    return parse_waiver_order(payload)


@memo(ttl=3600)
def get_draft_game_settings():
    """The Draft game's own rulebook, from `bootstrap-static.settings`.

    FPL publishes the squad quota, the scoring table, the veto threshold and every
    transaction window length that this app otherwise carries as constants. Read
    here so `check_draft_game_settings()` can fail loudly if one of them moves —
    the alternative is the app quietly enforcing last season's rules.

    Returns `{}` on failure, which the check treats as unknown rather than wrong.
    """
    try:
        payload = requests.get(
            "https://draft.premierleague.com/api/bootstrap-static", timeout=30
        ).json()
    except Exception as e:
        _logger.warning("Failed to fetch Draft game settings: %s", e)
        return {}
    settings = payload.get("settings")
    return settings if isinstance(settings, dict) else {}


@memo(ttl=300)
def get_draft_transaction_window(league_id):
    """Describe where the league currently sits in the waiver / free-agency cycle.

    Two endpoints are needed: `/api/game` carries the global cycle state, while the
    active window is a per-league setting on `/api/league/{id}/details`.

    Returns a dict with keys ``mode`` ("waivers" | "free-agency" | None),
    ``waivers_processed``, ``current_event``, ``next_event``,
    ``current_event_finished``, ``trades`` and ``trades_time_for_approval``. Every
    value degrades to None on failure so a banner built from this can simply render
    nothing.

    ``trades`` is the league's trade setting (see `requires_trade_approval`) and rides
    along free: it sits in the same `/api/league/{id}/details` payload as
    ``transaction_mode``, so reading it costs no extra request.

    ``trades_time_for_approval`` is a **boolean** on `/api/game`, not a timestamp as
    its name suggests (observed True on 2026-09-23). Its exact meaning has not been
    established, so it is carried through unread rather than interpreted.
    """
    blank = {
        "mode": None,
        "waivers_processed": None,
        "current_event": None,
        "next_event": None,
        "current_event_finished": None,
        "trades": None,
        "trades_time_for_approval": None,
    }

    result = dict(blank)

    try:
        game = requests.get("https://draft.premierleague.com/api/game", timeout=30).json()
        result["waivers_processed"] = game.get("waivers_processed")
        result["current_event"] = game.get("current_event")
        result["next_event"] = game.get("next_event")
        result["current_event_finished"] = game.get("current_event_finished")
        result["trades_time_for_approval"] = game.get("trades_time_for_approval")
    except Exception as e:
        _logger.warning("Failed to fetch Draft game state: %s", e)

    try:
        details = requests.get(
            f"https://draft.premierleague.com/api/league/{league_id}/details", timeout=30
        ).json()
        league = details.get("league") or {}
        result["mode"] = league.get("transaction_mode")
        result["trades"] = league.get("trades")
    except Exception as e:
        _logger.warning("Failed to fetch transaction mode for league %s: %s", league_id, e)

    return result


def get_transaction_data(league_id):
    """
    Fetches waiver transactions from the FPL Draft API and stores them in config.TRANSACTION_DATA if not already fetched.
    Returns:
    - transaction_data: A list of transactions from the API.
    """
    if config.TRANSACTION_DATA is None:  # Fetch only if not already fetched
        transaction_url = f"https://draft.premierleague.com/api/draft/league/{league_id}/transactions"
        try:
            transaction_response = requests.get(transaction_url, timeout=30)
            config.TRANSACTION_DATA = transaction_response.json()['transactions']  # Store transactions in config
        except Exception as e:
            _logger.warning("Failed to fetch transaction data for league %s: %s", league_id, e)
            return []

    return config.TRANSACTION_DATA


def get_waiver_transactions_up_to_gameweek(league_id, gameweek):
    """
    Fetches all transactions (waivers, free agent moves, etc.) up to (and including) the selected gameweek.
    Safely handles cases where the API returns transactions with a null/absent 'event'.

    Parameters:
    - league_id (int|str): The league ID for transactions.
    - gameweek (int|None): The gameweek to filter transactions up to. If None, returns only transactions
                           that have a valid integer 'event' (no upper limit).

    Returns:
    - List[dict]: Transactions up to the given gameweek with valid integer 'event' values.
    """
    # Coerce inputs
    try:
        league_id = int(league_id)
    except (TypeError, ValueError):
        raise ValueError("league_id must be an integer")

    # Coerce gameweek if provided; allow None
    if gameweek is not None:
        try:
            gameweek = int(gameweek)
        except (TypeError, ValueError):
            # If coercion fails, treat as None (no upper bound)
            gameweek = None

    # Fetch transactions
    url = f"https://draft.premierleague.com/api/draft/league/{league_id}/transactions"
    resp = requests.get(url, timeout=30)
    try:
        data = resp.json()
    except Exception:
        data = {}

    transactions = data.get('transactions', []) or []

    # Keep only transactions that have a valid integer event
    tx_with_event = [tx for tx in transactions if isinstance(tx.get('event'), int)]

    # If no upper bound, return all with valid event
    if gameweek is None:
        return tx_with_event

    # Otherwise, filter by event <= gameweek
    return [tx for tx in tx_with_event if tx['event'] <= gameweek]


@memo(ttl=300)
def pull_fpl_player_stats():
    """
    Fetches FPL player statistics from the Classic FPL API.

    Returns:
    - player_df: DataFrame with player statistics sorted by total_points.

    **Cached at the same TTL as `get_classic_bootstrap_static`**, which reads
    the same endpoint. This was the one heavy fetch on the Waiver Wire with no
    decorator at all, and that page reruns wholesale on every widget
    interaction -- so a full bootstrap download plus a ~670-row frame build was
    paid for each keystroke in a filter. Nine callsites across six pages share
    the saving.
    """
    from scripts.common.text_helpers import remove_duplicate_words, to_display_name

    # Set Classic FPL API endpoint (has more comprehensive data than Draft API)
    fpl_api = 'https://fantasy.premierleague.com/api/bootstrap-static/'

    # Fetch from the endpoint
    try:
        data = requests.get(fpl_api, timeout=30)
        data_json = data.json()
    except Exception as e:
        _logger.warning("Failed to fetch FPL player stats: %s", e)
        return pd.DataFrame()

    # extracting data in json format

    # Create a dataframe for the positions ('element_types')
    position_df = pd.DataFrame.from_records(data_json['element_types'])

    # Format df
    cols = ['id', 'singular_name', 'singular_name_short']
    position_df = position_df[cols]

    # Rename columns
    position_df.columns = ['position_id', 'position_name', 'position_abbrv']

    # Create a dataframe for the teams
    team_df = pd.DataFrame.from_records(data_json['teams'])

    # Format df
    cols = ['id', 'name', 'short_name']
    team_df = team_df[cols]

    # Rename columns
    team_df.columns = ['team_id', 'team_name', 'team_name_abbrv']

    # Create a DataFrame from the Player dictionary ('elements')
    player_df = pd.DataFrame.from_records(data_json['elements'])

    # Create Full Name Column
    player_df['player'] = player_df['first_name'] + ' ' + player_df['second_name']
    # Apply the remove_duplicate_words function to the 'Player' column
    player_df['player'] = player_df['player'].apply(remove_duplicate_words)

    # `player` is the full legal name, which is the right matching key and the
    # wrong thing to render: it is what nobody says out loud ("João Pedro
    # Junqueira de Jesus", "Rúben dos Santos Gato Alves Dias"). `display_name`
    # is the common name -- CLAUDE.md's "Player Display Names". Both are
    # carried so a consumer never has to choose between matching and reading.
    player_df['display_name'] = [
        to_display_name(f, s_, w)
        for f, s_, w in zip(player_df['first_name'], player_df['second_name'],
                            player_df['web_name'])
    ]

    # Merge in team_name
    player_df = pd.merge(player_df, team_df, left_on='team', right_on='team_id')

    # Merge in position name
    player_df = pd.merge(player_df, position_df, left_on='element_type', right_on='position_id')

    # Organize columns
    cols = ['id', 'code', 'web_name', 'player', 'display_name', 'position_abbrv', 'team_name', 'team_name_abbrv', 'clean_sheets', 'goals_scored',
            'assists', 'minutes', 'own_goals', 'penalties_missed', 'penalties_saved', 'red_cards', 'yellow_cards',
            'starts', 'expected_goals', 'expected_assists', 'expected_goal_involvements', 'expected_goals_conceded',
            'creativity', 'influence', 'threat', 'ict_index', 'bonus', 'bps', 'form', 'points_per_game', 'total_points',
            'goals_conceded', 'saves', 'now_cost', 'selected_by_percent',
            'corners_and_indirect_freekicks_order', 'corners_and_indirect_freekicks_text', 'direct_freekicks_order',
            'direct_freekicks_text', 'penalties_order', 'penalties_text', 'chance_of_playing_this_round',
            'chance_of_playing_next_round', 'status', 'news', 'news_added']
    # This round's Classic transfers-in: the market's read on who is hot, which
    # the Draft Wait card uses as rivals' order of desire (waiver_core). Optional,
    # so a fixture without it still builds.
    if 'transfers_in_event' in player_df.columns:
        cols.append('transfers_in_event')
    player_df = player_df[cols]

    # Ensure expected_goal_involvements is numeric
    player_df["expected_goal_involvements"] = pd.to_numeric(
        player_df["expected_goal_involvements"], errors="coerce"
    )

    # Create actual goal involvements column and ensure that it is numeric (sum of goals + assists)
    player_df["actual_goal_involvements"] = pd.to_numeric(
        player_df["goals_scored"], errors="coerce"
    ) + pd.to_numeric(player_df["assists"], errors="coerce")

    # Sort dataframe by goals_scored
    player_df = player_df.sort_values(by='total_points', ascending=False)

    # Return df
    return (player_df)


# =============================================================================
# HEAD-TO-HEAD RECORD FUNCTIONS (DRAFT)
# =============================================================================

@memo(ttl=600)
def get_draft_league_details(league_id: int) -> Optional[Dict[str, Any]]:
    """
    Fetch full draft league details including matches, entries, and standings.

    Parameters:
    - league_id: The ID of the FPL Draft league.

    Returns:
    - Dictionary with 'matches', 'league_entries', 'standings', etc.
    - None if the request fails.
    """
    if not league_id:
        return None
    try:
        url = f"https://draft.premierleague.com/api/league/{league_id}/details"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        _logger.warning("Failed to fetch draft league details for league %s", league_id, exc_info=True)
        return None


def get_draft_h2h_record(league_id: int, team1_id: int, team2_id: int) -> Dict[str, Any]:
    """
    Calculate head-to-head record between two teams in a Draft league.

    Parameters:
    - league_id: The ID of the FPL Draft league.
    - team1_id: The entry ID of team 1 (from get_team_id_by_name).
    - team2_id: The entry ID of team 2 (from get_team_id_by_name).

    Returns:
    - Dictionary with 'wins', 'draws', 'losses', 'points_for', 'points_against',
      'record_str' (e.g., "3-1-2"), and 'matches' (list of individual matchups).
    """
    result = {
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "points_for": 0,
        "points_against": 0,
        "record_str": "0-0-0",
        "matches": []
    }

    league_data = get_draft_league_details(league_id)
    if not league_data:
        return result

    # Build mapping from entry_id to league entry id (used in matches)
    # The API has two IDs: entry_id (used by get_team_id_by_name) and id (used in matches)
    entries = league_data.get("league_entries", [])
    entry_id_to_league_id = {entry["entry_id"]: entry["id"] for entry in entries}

    # Convert input IDs to league entry IDs
    league_team1_id = entry_id_to_league_id.get(team1_id, team1_id)
    league_team2_id = entry_id_to_league_id.get(team2_id, team2_id)

    matches = league_data.get("matches", [])
    if not matches:
        return result

    for match in matches:
        entry_1 = match.get("league_entry_1")
        entry_2 = match.get("league_entry_2")
        pts_1 = match.get("league_entry_1_points", 0)
        pts_2 = match.get("league_entry_2_points", 0)
        gw = match.get("event")

        # Results only. Draft publishes `finished` as a real bool, and a match
        # in progress carries its live score: scored as a result, the record
        # changed with every goal of the current gameweek (one pairing read
        # 0-0-2 and then 0-1-1 within minutes while GW13 was being played).
        from scripts.common.season_sim import completed
        if not completed(match):
            continue

        # Check if this match involves both teams
        if (entry_1 == league_team1_id and entry_2 == league_team2_id):
            my_pts, opp_pts = pts_1, pts_2
        elif (entry_1 == league_team2_id and entry_2 == league_team1_id):
            my_pts, opp_pts = pts_2, pts_1
        else:
            continue

        result["points_for"] += my_pts
        result["points_against"] += opp_pts

        if my_pts > opp_pts:
            result["wins"] += 1
            outcome = "W"
        elif my_pts < opp_pts:
            result["losses"] += 1
            outcome = "L"
        else:
            result["draws"] += 1
            outcome = "D"

        result["matches"].append({
            "gameweek": gw,
            "my_pts": my_pts,
            "opp_pts": opp_pts,
            "outcome": outcome
        })

    result["record_str"] = f"{result['wins']}-{result['draws']}-{result['losses']}"
    return result


@memo(ttl=600)
def get_draft_all_h2h_records(league_id: int, team_id: int) -> List[Dict[str, Any]]:
    """
    Calculate head-to-head records for a team against all opponents in a Draft league.

    Parameters:
    - league_id: The ID of the FPL Draft league.
    - team_id: The entry ID of the team to analyze (from get_team_id_by_name).

    Returns:
    - List of dictionaries, each containing opponent info and H2H record.
    """
    league_data = get_draft_league_details(league_id)
    if not league_data:
        return []

    # Build mappings for ID conversion
    # The API has two IDs: entry_id (used by get_team_id_by_name) and id (used in matches)
    entries = league_data.get("league_entries", [])
    entry_id_to_league_id = {entry["entry_id"]: entry["id"] for entry in entries}
    league_id_to_entry_id = {entry["id"]: entry["entry_id"] for entry in entries}
    team_names = {entry["id"]: entry["entry_name"] for entry in entries}

    # Convert input team_id (entry_id) to league entry id
    league_team_id = entry_id_to_league_id.get(team_id, team_id)

    # Find all opponents (using league entry IDs from matches)
    matches = league_data.get("matches", [])
    opponents = set()

    for match in matches:
        entry_1 = match.get("league_entry_1")
        entry_2 = match.get("league_entry_2")

        if entry_1 == league_team_id:
            opponents.add(entry_2)
        elif entry_2 == league_team_id:
            opponents.add(entry_1)

    # Calculate H2H record against each opponent
    records = []
    for opp_league_id in opponents:
        # Convert opponent's league_id back to entry_id for get_draft_h2h_record
        opp_entry_id = league_id_to_entry_id.get(opp_league_id, opp_league_id)
        h2h = get_draft_h2h_record(league_id, team_id, opp_entry_id)
        records.append({
            "opponent_id": opp_league_id,
            "opponent_name": team_names.get(opp_league_id, f"Team {opp_league_id}"),
            "wins": h2h["wins"],
            "draws": h2h["draws"],
            "losses": h2h["losses"],
            "record_str": h2h["record_str"],
            "points_for": h2h["points_for"],
            "points_against": h2h["points_against"],
            "matches": h2h["matches"]
        })

    # Sort by wins descending, then by points_for descending
    records.sort(key=lambda x: (-x["wins"], -x["points_for"]))
    return records
