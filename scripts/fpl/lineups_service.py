"""Projected Lineups, computed: the lineups and matchups, the club-scoped
FPL player index, and each lineup as data -- pitch positions with start
likelihood, the squad cards, the overview, and the Premier League's own
predicted XI.

``scripts/fpl/projected_lineups.py`` renders from this module, as does the
React app through ``api/routers/lineups.py``; the golden harness freezes the
legacy page as it renders (``figures.lineups_figures``). The scraper lives in
``scripts/common/rotowire_lineups.py``, because the projection engine reads
these XIs too.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, NamedTuple, Optional

import pandas as pd

import config
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_classic_api import get_classic_bootstrap_static
from scripts.common.name_matching import ReferenceMatcher
from scripts.common.rotowire_lineups import (
    ROTOWIRE_TACTICAL_TO_POSITION,
    resolve_lineup_name,
    scrape_lineups,
)
from scripts.common.scraping import get_pl_predicted_lineups
from scripts.common.text_helpers import TEAM_FULL_TO_SHORT, format_last_updated, to_display_name

_logger = get_logger("fpl_app.projected_lineups")


def get_fpl_availability_df():
    """`availability_service.get_fpl_availability_df`, imported late to keep
    the two services' import graphs independent."""
    from scripts.fpl.availability_service import get_fpl_availability_df as _get
    return _get()


#: Coarse fallback start probabilities, used only when the projection
#: engine has no view of a player.
_STATUS_BUCKET_START_PCT = {'Out': 0, 'Doubtful': 25,
                            'Questionable': 50, 'Likely': 75}
_ELEMENT_TYPE_TO_POSITION = {1: 'G', 2: 'D', 3: 'M', 4: 'F'}

class PlayerIndex(NamedTuple):
    """FPL player stats, resolvable from a Rotowire lineup name.

    ``stats`` is keyed on the reference pool's index label, so a resolved match
    is a row lookup rather than a second name-keyed dict.
    """

    matcher: object = None
    pool: object = None
    stats: dict = {}

    def lookup(self, player_name, team, position=None) -> dict:
        """Stats for one Rotowire lineup entry, or ``{}`` when unresolved.

        ``team`` is Rotowire's long club label and ``position`` its tactical
        code; both are resolved here so no caller has to.

        The matching itself is ``rotowire_lineups.resolve_lineup_name`` -- the
        same resolver the projection engine uses on the same page's XIs, so a
        card and the engine's start signal cannot disagree about which player a
        lineup entry is. See it for why every lookup is club-scoped and why
        position is a hint rather than a filter.
        """
        if self.matcher is None or not len(self.stats):
            return {}

        team_code = TEAM_FULL_TO_SHORT.get(str(team or '').strip())
        if not team_code:
            # Without a club the only safe tiers are exact whole-name ones, and
            # a wrong card is worse than a bare one. Fail closed.
            _logger.info("Projected Lineups: unmapped club label %r", team)
            return {}

        tactical = ROTOWIRE_TACTICAL_TO_POSITION.get(str(position or '').strip().upper())
        hit = resolve_lineup_name(self.matcher, player_name, team_code, tactical)
        if hit is None:
            return {}
        return self.stats.get(hit, {})


EMPTY_PLAYER_INDEX = PlayerIndex()


def _attach_engine_start_pct(pool: pd.DataFrame, stats: dict) -> None:
    """Add the projection engine's ``Start_Pct`` to each player's stats, in place.

    This page used to compute its own start likelihood from a handful of status
    buckets and ``starts / 22`` -- a hard-coded season length. At GW5 that put
    every healthy player on the ``max(80, ...)`` floor, and it drifted upward
    through the season for no reason but the constant. Goalkeepers showed it
    worst: all 20 rendered at exactly 80% against the engine's 95%, so the most
    nailed-on position in the game fell in the "likely" band rather than "very
    likely". Page and engine agreed on 25 of 206 players.

    The engine already knows the answer -- FFP's start percentage, the Rotowire
    presence floors, FPL's chance of playing, the omission penalty -- and it is
    the number every other surface in the app renders. There is no reason for
    this page to hold a second opinion.

    Failure is silent by design: the heuristic remains as the fallback in
    :func:`plot_soccer_field`, so a missing projection feed costs colour
    accuracy rather than the page.
    """
    try:
        from scripts.common.analytics import (blend_projections_onto,
                                              merge_season_projections)
        from scripts.common.scraping import (get_ffp_feed,
                                             get_rotowire_player_projections)

        frame = pool.copy()
        frame['chance_of_playing_next_round'] = [
            stats.get(i, {}).get('chance_of_playing') for i in range(len(frame))]
        frame['status'] = [stats.get(i, {}).get('status', 'a') for i in range(len(frame))]

        rotowire_df = pd.DataFrame()
        if config.ROTOWIRE_URL:
            rotowire_df = get_rotowire_player_projections(config.ROTOWIRE_URL)
        if rotowire_df is not None and not rotowire_df.empty:
            frame = merge_season_projections(frame, rotowire_df, output_col='Points')

        feed = get_ffp_feed()
        blended = blend_projections_onto(frame, feed.df if feed.ok else None,
                                         expected_gw=config.CURRENT_GAMEWEEK)
        start_pct = pd.to_numeric(blended.get('Start_Pct'), errors='coerce')
        if start_pct is None:
            return
        for i, value in enumerate(start_pct):
            if pd.notna(value) and i in stats:
                stats[i]['start_pct_engine'] = float(value) * 100.0
    except Exception as e:
        _logger.warning("Could not attach engine start probabilities: %s", e)


def _chance_field(bootstrap: dict) -> str:
    """Which of FPL's two chance-of-playing fields describes the gameweek
    this page shows.

    ``this_round`` is the gameweek FPL calls current; between one gameweek
    finishing and the next deadline, the page shows the *next* one, and
    ``this_round`` still describes the week just played -- ten players
    differed at GW14, a suspension among them. Read the field for the page's
    own gameweek.
    """
    current = next((e.get("id") for e in bootstrap.get("events", []) if e.get("is_current")), None)
    return ("chance_of_playing_this_round" if current == config.CURRENT_GAMEWEEK
            else "chance_of_playing_next_round")


def build_player_index() -> PlayerIndex:
    """Build the FPL reference pool and its matcher for the lineups page.

    Returns :data:`EMPTY_PLAYER_INDEX` on any failure -- the stats are an
    enhancement to the lineup cards, not a prerequisite for drawing them.
    """
    try:
        bootstrap = get_classic_bootstrap_static()
        if not bootstrap:
            return EMPTY_PLAYER_INDEX

        elements = bootstrap.get('elements', [])
        teams = {t['id']: t['short_name'] for t in bootstrap.get('teams', [])}
        chance_field = _chance_field(bootstrap)

        # Availability is keyed on the element id, not the name: this frame and
        # the bootstrap are the same source, so there is nothing to match.
        # That is only true because `get_fpl_availability_df` reads the
        # *Classic* bootstrap, which it did not until 2026-10-30 -- it read the
        # Draft one, whose ids name a different player for 64 of 669. The
        # comment above was false for as long as it had been written, and the
        # join it describes silently attached one player's injury news to
        # another's lineup card. See `scripts/common/element_ids.py`.
        avail_lookup = {}
        try:
            avail_df = get_fpl_availability_df()
            if not avail_df.empty:
                for row in avail_df.itertuples(index=False):
                    avail_lookup[getattr(row, 'Player_ID', None)] = {
                        'play_pct': getattr(row, 'PlayPct', 100),
                        'status_bucket': getattr(row, 'StatusBucket', 'Available'),
                        'news': getattr(row, 'News', ''),
                    }
        except Exception as e:
            _logger.warning("Availability data unavailable for lineups: %s", e)

        rows, stats = [], {}
        for idx, elem in enumerate(elements):
            web_name = elem.get('web_name', '')
            if not web_name:
                continue
            first_name = elem.get('first_name', '')
            second_name = elem.get('second_name', '')

            rows.append({
                'Player_ID': elem.get('id'),
                'Player': f"{first_name} {second_name}".strip(),
                'Web_Name': web_name,
                'Display_Name': to_display_name(first_name, second_name, web_name),
                'Team': teams.get(elem.get('team'), ''),
                'Position': _ELEMENT_TYPE_TO_POSITION.get(elem.get('element_type'), ''),
            })

            pdata = {
                'form': float(elem.get('form', 0) or 0),
                'points_per_game': float(elem.get('points_per_game', 0) or 0),
                'total_points': elem.get('total_points', 0),
                'minutes': elem.get('minutes', 0) or 0,
                'starts': elem.get('starts', 0) or 0,
                'goals_scored': elem.get('goals_scored', 0),
                'assists': elem.get('assists', 0),
                'clean_sheets': elem.get('clean_sheets', 0),
                'chance_of_playing': elem.get(chance_field),
                'display_name': to_display_name(first_name, second_name, web_name),
                'status': elem.get('status', 'a'),
                'news': elem.get('news', ''),
                'team': teams.get(elem.get('team'), ''),
                'play_pct': 100,
                'status_bucket': 'Available',
            }
            pdata.update(avail_lookup.get(elem.get('id'), {}))
            stats[len(rows) - 1] = pdata

        if not rows:
            return EMPTY_PLAYER_INDEX

        pool = pd.DataFrame(rows)
        _attach_engine_start_pct(pool, stats)
        return PlayerIndex(matcher=ReferenceMatcher(pool), pool=pool, stats=stats)

    except Exception as e:
        _logger.warning("Failed to build player index for lineup enhancement: %s", e)
        return EMPTY_PLAYER_INDEX



def start_likelihood_pct(pdata: dict) -> float:
    """How likely is this player to start, as 0-100?

    **The projection engine's ``Start_Pct`` is the answer whenever it is
    available.** It already combines FFP's start percentage, the Rotowire
    presence floors, FPL's chance of playing and the omission penalty, and it is
    the number every other surface in the app renders; a second opinion here
    only creates two numbers for one question.

    The buckets below are the fallback for a page load where the projection
    feeds are down. They are deliberately coarse, and one detail matters: the
    historical rate divides by the gameweeks actually played. It used to divide
    by a hard-coded 22, which pinned every healthy player to the ``max(80, ...)``
    floor early in the season and let the figure drift upward as the constant
    was approached -- movement with no evidence behind it.

    That floor is why goalkeepers were the visible symptom: measured at GW5, all
    20 starting keepers rendered at exactly 80% against the engine's 95%, so the
    most nailed-on position in the game sat in the "likely" band rather than
    "very likely".
    """
    engine_start = pdata.get('start_pct_engine')
    if engine_start is not None:
        return float(engine_start)

    chance_of_playing = pdata.get('chance_of_playing')
    if chance_of_playing is not None:
        return float(chance_of_playing)

    bucket = pdata.get('status_bucket', 'Available')
    if bucket in _STATUS_BUCKET_START_PCT:
        return float(_STATUS_BUCKET_START_PCT[bucket])

    starts = pdata.get('starts', 0) or 0
    if starts > 0:
        played = max(1, int(config.CURRENT_GAMEWEEK) - 1)
        return max(80.0, min(100.0, (starts / played) * 100.0))
    return 80.0   # in Rotowire's XI but no starts yet -- a new signing


def get_availability_color(status_bucket, play_pct=None):
    """Returns color based on player availability status."""
    if status_bucket == 'Out':
        return '#e74c3c'  # Red
    elif status_bucket == 'Doubtful':
        return '#e67e22'  # Orange
    elif status_bucket == 'Questionable':
        return '#f1c40f'  # Yellow
    elif status_bucket == 'Likely':
        return '#2ecc71'  # Light green
    else:  # Available
        return '#27ae60'  # Green


def get_form_color(form):
    """Returns color based on player form rating."""
    if form >= 6:
        return '#27ae60'  # Green - excellent
    elif form >= 4:
        return '#2ecc71'  # Light green - good
    elif form >= 2:
        return '#f1c40f'  # Yellow - average
    else:
        return '#e74c3c'  # Red - poor

_POS_GROUP = {
    'GK': 'GK',
    'DL': 'DEF', 'DC': 'DEF', 'DR': 'DEF', 'DML': 'DEF', 'DMR': 'DEF',
    'DMC': 'MID', 'ML': 'MID', 'MC': 'MID', 'MR': 'MID',
    'AML': 'MID', 'AMC': 'MID', 'AMR': 'MID',
    'FL': 'FWD', 'FC': 'FWD', 'FR': 'FWD', 'FW': 'FWD', 'FWL': 'FWD', 'FWR': 'FWD',
}

_POS_ORDER = {'GK': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}

_GROUP_COLOR = {'GK': '#f1c40f', 'DEF': '#3498db', 'MID': '#2ecc71', 'FWD': '#e74c3c'}




# ============================================================================
# The page, as data
# ============================================================================
#: Tactical slot -> (x, y) on a 10 x 5 pitch, own goal at the bottom.
POSITION_XY = {
    'GK': (5, 0.3),
    'DL': (1.5, 1.5), 'DC': (5, 1.2), 'DR': (8.5, 1.5),
    'DML': (2, 2.1), 'DMC': (5, 2.1), 'DMR': (8, 2.1),
    'ML': (1.5, 2.9), 'MC': (5, 2.7), 'MR': (8.5, 2.9),
    'AML': (1.4, 3.5), 'AMC': (5, 3.5), 'AMR': (8.6, 3.5),
    'FL': (2, 4.4), 'FWL': (2, 4.4), 'FC': (5, 4.6), 'FW': (5, 4.4), 'FWR': (8, 4.4), 'FR': (8, 4.4),
}

#: Rotowire's club label -> the key ``config.TEAM_COLORS`` uses.
_TEAM_COLOUR_KEY = {
    'Manchester United': 'Man Utd',
    'Manchester City': 'Man City',
    'Tottenham Hotspur': 'Spurs',
    'Nottingham Forest': "Nott'm Forest",
    'Wolverhampton': 'Wolves',
    'West Ham United': 'West Ham',
    'Leicester City': 'Leicester',
    'Ipswich Town': 'Ipswich',
    'AFC Bournemouth': 'Bournemouth',
    'Brighton and Hove Albion': 'Brighton',
    'Newcastle United': 'Newcastle',
}

LIKELIHOOD_BANDS = [(90, '#27ae60', '90%+'), (70, '#2ecc71', '70-89%'), (50, '#f1c40f', '50-69%'),
                    (25, '#e67e22', '25-49%'), (0, '#e74c3c', '<25%')]


def team_colours(team_name: str) -> Dict[str, str]:
    """The club's colours, from any spelling of its name.

    Resolved through the club code rather than a hand-kept alias list,
    which had drifted: Rotowire writes "Brighton & Hove Albion" and "Leeds
    United", neither was listed, and both clubs drew in the default blue.
    """
    key = _TEAM_COLOUR_KEY.get(team_name, team_name)
    if key in config.TEAM_COLORS:
        return config.TEAM_COLORS[key]
    code = TEAM_FULL_TO_SHORT.get(team_name)
    for name in config.TEAM_COLORS:
        if code and TEAM_FULL_TO_SHORT.get(name) == code:
            return config.TEAM_COLORS[name]
    return {"primary": "#3498db", "secondary": "#FFFFFF"}


def likelihood_colour(start: float) -> str:
    for floor, colour, _label in LIKELIHOOD_BANDS:
        if start >= floor:
            return colour
    return LIKELIHOOD_BANDS[-1][1]


def page_lineups():
    """``(lineups_df, matchups)`` from one scrape, so the matchup list and
    the player frame cannot disagree about which fixture an index is."""
    scrape = scrape_lineups(config.ROTOWIRE_LINEUPS_URL)
    return scrape.players, scrape.matchups


def side(lineups_df: pd.DataFrame, team: str, matchup_index: int) -> pd.DataFrame:
    return lineups_df[(lineups_df['Team'] == team) & (lineups_df['MatchupIndex'] == matchup_index)]


def overview_side(players_df: pd.DataFrame, player_index=None) -> List[Dict[str, str]]:
    """One side's XI for the overview card: GK, DEF, MID, FWD in order, by
    display name where the entry resolves."""
    rows = []
    for _, row in players_df.iterrows():
        grp = _POS_GROUP.get(row['Position'], 'MID')
        name = row['Player']
        if player_index is not None:
            name = player_index.lookup(name, row.get('Team'), row['Position']).get('display_name') or name
        rows.append({'Player': name, 'Position': row['Position'], 'Group': grp,
                     'Order': _POS_ORDER.get(grp, 9)})
    rows.sort(key=lambda r: r['Order'])
    return rows


def field_players(player_df: pd.DataFrame, team_name: str, player_index=None) -> List[Dict[str, Any]]:
    """Each player's spot on the pitch, start likelihood and hover lines."""
    if player_index is None:
        player_index = EMPTY_PLAYER_INDEX
    grouped = defaultdict(list)
    for _, row in player_df.iterrows():
        grouped[row['Position']].append(row['Player'])
    out = []
    for position, players in grouped.items():
        for i, player_name in enumerate(players):
            x, y = POSITION_XY.get(position, (5, 2.75))
            if len(players) == 2 and position in ['DC', 'MC', 'FC', 'FW', 'DMC', 'AMC']:
                x += -1.5 if i == 0 else 1.5
            elif len(players) == 3 and position in ['DC', 'MC', 'FC', 'DMC', 'AMC']:
                if i == 0:
                    x -= 2.0
                elif i == 2:
                    x += 2.0
            pdata = player_index.lookup(player_name, team_name, position)
            # The app's display name once the lineup entry resolves; Rotowire
            # prints initials ("E. Martinez") that no other page uses.
            player_name = pdata.get('display_name') or player_name
            form = pdata.get('form', 0)
            status_bucket = pdata.get('status_bucket', 'Available')
            news = pdata.get('news', '')
            goals, assists = pdata.get('goals_scored', 0), pdata.get('assists', 0)
            starts, minutes = pdata.get('starts', 0), pdata.get('minutes', 0)
            start = start_likelihood_pct(pdata)
            hover = [f"<b>{player_name}</b>", f"Position: {position}",
                     f"Start Likelihood: {start:.0f}%",
                     f"Form: {form:.1f}" if form else "Form: N/A",
                     f"Total Points: {pdata.get('total_points', 0)}"]
            if goals or assists:
                hover.append(f"G: {goals} | A: {assists}")
            if starts > 0:
                hover.append(f"Starts: {starts} | Mins: {minutes}")
            if status_bucket != 'Available':
                hover.append(f"Status: {status_bucket}")
            if news:
                hover.append(f"News: {news[:50] + '...' if len(news) > 50 else news}")
            out.append({"name": player_name, "position": position, "x": x, "y": y,
                        "start": start, "opacity": max(0.4, start / 100),
                        "border": likelihood_colour(start), "hover": "<br>".join(hover)})
    return out


def card_rows(player_df: pd.DataFrame, player_index) -> List[Dict[str, Any]]:
    """The squad-detail cards: form, points, goals and assists, status, news."""
    out = []
    for _, row in player_df.iterrows():
        pdata = player_index.lookup(row['Player'], row.get('Team'), row['Position'])
        out.append({"name": pdata.get('display_name') or row['Player'], "position": row['Position'],
                    "resolved": bool(pdata),
                    "form": pdata.get('form', 0), "status": pdata.get('status_bucket', 'Available'),
                    "points": pdata.get('total_points', 0), "goals": pdata.get('goals_scored', 0),
                    "assists": pdata.get('assists', 0), "news": pdata.get('news', '')})
    return out


def pl_section(home_team: str, away_team: str) -> Optional[Dict[str, Any]]:
    """The Premier League's own predicted XI graphics and team news for one
    fixture: ``{"caption": ...}`` when there is only something to say, the
    section's content when it applies, None when it does not.

    The XIs are PNG graphics, so nothing here feeds a projection. The
    matchweek gate matters: showing last week's XI under this week's heading
    is the failure it prevents.
    """
    try:
        pl = get_pl_predicted_lineups(config.CURRENT_GAMEWEEK)
    except Exception as exc:
        _logger.warning("PL predicted lineups unavailable: %s", exc)
        return None
    if not pl.ok:
        return {"caption": "Premier League predicted line-ups: %s" % pl.note} if pl.note else None
    if pl.gameweek != config.CURRENT_GAMEWEEK:
        return {"caption": "Premier League has not published Matchweek %s predicted line-ups yet."
                           % config.CURRENT_GAMEWEEK}
    home_code, away_code = TEAM_FULL_TO_SHORT.get(home_team), TEAM_FULL_TO_SHORT.get(away_team)
    if not home_code or not away_code or (home_code, away_code) not in pl.fixtures:
        return None
    return {
        "url": pl.url, "updated": format_last_updated(pl.updated) if pl.updated else None,
        "graphics": [{"team": t, "image": pl.graphics.get(c)} for t, c in ((home_team, home_code),
                                                                       (away_team, away_code))],
        "news": [{"team": t, "text": pl.club_news.get(c)} for t, c in ((home_team, home_code),
                                                                    (away_team, away_code))
                 if pl.club_news.get(c)],
    }


# ============================================================================
# Matches already under way: what happened, not what was projected
# ============================================================================
#
# Reported from the app: Chelsea v Liverpool had finished 3-0 and the page
# still drew Rotowire's projection, with Mac Allister and Barcola marked Out
# -- both had started that morning. FPL's news had moved on to their *next*
# match (a suspension from 19 Dec), and a projection page reads every status
# as about the match it shows. Once a match kicks off, FPL publishes who
# actually started, so the page shows that instead.
import requests  # noqa: E402

from scripts.common.memo import memo  # noqa: E402

_FPL_POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

#: FPL's live ``explain`` identifiers, as a points breakdown reads them.
_EXPLAIN_LABELS = {
    "minutes": "Minutes played", "goals_scored": "Goals", "assists": "Assists",
    "clean_sheets": "Clean sheet", "goals_conceded": "Goals conceded", "own_goals": "Own goals",
    "penalties_saved": "Penalties saved", "penalties_missed": "Penalties missed",
    "yellow_cards": "Yellow card", "red_cards": "Red card", "saves": "Saves", "bonus": "Bonus",
    "defensive_contribution": "Defensive contribution",
}
_LINE_Y = {"GK": 0.3, "DEF": 1.45, "MID": 2.9, "FWD": 4.35}


@memo(ttl=60, show_spinner=False)
def _gw_fixtures(gw: int) -> list:
    try:
        r = requests.get("https://fantasy.premierleague.com/api/fixtures/", params={"event": int(gw)}, timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        _logger.warning("Could not read GW%s fixtures for match states: %s", gw, exc)
        return []


@memo(ttl=60, show_spinner=False)
def _live(gw: int) -> dict:
    """``{element_id: live element}`` for the gameweek; {} on failure."""
    try:
        r = requests.get(f"https://fantasy.premierleague.com/api/event/{int(gw)}/live/", timeout=30)
        r.raise_for_status()
        return {e["id"]: e for e in r.json().get("elements", [])}
    except Exception as exc:
        _logger.warning("Could not read GW%s live stats: %s", gw, exc)
        return {}


def match_state(home_team: str, away_team: str) -> Optional[Dict[str, Any]]:
    """The FPL fixture for a Rotowire matchup, with whether it has started
    or finished and the score; None if it cannot be matched.

    ``finished`` accepts ``finished_provisional``: FPL leaves ``finished``
    False for hours after full time while bonus is confirmed."""
    bootstrap = get_classic_bootstrap_static() or {}
    short_to_id = {t["short_name"]: t["id"] for t in bootstrap.get("teams", [])}
    h, a = (short_to_id.get(TEAM_FULL_TO_SHORT.get(t, "")) for t in (home_team, away_team))
    if h is None or a is None:
        return None
    for f in _gw_fixtures(config.CURRENT_GAMEWEEK):
        if f.get("team_h") == h and f.get("team_a") == a:
            return {"id": f["id"], "home_id": h, "away_id": a,
                    "started": bool(f.get("started")),
                    "finished": bool(f.get("finished") or f.get("finished_provisional")),
                    # Bonus stays provisional until FPL sets `finished`.
                    "confirmed": bool(f.get("finished")),
                    "minutes": f.get("minutes") or 0,
                    "home_score": f.get("team_h_score"), "away_score": f.get("team_a_score")}
    return None


def state_label(state: Optional[Dict[str, Any]]) -> Optional[str]:
    """'FT 3–0', "23' 1–0", or None before kick-off."""
    if not state or not state["started"]:
        return None
    score = f"{state['home_score'] or 0}–{state['away_score'] or 0}"
    return f"FT {score}" if state["finished"] else f"{state['minutes']}' {score}"


def actual_side(team_id: int, fixture_id: int) -> List[Dict[str, Any]]:
    """Everyone who played for ``team_id`` in ``fixture_id``: the starters
    (in squad order), then the substitutes who came on, each with minutes,
    points, goals, assists and cards from FPL's live data."""
    bootstrap = get_classic_bootstrap_static() or {}
    live = _live(config.CURRENT_GAMEWEEK)
    out = []
    for el in bootstrap.get("elements", []):
        if el.get("team") != team_id:
            continue
        entry = live.get(el["id"])
        if not entry:
            continue
        explained = [s for ex in entry.get("explain", []) if ex.get("fixture") == fixture_id
                     for s in ex.get("stats", [])]
        stats = {s["identifier"]: s["value"] for s in explained}
        minutes = stats.get("minutes", 0)
        if not minutes:
            continue
        pos = _FPL_POSITION.get(el.get("element_type"), "MID")
        points = sum(s.get("points", 0) for s in explained)
        # Every line that scored or cost a point, as FPL itemises it.
        breakdown = [{"label": _EXPLAIN_LABELS.get(s["identifier"], s["identifier"].replace("_", " ").capitalize()),
                      "value": s["value"], "points": s.get("points", 0)}
                     for s in explained if s.get("points")]
        out.append({
            "name": to_display_name(el.get("first_name"), el.get("second_name"), el.get("web_name")),
            "position": pos, "started": bool(entry["stats"].get("starts")),
            "minutes": minutes, "points": points,
            "goals": stats.get("goals_scored", 0), "assists": stats.get("assists", 0),
            "yellow": stats.get("yellow_cards", 0), "red": stats.get("red_cards", 0),
            "bonus": stats.get("bonus", 0), "breakdown": breakdown,
        })
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    out.sort(key=lambda p: (not p["started"], order[p["position"]], -p["minutes"]))
    return out


def actual_field(players: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The starters on a pitch by FPL position, one line each, spread evenly:
    FPL publishes no tactical slot, only the position."""
    starters = [p for p in players if p["started"]]
    out = []
    for line, y in _LINE_Y.items():
        group = [p for p in starters if p["position"] == line]
        for i, p in enumerate(group):
            out.append({**p, "x": 10 * (i + 1) / (len(group) + 1), "y": y})
    return out
