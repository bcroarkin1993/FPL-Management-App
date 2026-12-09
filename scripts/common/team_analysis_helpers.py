# scripts/common/team_analysis_helpers.py
"""
Shared helpers for Team Analysis pages (Draft and Classic).

Provides:
- Best Clubs: Top contributing EPL clubs by points
- Season Best 11: Valid soccer lineup of top performers
- Team MVP: Best scoring player with detailed stats
"""

import pandas as pd
from scripts.common.lazy_streamlit import st  # render module; see lazy_streamlit
from typing import Dict, List, Optional, Any

from scripts.common.utils import get_classic_bootstrap_static
from scripts.common.text_helpers import ordinal
from scripts.common.memo import memo

#: Defensive contribution a player needs in one match to earn its 2 points:
#: clearances, blocks, interceptions and tackles for a defender; those plus
#: recoveries for a midfielder or forward. Goalkeepers cannot earn it.
DC_THRESHOLD = {'DEF': 10, 'MID': 12, 'FWD': 12}
DC_POINTS = 2


@memo(ttl=3600)
def _match_history(element_id: int) -> list:
    """One Classic element's per-match rows from element-summary, or []."""
    import requests
    try:
        resp = requests.get("https://fantasy.premierleague.com/api/element-summary/%s/" % element_id,
                            timeout=30)
        resp.raise_for_status()
        return resp.json().get("history", []) or []
    except Exception:
        return []


def dc_returns(element_id: int, position: str) -> Optional[int]:
    """Matches in which the player reached his position's defensive-
    contribution threshold, so scored its 2 points; None for a goalkeeper or
    when the history cannot be read. The season's DC *count* alone cannot say
    this: 154 could be ten 15s or fifteen 10s."""
    threshold = DC_THRESHOLD.get(position)
    if threshold is None:
        return None
    rows = _match_history(element_id)
    if not rows:
        return None
    return sum(1 for r in rows if (r.get("defensive_contribution") or 0) >= threshold)


def get_best_clubs(player_data: List[Dict], top_n: int = 3) -> pd.DataFrame:
    """
    Aggregate points by EPL club and return top N clubs.

    Args:
        player_data: List of dicts with keys: player, position, total_points, team
        top_n: Number of top clubs to return

    Returns:
        DataFrame with columns: Rank, Club, Points, Players
    """
    if not player_data:
        return pd.DataFrame(columns=['Rank', 'Club', 'Points', 'Players'])

    # Aggregate points by club
    club_points = {}
    club_players = {}

    for p in player_data:
        club = p.get('team', 'Unknown')
        pts = p.get('total_points', 0)
        player_name = p.get('display') or p.get('player', 'Unknown')

        if club not in club_points:
            club_points[club] = 0
            club_players[club] = []

        club_points[club] += pts
        club_players[club].append(player_name)

    # Create sorted list
    sorted_clubs = sorted(club_points.items(), key=lambda x: x[1], reverse=True)[:top_n]

    rows = []
    for i, (club, pts) in enumerate(sorted_clubs, 1):
        players = club_players[club]
        rows.append({
            'Rank': i,
            'Club': club,
            'Points': pts,
            'Players': ', '.join(players),
        })

    return pd.DataFrame(rows)


def get_season_best_11(player_data: List[Dict]) -> Dict[str, Any]:
    """
    Select the best 11 players forming a valid soccer formation.

    Valid formations: 1 GK + 3-5 DEF + 3-5 MID + 1-3 FWD = 11

    Args:
        player_data: List of dicts with keys: player, position, total_points, team

    Returns:
        Dict with:
            - formation: str (e.g., "4-4-2")
            - players: List of player dicts sorted by position
            - total_points: int
    """
    if not player_data:
        return {'formation': 'N/A', 'players': [], 'total_points': 0}

    # Map position names to standard
    pos_map = {'GK': 'GK', 'DEF': 'DEF', 'MID': 'MID', 'FWD': 'FWD'}

    # Group by position and sort by points
    by_position = {'GK': [], 'DEF': [], 'MID': [], 'FWD': []}

    for p in player_data:
        pos = p.get('position', '').upper()
        pos = pos_map.get(pos, pos)
        if pos in by_position:
            by_position[pos].append(p)

    for pos in by_position:
        by_position[pos] = sorted(by_position[pos], key=lambda x: x.get('total_points', 0), reverse=True)

    # Try different valid formations and pick the one with max points
    # Formations: DEF-MID-FWD
    formations = [
        (3, 4, 3), (3, 5, 2), (4, 3, 3), (4, 4, 2), (4, 5, 1),
        (5, 3, 2), (5, 4, 1), (5, 2, 3),
    ]

    best_formation = None
    best_lineup = []
    best_total = -1

    for num_def, num_mid, num_fwd in formations:
        # Check if we have enough players at each position
        if (len(by_position['GK']) < 1 or
            len(by_position['DEF']) < num_def or
            len(by_position['MID']) < num_mid or
            len(by_position['FWD']) < num_fwd):
            continue

        # Build lineup
        lineup = (
            by_position['GK'][:1] +
            by_position['DEF'][:num_def] +
            by_position['MID'][:num_mid] +
            by_position['FWD'][:num_fwd]
        )

        total = sum(p.get('total_points', 0) for p in lineup)

        if total > best_total:
            best_total = total
            best_lineup = lineup
            best_formation = f"{num_def}-{num_mid}-{num_fwd}"

    if not best_lineup:
        # Fallback: just return top 11 by points
        all_players = sorted(player_data, key=lambda x: x.get('total_points', 0), reverse=True)[:11]
        return {
            'formation': 'Best Available',
            'players': all_players,
            'total_points': sum(p.get('total_points', 0) for p in all_players)
        }

    return {
        'formation': best_formation,
        'players': best_lineup,
        'total_points': best_total
    }


def get_team_mvp(player_data: List[Dict], bootstrap_data: Optional[Dict] = None) -> Optional[Dict]:
    """
    Find the MVP (best scoring player) with detailed stats.

    Args:
        player_data: List of dicts with keys: player, position, total_points, team
        bootstrap_data: Optional bootstrap-static data for extra stats

    Returns:
        Dict with: player, team, position, total_points, goals, assists, starts
        or None if no players
    """
    if not player_data:
        return None

    # Find top scorer
    mvp = max(player_data, key=lambda x: x.get('total_points', 0))

    result = {
        'player': mvp.get('display') or mvp.get('player', 'Unknown'),
        'code': mvp.get('code'),
        'team': mvp.get('team', '???'),
        'position': mvp.get('position', '???'),
        'total_points': mvp.get('total_points', 0),
        'goals': 0,
        'assists': 0,
        'starts': 0,
        'clean_sheets': 0,
        'saves': 0,
        'defensive_contribution': 0,
        'dc_returns': None,
        'bonus': 0,
    }

    # Try to enrich with bootstrap data
    if bootstrap_data:
        elements = bootstrap_data.get('elements', [])
        # By player code, which both FPL APIs agree on; a Draft MVP looked up
        # by web_name in the Classic bootstrap is a name join across id
        # spaces, and two players can share a web_name.
        code = mvp.get('code')
        for elem in elements:
            if (elem.get('code') == code) if code is not None else (elem.get('web_name') == mvp.get('player')):
                result['goals'] = elem.get('goals_scored', 0)
                result['assists'] = elem.get('assists', 0)
                # Use 'starts' field from FPL API (games with 60+ minutes)
                result['starts'] = elem.get('starts', 0)
                # What a defender or keeper is actually paid for: a card of
                # goals and assists alone read 0 and 2 for a defender whose
                # points came from 5 clean sheets and 9 DC returns.
                result['clean_sheets'] = elem.get('clean_sheets', 0)
                result['saves'] = elem.get('saves', 0)
                result['defensive_contribution'] = elem.get('defensive_contribution', 0)
                result['bonus'] = elem.get('bonus', 0)
                result['dc_returns'] = dc_returns(elem.get('id'), result['position'])
                break

    return result


def get_classic_mvp_with_captain_stats(
    team_id: int,
    player_data: List[Dict],
    bootstrap_data: Optional[Dict] = None
) -> Optional[Dict]:
    """
    Find MVP for Classic FPL with captain stats.

    Returns MVP dict plus captain_points and times_captained fields.
    """
    from scripts.common.utils import get_classic_team_picks, get_current_gameweek

    mvp = get_team_mvp(player_data, bootstrap_data)
    if not mvp:
        return None

    # Add captain stats
    mvp['captain_points'] = 0
    mvp['times_captained'] = 0
    mvp['captain_appearances'] = 0

    # Find the element_id for the MVP
    if not bootstrap_data:
        return mvp

    mvp_element_id = None
    for elem in bootstrap_data.get('elements', []):
        if (elem.get('code') == mvp.get('code')) if mvp.get('code') is not None \
                else (elem.get('web_name') == mvp['player']):
            mvp_element_id = elem.get('id')
            break

    if not mvp_element_id:
        return mvp

    # Check each gameweek for captain picks
    current_gw = get_current_gameweek()
    captain_gws = []
    total_captain_pts = 0

    for gw in range(1, current_gw + 1):
        try:
            picks_data = get_classic_team_picks(team_id, gw)
            if not picks_data:
                continue

            picks = picks_data.get('picks', [])
            for pick in picks:
                if pick.get('element') == mvp_element_id and pick.get('is_captain'):
                    captain_gws.append(gw)
                    # Get the points scored that GW (with captain multiplier)
                    multiplier = pick.get('multiplier', 2)
                    entry_history = picks_data.get('entry_history', {})
                    # We'd need live points to get exact captain contribution
                    break
        except Exception:
            continue

    mvp['times_captained'] = len(captain_gws)
    mvp['captain_appearances'] = len(captain_gws)

    return mvp


POS_ORDER = {'GK': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}


def player_breakdown(players: list, names: Optional[Dict[int, str]] = None) -> pd.DataFrame:
    """Each player's season points, by position then points.

    Selects its columns by name. It used to *assign* four names to whatever
    the records carried, and once they gained ``element_id`` and ``gw_count``
    that raised -- silently ending the page here, so the breakdown, Bench
    Analysis and the composition viewer never rendered. ``names`` maps each
    record's ``element_id`` (in the caller's id space) to a display name,
    since the records carry FPL's ``web_name``.
    """
    df = pd.DataFrame(players)
    names = names or {}
    player = df.apply(lambda r: names.get(r.get("element_id")) or r.get("display") or r.get("player"), axis=1)
    out = pd.DataFrame({"Player": player, "Position": df["position"],
                        "Total Points": df["total_points"], "Team": df["team"]})
    out["_o"] = out["Position"].map(POS_ORDER)
    return out.sort_values(["_o", "Total Points"], ascending=[True, False]).drop(columns=["_o"])



def mvp_stats(mvp: Optional[Dict], is_classic: bool = False) -> List[Dict[str, Any]]:
    """The MVP card's figures, chosen by position: what a goalkeeper or
    defender is paid for is clean sheets, saves and defensive contribution,
    not goals. ``label``, ``value``, ``colour`` and an optional ``sub``."""
    if not mvp:
        return []
    pos = mvp.get('position')
    stat = lambda label, value, colour, sub=None: {"label": label, "value": value, "colour": colour, "sub": sub}
    out = [stat("Points", mvp.get('total_points', 0), "#4ecca3"), stat("Starts*", mvp.get('starts', 0), "#9b59b6")]
    if pos in ("GK", "DEF"):
        out.append(stat("Clean sheets", mvp.get('clean_sheets', 0), "#2ecc71"))
    if pos == "GK":
        out.append(stat("Saves", mvp.get('saves', 0), "#f39c12"))
    dc = mvp.get('dc_returns')
    if pos in ("DEF", "MID") and dc is not None:
        out.append(stat("DC returns", dc, "#1abc9c", "+%d pts" % (dc * DC_POINTS)))
    if pos != "GK":
        out += [stat("Goals", mvp.get('goals', 0), "#e74c3c"), stat("Assists", mvp.get('assists', 0), "#3498db")]
    out.append(stat("Bonus", mvp.get('bonus', 0), "#ffd700"))
    if is_classic and 'times_captained' in mvp:
        out.append(stat("Captained", mvp['times_captained'], "#f39c12"))
    return out


def season_highlights(
    player_data: List[Dict],
    bootstrap_data: Optional[Dict] = None,
    team_id: Optional[int] = None,
    is_classic: bool = False,
    top_clubs: int = 3,
) -> Optional[Dict[str, Any]]:
    """Best XI, MVP and best clubs as data, or None before any gameweek.

    The one place both pages and the API read these from; the render
    functions below draw what this returns.
    """
    if not player_data:
        return None
    best_11 = get_season_best_11(player_data)
    players = sorted(best_11['players'],
                     key=lambda x: (POS_ORDER.get(x.get('position', 'FWD'), 4), -x.get('total_points', 0)))
    if is_classic and team_id:
        mvp = get_classic_mvp_with_captain_stats(team_id, player_data, bootstrap_data)
    else:
        mvp = get_team_mvp(player_data, bootstrap_data)
    clubs = get_best_clubs(player_data, top_clubs)
    return {
        "best_11": {"formation": best_11['formation'], "total_points": best_11['total_points'],
                    "players": [{"position": p.get('position', '?'), "player": p.get('display') or p.get('player', 'Unknown'),
                                 "team": p.get('team', '???'), "total_points": p.get('total_points', 0)}
                                for p in players]},
        "mvp": mvp,
        "mvp_stats": mvp_stats(mvp, is_classic),
        "clubs": [] if clubs.empty else clubs.to_dict("records"),
    }


def render_best_clubs_section(player_data: List[Dict], top_n: int = 3, min_height: int = 0):
    """Render the Best Clubs section with styled cards."""
    st.markdown("##### 🏆 Best Clubs")

    clubs_df = get_best_clubs(player_data, top_n)

    if clubs_df.empty:
        st.info("No club data available yet.")
        return

    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    colors = {1: "#ffd700", 2: "#c0c0c0", 3: "#cd7f32"}

    # Build all clubs as single HTML block with more padding for height
    clubs_html = ""
    for _, row in clubs_df.iterrows():
        rank = row['Rank']
        medal = medals.get(rank, "")
        color = colors.get(rank, "#666")

        clubs_html += f'''<div style="display:flex;align-items:center;padding:10px 15px;margin-bottom:9px;background:linear-gradient(90deg,rgba(26,26,46,0.9) 0%,rgba(22,33,62,0.7) 100%);border-left:4px solid {color};border-radius:6px;">
<span style="font-size:1.8em;margin-right:15px;">{medal}</span>
<div style="flex:1;">
<div style="color:#e0e0e0;font-weight:bold;font-size:1.1em;">{row['Club']}</div>
<div style="color:#888;font-size:0.9em;margin-top:4px;">{row['Players']}</div>
</div>
<div style="color:{color};font-weight:bold;font-size:1.4em;">{row['Points']}</div>
</div>'''

    # Wrap in container with optional min-height
    min_height_style = f"min-height:{min_height}px;" if min_height > 0 else ""
    html = f'''<div style="border:1px solid #333;border-radius:10px;padding:15px;background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);{min_height_style}">
{clubs_html}
</div>'''

    st.markdown(html, unsafe_allow_html=True)


def render_season_best_11(player_data: List[Dict]):
    """Render the Season Best 11 section with formation display."""
    st.markdown("##### ⭐ Season Best XI")

    best_11 = get_season_best_11(player_data)

    if not best_11['players']:
        st.info("Not enough player data to form a Best XI.")
        return

    # Position colors
    pos_colors = {'GK': '#f39c12', 'DEF': '#3498db', 'MID': '#2ecc71', 'FWD': '#e74c3c'}
    pos_order = {'GK': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}

    # Sort players by position
    sorted_players = sorted(best_11['players'], key=lambda x: (pos_order.get(x.get('position', 'FWD'), 4), -x.get('total_points', 0)))

    # Build all player rows - centered name with good spacing
    player_rows = ""
    for p in sorted_players:
        pos = p.get('position', '?')
        color = pos_colors.get(pos, '#666')
        player_name = p.get('display') or p.get('player', 'Unknown')
        team = p.get('team', '???')
        pts = p.get('total_points', 0)

        player_rows += f'''<div style="display:flex;align-items:center;padding:8px 12px;margin-bottom:6px;background:rgba(255,255,255,0.05);border-radius:5px;">
<span style="background:{color};color:#fff;padding:3px 8px;border-radius:4px;font-size:0.85em;font-weight:bold;min-width:36px;text-align:center;">{pos}</span>
<span style="color:#e0e0e0;font-size:1.05em;flex:1;text-align:center;padding:0 10px;">{player_name}</span>
<span style="color:#888;font-size:0.9em;min-width:40px;text-align:center;">{team}</span>
<span style="color:#4ecca3;font-weight:bold;font-size:1.05em;min-width:40px;text-align:right;">{pts}</span>
</div>'''

    # Complete card HTML with min-height to match right column
    html = f'''<div style="border:1px solid #333;border-radius:10px;padding:12px;background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);min-height:450px;">
<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;margin-bottom:10px;background:rgba(0,0,0,0.3);border-radius:6px;">
<div><div style="color:#888;font-size:0.8em;">Formation</div><div style="color:#4ecca3;font-weight:bold;font-size:1.3em;">{best_11['formation']}</div></div>
<div style="text-align:right;"><div style="color:#888;font-size:0.8em;">Total Points</div><div style="color:#ffd700;font-weight:bold;font-size:1.3em;">{best_11['total_points']}</div></div>
</div>
{player_rows}
</div>'''

    st.markdown(html, unsafe_allow_html=True)


def render_team_mvp(
    player_data: List[Dict],
    bootstrap_data: Optional[Dict] = None,
    team_id: Optional[int] = None,
    is_classic: bool = False,
    min_height: int = 0
):
    """Render the Team MVP section with stats card."""
    st.markdown("##### 👑 Team MVP")

    if is_classic and team_id:
        mvp = get_classic_mvp_with_captain_stats(team_id, player_data, bootstrap_data)
    else:
        mvp = get_team_mvp(player_data, bootstrap_data)

    if not mvp:
        st.info("No MVP data available yet.")
        return

    stats_html = "".join(
        f'''<div style="text-align:center;padding:8px 10px;"><div style="color:{x['colour']};font-size:1.5em;font-weight:bold;">{x['value']}</div><div style="color:#888;font-size:0.8em;">{x['label']}</div>{f'<div style="color:#666;font-size:0.7em;">{x["sub"]}</div>' if x["sub"] else ""}</div>'''
        for x in mvp_stats(mvp, is_classic))

    # MVP Card as single HTML string with optional min-height
    min_height_style = f"min-height:{min_height}px;" if min_height > 0 else ""
    html = f'''<div style="border:2px solid #ffd700;border-radius:12px;padding:20px;background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;{min_height_style}">
<div style="font-size:2.2em;margin-bottom:8px;">👑</div>
<div style="color:#ffd700;font-size:1.4em;font-weight:bold;">{mvp['player']}</div>
<div style="color:#aaa;font-size:0.95em;margin-bottom:15px;">{mvp['team']} • {mvp['position']}</div>
<div style="display:flex;justify-content:space-around;flex-wrap:wrap;">{stats_html}</div>
<div style="color:#666;font-size:0.75em;margin-top:12px;font-style:italic;">*Starts and the other figures are his season totals; Points are scored while on your team. A DC return is a match reaching the defensive-contribution threshold (2 pts).</div>
</div>'''

    st.markdown(html, unsafe_allow_html=True)


def render_season_highlights(
    player_data: List[Dict],
    bootstrap_data: Optional[Dict] = None,
    team_id: Optional[int] = None,
    is_classic: bool = False
):
    """
    Render the complete Season Highlights section with proper layout.

    Layout: Best XI (left, tall) | MVP + Best Clubs stacked (right)
    """
    if not player_data:
        st.info("Season highlights will appear once you have gameweek data.")
        return

    col_left, col_right = st.columns([1, 1])

    with col_left:
        render_season_best_11(player_data)

    with col_right:
        # MVP gets ~40% of height, Best Clubs gets ~60%
        render_team_mvp(player_data, bootstrap_data, team_id, is_classic, min_height=180)
        st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)
        render_best_clubs_section(player_data, top_n=3, min_height=220)


def build_classic_season_history_df(
    past_seasons: List[Dict], season_notes: Dict[str, Dict], league_history_records: List[Dict]
) -> pd.DataFrame:
    """
    Build the Classic Season History display table: Season/Points/Rank/%
    Finish are all live from FPL's entry-history endpoint (never stored —
    FPL keeps the full account history forever, including a `rank_percentage`
    field per season). League Placements — which private mini-league(s) you
    were in and how you placed within them — has no live source at all (FPL's
    API has no concept of a private league in this endpoint), so that's the
    one piece manually entered via League Setup's Classic League History
    section.

    Parameters
    ----------
    past_seasons : the `past` list from get_classic_team_history()'s response
        (each dict has season_name/total_points/rank/rank_percentage).
    season_notes : config.get_classic_season_notes() — {season: {"pct_finish": float}}.
        Fallback only, for the rare case a season's live data is missing
        rank_percentage.
    league_history_records : config.get_classic_league_history_records() —
        [{"season", "league_id", "league_name", "manual_stats": {"rank", ...}}, ...].

    Returns a DataFrame with columns: Season, Points, Rank, % Finish, League Placements.
    """
    past_df = pd.DataFrame(past_seasons).rename(columns={
        "season_name": "Season", "total_points": "Points", "rank": "Rank",
    })
    display_df = past_df[["Season", "Points", "Rank"]].copy()
    display_df["Points"] = display_df["Points"].apply(lambda x: f"{x:,}" if pd.notna(x) else "N/A")
    display_df["Rank"] = display_df["Rank"].apply(lambda x: f"{x:,}" if pd.notna(x) and x else "N/A")

    placements_by_season = {}
    for rec in league_history_records:
        rank = (rec.get("manual_stats") or {}).get("rank")
        if rank:
            placements_by_season.setdefault(rec["season"], []).append(
                f"{rec.get('league_name') or 'Unnamed'} ({ordinal(rank)})"
            )

    live_pct_by_season = dict(zip(past_df["Season"], past_df.get("rank_percentage", pd.Series(dtype=object))))

    def _pct_finish(season):
        live = live_pct_by_season.get(season)
        if live is not None and pd.notna(live):
            return f"{float(live):g}%"
        manual = season_notes.get(season, {}).get("pct_finish")
        return f"{manual:g}%" if manual is not None else "—"

    display_df["% Finish"] = display_df["Season"].apply(_pct_finish)
    display_df["League Placements"] = display_df["Season"].apply(
        lambda s: ", ".join(placements_by_season.get(s, [])) or "—"
    )
    return display_df
