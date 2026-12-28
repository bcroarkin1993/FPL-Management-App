"""Classic Fixture Projections, computed: an H2H league's fixtures with win
probability and both lineups, or a total-points league's projected table.

``scripts/classic/fixture_projections.py`` renders from this module, as does
the React app through ``api/routers/classic_fixtures.py``; the golden harness
freezes the legacy page as it renders (``figures.classic_fixture_figures``),
so an unchanged baseline is the proof this extraction moved nothing.

Streamlit-free in its own body: ``week_service`` imports
`_is_gameweek_started` from here rather than from the page.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

import config
from scripts.common.error_helpers import get_logger
from scripts.common.analytics import numeric_col, simulate_auto_subs
from scripts.common.classic_squad import SOURCE_MY_TEAM, chip_intent, resolve_classic_squad
from scripts.common.display_names import display_of
from scripts.common.fixture_helpers import (
    attach_matchups, compute_key_differentials, live_player_status,
)
from scripts.common.fpl_auth import STATUS_EXPIRED, STATUS_NO_AUTH
from scripts.common.player_pool import blended_pool
from scripts.common.scraping import get_ffp_feed
from scripts.common.text_helpers import to_display_name
from scripts.common.utils import (
    find_optimal_lineup,
    get_classic_bootstrap_static,
    get_classic_h2h_record,
    get_classic_team_picks,
    get_current_gameweek,
    get_entry_details,
    get_gw_finished_teams,
    get_h2h_league_matches,
    get_league_standings,
    get_live_gameweek_stats,
    get_rotowire_player_projections,
    is_gameweek_live,
    position_converter,
)
from scripts.common.chips import CHIP_LABELS
from scripts.common.win_model import remaining_share, win_probability

POSITIONS = {
    'G': {'name': 'Goalkeeper', 'color': '#f39c12'},
    'D': {'name': 'Defenders', 'color': '#3498db'},
    'M': {'name': 'Midfielders', 'color': '#2ecc71'},
    'F': {'name': 'Forwards', 'color': '#e74c3c'},
}


def _is_gameweek_started(gw: int, bootstrap: dict) -> bool:
    """
    Check if a gameweek's deadline has passed (lineups are locked).

    Parameters:
    - gw: The gameweek number to check.
    - bootstrap: Bootstrap-static data containing events.

    Returns:
    - True if the deadline has passed, False otherwise.
    """
    events = bootstrap.get("events", [])
    event = next((e for e in events if e.get("id") == gw), None)

    if not event:
        return False

    # If the event is finished, it has definitely started
    if event.get("finished"):
        return True

    # Check deadline time
    deadline_str = event.get("deadline_time")
    if not deadline_str:
        return False

    try:
        deadline = datetime.fromisoformat(deadline_str.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        return now >= deadline
    except Exception:
        return False


def _blend_live_with_squad(squad_df: pd.DataFrame, live_stats: dict) -> pd.DataFrame:
    """
    Blend live points with projections using element_id lookup.

    For each player:
    - If they have played (has_played is True): use actual live points
    - If their match is over and they never came on: use their actual (0) points --
      an unused sub cannot score again this week, so keeping his projection in the
      blended total overstates the score for the rest of the gameweek
    - If they haven't played yet: use projected points

    Parameters:
    - squad_df: DataFrame with 'element_id' and 'Points' columns.
    - live_stats: Dict of {element_id: {points, minutes, has_played, fixture_started,
      fixture_finished}} from get_live_gameweek_stats().

    Returns:
    - DataFrame with additional columns: Live_Points, Has_Played, Fixture_Started,
      Fixture_Finished, Blended_Points.
    """
    result = squad_df.copy()
    result['Live_Points'] = 0
    result['Has_Played'] = False
    result['Fixture_Started'] = False
    result['Fixture_Finished'] = False
    result['Blended_Points'] = pd.to_numeric(result['Points'], errors='coerce').fillna(0.0)

    for idx, row in result.iterrows():
        eid = row.get('element_id')
        if eid and eid in live_stats:
            stats = live_stats[eid]
            has_played = bool(stats.get('has_played', False))
            fixture_finished = bool(stats.get('fixture_finished', False))
            result.at[idx, 'Live_Points'] = stats.get('points', 0)
            result.at[idx, 'Has_Played'] = has_played
            result.at[idx, 'Fixture_Started'] = bool(stats.get('fixture_started', False))
            result.at[idx, 'Fixture_Finished'] = fixture_finished
            if has_played or fixture_finished:
                result.at[idx, 'Blended_Points'] = stats.get('points', 0)

    return result


def _build_squad_from_elements(element_ids: list, bootstrap: dict) -> pd.DataFrame:
    """
    Build a squad dataframe from a list of element IDs.

    Unlike _build_squad_dataframe which uses picks with positions,
    this creates a squad without set positions (for optimal lineup calculation).

    Parameters:
    - element_ids: List of player element IDs.
    - bootstrap: Bootstrap-static data.

    Returns:
    - DataFrame with player info for optimal lineup calculation.
    """
    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}

    rows = []
    for element_id in element_ids:
        player = elements.get(element_id, {})
        if not player:
            continue

        raw_name = f"{player.get('first_name', '')} {player.get('second_name', '')}".strip()
        rows.append({
            "element_id": element_id,
            # `Player` is the full legal name because that is what every
            # cross-source merge keys on; `Display_Name` is what renders. See
            # CLAUDE.md's "Player Display Names" -- swapping them silently
            # degrades match rates, and it used to be the accent-stripped legal
            # name doing both jobs badly.
            "Player": raw_name or player.get("web_name", "Unknown"),
            "Display_Name": to_display_name(
                player.get("first_name", ""), player.get("second_name", ""),
                player.get("web_name", "")) or player.get("web_name", "Unknown"),
            "Web Name": player.get("web_name", "Unknown"),
            "Team": teams.get(player.get("team"), "???"),
            "Position": position_converter(player.get("element_type")),
            "squad_position": 0,  # Will be set by optimal lineup
            "is_captain": False,
            "is_vice_captain": False,
            "multiplier": 1,
        })

    return pd.DataFrame(rows)


#: How the engine labels each projected-XI source on the frame.
_XI_SOURCE_LABELS = {"rotowire": "Rotowire", "sportsgambler": "Sportsgambler"}


def _normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _apply_auto_subs(squad_df: pd.DataFrame, live_stats: dict, bootstrap: dict, gw: int = None) -> tuple:
    """
    Apply FPL auto-substitution rules to a squad during a live gameweek.

    Returns (updated_squad_df, sub_list) where sub_list is [(out_name, in_name), ...].
    """
    if squad_df.empty or not live_stats:
        return squad_df, []

    current_gw = gw or get_current_gameweek()
    finished_teams = get_gw_finished_teams(current_gw)
    if not finished_teams:
        return squad_df, []

    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
    element_to_team = {eid: p.get("team") for eid, p in elements.items()}

    return simulate_auto_subs(squad_df, live_stats, element_to_team, finished_teams)


def _build_squad_dataframe(picks: list, bootstrap: dict) -> pd.DataFrame:
    """Map element IDs from picks to player info from bootstrap data."""
    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
    teams = {t["id"]: t["short_name"] for t in bootstrap.get("teams", [])}

    rows = []
    for pick in picks:
        element_id = pick["element"]
        player = elements.get(element_id, {})

        raw_name = f"{player.get('first_name', '')} {player.get('second_name', '')}".strip()
        rows.append({
            "element_id": element_id,
            # `Player` is the full legal name because that is what every
            # cross-source merge keys on; `Display_Name` is what renders. See
            # CLAUDE.md's "Player Display Names" -- swapping them silently
            # degrades match rates, and it used to be the accent-stripped legal
            # name doing both jobs badly.
            "Player": raw_name or player.get("web_name", "Unknown"),
            "Display_Name": to_display_name(
                player.get("first_name", ""), player.get("second_name", ""),
                player.get("web_name", "")) or player.get("web_name", "Unknown"),
            "Web Name": player.get("web_name", "Unknown"),
            "Team": teams.get(player.get("team"), "???"),
            "Position": position_converter(player.get("element_type")),
            "squad_position": pick["position"],
            "is_captain": pick.get("is_captain", False),
            "is_vice_captain": pick.get("is_vice_captain", False),
            "multiplier": pick.get("multiplier", 1),
        })

    return pd.DataFrame(rows)


#: What a squad takes from the shared blend. ``Points`` is Rotowire's own number
#: (the fallback a card shows where there is no blend), the rest the engine's
#: output contract plus each projected-XI source's vote.
_POOL_COLS = ("Points", "Proj", "Proj_Start", "Start_Pct", "Proj_Src")

#: The legacy labels ``_proj_source`` carried (``blend_fixture_projections``).
_PROJ_SOURCE_LABELS = {"RW": "Rotowire", "FFP": "FFP", "RW+FFP": "Rotowire + FFP", "None": "None"}


def _squad_pool(gameweek) -> pd.DataFrame:
    """The app's one blended projection for ``gameweek`` (``player_pool.blended_pool``),
    or an empty frame if it cannot be built.

    This page used to blend each fifteen-man squad on its own -- twenty blends
    for a ten-fixture league, and every one of them without the bootstrap's
    ``chance_of_playing_next_round``, ``starts``, ``status`` or ``news``, so it
    skipped the availability ceiling and the start-history floor every other
    page applies. Reading the shared pool is both faster and the same number
    the Hub, My Week and Chip Strategy show.
    """
    try:
        pool = blended_pool(int(gameweek), config.ROTOWIRE_URL)
    except Exception as exc:
        _logger.warning("Blended pool unavailable for GW%s: %s", gameweek, exc)
        return pd.DataFrame()
    return pool if pool is not None else pd.DataFrame()


def _project_squad(squad_df: pd.DataFrame, pool: pd.DataFrame, gameweek) -> pd.DataFrame:
    """Join a squad to the shared blend **by element id** and set its fixture.

    Both sides are Classic-space (the picks and the pool both come from the
    Classic API), so the element id is a sound key here. The player's name
    stays the bootstrap's: a projection never renames a card (see the Raya /
    Rayan history in ``tests/classic/test_squad_projection_matching.py``).
    A player the pool does not price gets NaN, never a borrowed number.
    """
    out = squad_df.copy()
    if out.empty:
        return out
    cols = []
    if pool is not None and not pool.empty and "Player_ID" in pool.columns:
        cols = [c for c in pool.columns if c in _POOL_COLS or c.startswith("Start_XI__")]
        ids = pd.to_numeric(pool["Player_ID"], errors="coerce")
        ref = pool.loc[ids.notna(), cols].set_index(ids[ids.notna()].astype(int))
        ref = ref[~ref.index.duplicated()]
        keys = pd.to_numeric(out["element_id"], errors="coerce")
        for c in cols:
            out[c] = keys.map(ref[c]).values
    for c in ("Points", "Proj"):
        if c not in out.columns:
            out[c] = float("nan")
    if "Proj_Src" not in out.columns:
        out["Proj_Src"] = "None"
    out["Points"] = pd.to_numeric(out["Points"], errors="coerce")
    out["Proj_Blended"] = numeric_col(out, "Proj", 0).round(2)
    out["_proj_source"] = out["Proj_Src"].fillna("None").replace(_PROJ_SOURCE_LABELS)
    # The fixture comes from the fixture list, not from whichever projection
    # source happened to list the player (Rotowire covers only expected
    # starters, so everyone else rendered the literal string "N/A").
    return attach_matchups(out, gameweek)


def _calculate_projected_score(squad_df: pd.DataFrame, active_chip: str = None, use_blended: bool = False) -> float:
    """
    Calculate total projected score for a squad.

    - Starting XI (positions 1-11) count normally
    - Captain gets 2x (or 3x for Triple Captain)
    - Bench Boost: all 15 players count

    Parameters:
    - squad_df: DataFrame with player data.
    - active_chip: Active chip for the GW (e.g., 'bboost', '3xc').
    - use_blended: If True, use 'Blended_Points' column (live + projected) instead of 'Points'.
    """
    if squad_df.empty:
        return 0.0

    # Determine which players count
    if active_chip == "bboost":
        # Bench Boost: all players count
        active_players = squad_df.copy()
    else:
        # Normal: only starting XI (positions 1-11)
        active_players = squad_df[squad_df["squad_position"] <= 11].copy()

    # Choose points column: live mode → Blended_Points; pre-match → Proj_Blended (FFP blend) if available
    if use_blended and "Blended_Points" in active_players.columns:
        pts_col = "Blended_Points"
    elif not use_blended and "Proj_Blended" in active_players.columns:
        pts_col = "Proj_Blended"
    else:
        pts_col = "Points"

    # Calculate base points
    active_players[pts_col] = pd.to_numeric(active_players[pts_col], errors="coerce").fillna(0.0)

    # Apply captain multiplier
    captain_mult = 3 if active_chip == "3xc" else 2

    total = 0.0
    for _, row in active_players.iterrows():
        pts = row[pts_col]
        if row.get("is_captain", False):
            pts *= captain_mult
        total += pts

    return total


def _calculate_live_score(squad_df: pd.DataFrame, active_chip: str = None) -> int:
    """
    Calculate live score from Live_Points with captain multiplier applied.

    Same logic as _calculate_projected_score but uses Live_Points column.
    """
    if squad_df.empty or "Live_Points" not in squad_df.columns:
        return 0

    if active_chip == "bboost":
        active_players = squad_df
    else:
        active_players = squad_df[squad_df["squad_position"] <= 11]

    captain_mult = 3 if active_chip == "3xc" else 2

    total = 0
    for _, row in active_players.iterrows():
        pts = int(row.get("Live_Points", 0) or 0)
        if row.get("is_captain", False):
            pts *= captain_mult
        total += pts

    return total


def _format_movement(current_rank: int, projected_rank: int) -> str:
    """Format rank movement with arrow indicator."""
    if current_rank is None or projected_rank is None:
        return "-"

    diff = current_rank - projected_rank  # Positive = moving up (lower rank is better)

    if diff > 0:
        return f"↑ {diff}"
    elif diff < 0:
        return f"↓ {abs(diff)}"
    return "→ 0"


def _get_league_display_options() -> list:
    """Build list of league options for the dropdown."""
    leagues = config.FPL_CLASSIC_LEAGUE_IDS or []
    options = []

    for league in leagues:
        league_id = league["id"]
        if league["name"]:
            name = league["name"]
        else:
            data = get_league_standings(league_id)
            if data and "league" in data:
                name = data["league"].get("name", f"League {league_id}")
            else:
                name = f"League {league_id}"

        options.append({
            "id": league_id,
            "name": name,
            "display": f"{name} ({league_id})"
        })

    return options


def _fetch_squad(team_id: int, current_gw: int, bootstrap: dict, gw_started: bool) -> tuple:
    """A team's fifteen before any projection -- the network half of
    `_get_team_squad_and_lineup`, so a league's squads can be fetched in parallel.

    Returns ``(squad_df, active_chip, is_predicted)``; an empty frame where the
    squad cannot be resolved.
    """
    picks_data = None
    active_chip = None
    is_predicted = False

    # Try to get actual picks if GW has started
    if gw_started:
        picks_data = get_classic_team_picks(team_id, current_gw)

    if picks_data and picks_data.get("picks"):
        squad_df = _build_squad_dataframe(picks_data.get("picks", []), bootstrap)
        active_chip = picks_data.get("active_chip")
    else:
        # Pre-deadline. The shared resolver prefers the authenticated live squad
        # for the user's own team and otherwise reconstructs from the last
        # deadline; either way it skips Free Hit gameweeks, which this page's
        # own walk-back never did (it would rebuild the temporary FH squad).
        resolution = resolve_classic_squad(team_id, bootstrap, current_gw)

        if not resolution.ok:
            return pd.DataFrame(), None, True

        # FPL publishes an active chip only to a signed-in request, and only
        # for your own squad; a Bench Boost marked on the Transfers page is
        # the only way this page can know about it otherwise.
        active_chip = resolution.active_chip or _own_stated_chip(team_id, current_gw)

        if resolution.source == SOURCE_MY_TEAM:
            # This IS the registered lineup — real positions, real captain.
            squad_df = _build_squad_dataframe(resolution.picks, bootstrap)
        else:
            is_predicted = True
            squad_df = _build_squad_from_elements(
                [p["element"] for p in resolution.picks], bootstrap
            )
    return squad_df, active_chip, is_predicted


def _finish_squad(squad_df: pd.DataFrame, active_chip, is_predicted: bool,
                  pool: pd.DataFrame, current_gw: int) -> tuple:
    """Project a fetched squad from the shared pool and, where the lineup is
    predicted, pick its best XI and captain."""
    if squad_df.empty:
        return squad_df, active_chip, is_predicted
    squad_df = _project_squad(squad_df, pool, current_gw)

    if is_predicted:
        # Rank on the same column the team total is reported on
        # (_calculate_projected_score prefers Proj_Blended), otherwise the XI
        # and captain are chosen on raw Rotowire points while the score shown
        # comes from the blend.
        squad_df["Points"] = pd.to_numeric(squad_df["Points"], errors="coerce").fillna(0.0)
        xi_col = "Proj_Blended" if "Proj_Blended" in squad_df.columns else "Points"
        # The keeper on points *if he starts* (pick_keeper); outfield on xi_col.
        optimal_xi = find_optimal_lineup(squad_df.copy(), points_col=xi_col,
                                         start_col="Proj_Start" if xi_col == "Proj_Blended" else None)

        optimal_players = optimal_xi["Player"].tolist()
        squad_df["squad_position"] = squad_df["Player"].apply(
            lambda x: optimal_players.index(x) + 1 if x in optimal_players else 12
        )

        starting_xi = squad_df[squad_df["squad_position"] <= 11].copy()
        if not starting_xi.empty:
            max_idx = starting_xi[xi_col].idxmax()
            squad_df["is_captain"] = False
            squad_df["multiplier"] = 1
            squad_df.loc[max_idx, "is_captain"] = True
            squad_df.loc[max_idx, "multiplier"] = 2

    return squad_df, active_chip, is_predicted


def _get_team_squad_and_lineup(team_id: int, current_gw: int, bootstrap: dict,
                               pool: pd.DataFrame, gw_started: bool) -> tuple:
    """A team's squad with projections: ``(squad_df, active_chip, is_predicted)``."""
    squad_df, chip, predicted = _fetch_squad(team_id, current_gw, bootstrap, gw_started)
    return _finish_squad(squad_df, chip, predicted, pool, current_gw)


#: Squads fetched at once. FPL answers a picks request in ~0.1s; twenty of them
#: one after another were ~2s of a cold page load.
_FETCH_WORKERS = 8


def _fetch_squads(team_ids, ctx) -> Dict[Any, Any]:
    """``{team_id: (squad_df, chip, predicted) or the exception it raised}``,
    fetched in parallel. An exception is kept, not raised, so each caller meets
    it exactly where the sequential fetch used to raise it."""
    ids = list(dict.fromkeys(t for t in team_ids if t))
    if not ids:
        return {}

    def one(team_id):
        return _fetch_squad(team_id, ctx["gw"], ctx["bootstrap"], ctx["started"])

    with ThreadPoolExecutor(max_workers=min(_FETCH_WORKERS, len(ids)),
                            thread_name_prefix="squad-fetch") as pool:
        futures = {t: pool.submit(one, t) for t in ids}
    return {t: (f.exception() or f.result()) for t, f in futures.items()}


# One scale for both formats (`scripts/common/win_model.py`). The private
# name stays for the legacy page, which imports it until GW17.
from scripts.common.win_model import win_pct_color as _get_win_pct_color  # noqa: E402


def _counting_weight(squad: pd.DataFrame, chip) -> pd.Series:
    """How many times each player's points count: the XI once (all fifteen
    under Bench Boost), the captain twice (three times under Triple Captain),
    the bench not at all. The weight `remaining_share` needs, so a captain
    still to play keeps twice the uncertainty of anybody else."""
    w = pd.Series(0.0, index=squad.index)
    if squad.empty:
        return w
    counting = squad.index if chip == "bboost" else squad.index[
        pd.to_numeric(squad["squad_position"], errors="coerce") <= 11]
    w.loc[counting] = 1.0
    if "is_captain" in squad.columns:
        cap = squad["is_captain"].fillna(False).astype(bool) & w.gt(0)
        w[cap] = w[cap] * (3 if chip == "3xc" else 2)
    return w


def _share(squad, chip) -> float:
    return remaining_share(squad, _counting_weight(squad, chip))


def _live_armband(squad: pd.DataFrame, chip) -> tuple:
    """Move the armband to the vice-captain where the captain's match is over
    and he never came on -- FPL's rule, which live scoring here did not apply:
    the captain's double was charged at 0 and the vice scored single.

    Only within the players who count (the XI after auto-subs, or all fifteen
    under Bench Boost), and only where the vice did play or is still to: a
    vice who also failed to appear takes nothing. Returns ``(squad, (captain,
    vice) or None)``.
    """
    needed = {"is_captain", "is_vice_captain", "Fixture_Finished", "Has_Played"}
    if squad.empty or not needed <= set(squad.columns):
        return squad, None
    cap = squad.index[squad["is_captain"].fillna(False).astype(bool)]
    vice = squad.index[squad["is_vice_captain"].fillna(False).astype(bool)]
    if len(cap) != 1 or len(vice) != 1:
        return squad, None
    c, v = cap[0], vice[0]
    if not (bool(squad.at[c, "Fixture_Finished"]) and not bool(squad.at[c, "Has_Played"])):
        return squad, None
    counts = _counting_weight(squad.assign(is_captain=False), chip)
    if counts.get(v, 0) <= 0:
        return squad, None
    if bool(squad.at[v, "Fixture_Finished"]) and not bool(squad.at[v, "Has_Played"]):
        return squad, None
    squad = squad.copy()
    mult = 3 if chip == "3xc" else 2
    squad.at[c, "is_captain"], squad.at[c, "multiplier"] = False, 0
    squad.at[v, "is_captain"], squad.at[v, "multiplier"] = True, mult
    return squad, (display_of(squad.loc[c], default="?"), display_of(squad.loc[v], default="?"))


# ============================================================================
# The page, as data
# ============================================================================
_logger = get_logger("fpl_app.classic.fixture_service")


def _own_stated_chip(team_id, gameweek) -> Optional[str]:
    """The chip you said (on the Transfers page) you are playing this
    gameweek, for your own team only; None for anyone else's."""
    mine = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not mine or team_id is None or int(team_id) != int(mine):
        return None
    try:
        return chip_intent(team_id, int(gameweek))
    except Exception as exc:
        _logger.warning("Could not read the stated chip: %s", exc)
        return None


def squad_provenance(team_id, bootstrap, current_gw) -> List[tuple]:
    """`_squad_provenance`, plus a line when a chip you stated (rather than one
    FPL reports) is being counted."""
    out = _squad_provenance(team_id, bootstrap, current_gw)
    if not team_id:
        return out
    resolution = resolve_classic_squad(team_id, bootstrap, current_gw)
    stated = (None if (resolution.ok and resolution.active_chip)
              else _own_stated_chip(team_id, current_gw))
    if stated:
        out.append(("success",
                    f"✅ **{CHIP_LABELS.get(stated, stated)}** counted for GW{current_gw}: you "
                    f"marked it on the Transfers page. FPL does not show an active chip "
                    f"until the deadline (or to a signed-in squad), so remember to play it there."))
    return out


def _squad_provenance(team_id, bootstrap, current_gw) -> List[tuple]:
    """``[(kind, text), ...]`` saying where the user's own squad came from.

    Between gameweeks it is the squad registered at the *last* deadline, since
    FPL publishes neither pending transfers nor an active chip until the next
    deadline passes -- so a manager who had just played a wildcard once saw
    the old team presented as current. ``kind`` is warning / success / caption.
    """
    if not team_id:
        return []
    resolution = resolve_classic_squad(team_id, bootstrap, current_gw)
    if not resolution.ok:
        return []
    if resolution.auth_status == STATUS_EXPIRED:
        return [("warning",
                 "⚠️ Your FPL sign-in has expired, so this page is showing your "
                 f"**last-deadline** squad — any GW{resolution.target_gw} transfers or an "
                 "active chip are missing. Re-paste your session cookie on the "
                 "🆔 League Setup page.")]
    if resolution.source == SOURCE_MY_TEAM:
        chip = resolution.active_chip
        if chip:
            return [("success",
                     f"✅ **{CHIP_LABELS.get(chip, chip)}** is active for "
                     f"GW{resolution.target_gw} — showing your live squad from your FPL account.")]
        return [("caption", f"✅ {resolution.provenance}")]
    if resolution.local_stale:
        names = ", ".join(str(t.get("element_out")) for t in resolution.local_stale)
        return [("warning",
                 f"⚠️ You logged transfer(s) locally that FPL does not show in your squad "
                 f"(out: {names}). They have been left out of these projections.")]
    if resolution.is_stale:
        out = [("warning", f"⚠️ {resolution.provenance}")]
        if resolution.auth_status == STATUS_NO_AUTH:
            out.append(("caption",
                        "Connect your FPL account on the 🆔 League Setup page to show your "
                        "live squad here, including transfers made before the deadline."))
        return out
    if resolution.provenance:
        return [("caption", resolution.provenance)]
    return []


def league_view(league_id) -> Optional[Dict[str, Any]]:
    """The league's standings payload and whether it is head-to-head."""
    data = get_league_standings(league_id)
    if not data:
        return None
    info = data.get("league", {})
    is_h2h = info.get("league_type", "x") == "s" or info.get("scoring", "c") == "h"
    return {"data": data, "info": info, "is_h2h": is_h2h}


def _projections():
    try:
        url = config.ROTOWIRE_URL
        if url:
            return get_rotowire_player_projections(url)
    except Exception:
        pass
    return None


def h2h_context(league_id, current_gw) -> Dict[str, Any]:
    """Everything an H2H league's page reads once. ``status`` is
    ``no_bootstrap``, ``no_matches``, ``no_gw_matches``, ``no_valid`` or ``ok``."""
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        return {"status": "no_bootstrap"}
    started = _is_gameweek_started(current_gw, bootstrap)
    live = started and is_gameweek_live(current_gw)
    ctx = {"status": "ok", "gw": current_gw, "bootstrap": bootstrap, "started": started,
           "live": live, "league_id": league_id,
           "provenance": [] if started else squad_provenance(
               config.FPL_CLASSIC_TEAM_ID, bootstrap, current_gw)}
    ctx["live_stats"] = get_live_gameweek_stats(current_gw) if live else {}
    matches_data = get_h2h_league_matches(league_id, event=current_gw)
    if not matches_data or not matches_data.get("results"):
        return {**ctx, "status": "no_matches"}
    gw_matches = [m for m in matches_data["results"] if m.get("event") == current_gw]
    if not gw_matches:
        return {**ctx, "status": "no_gw_matches"}
    fixtures = []
    for match in gw_matches:
        e1, e2 = match.get("entry_1_entry"), match.get("entry_2_entry")
        n1, n2 = match.get("entry_1_name", "Unknown"), match.get("entry_2_name", "Unknown")
        if e1 and e2:
            fixtures.append({"display": f"{n1} vs {n2}", "team1_id": e1, "team2_id": e2,
                             "team1_name": n1, "team2_name": n2})
    if not fixtures:
        return {**ctx, "status": "no_valid"}
    ctx["fixtures"] = fixtures
    ctx["projections"] = _projections()
    ctx["ffp_feed"] = get_ffp_feed()
    ctx["pool"] = _squad_pool(current_gw)
    # The league's own spread, as Chip Strategy and Season Odds measure it,
    # not the flat 15 this page used to assume.
    from scripts.common.h2h import h2h_sigma
    ctx["sigma"], ctx["n_hist"] = h2h_sigma(league_id)
    my_team = config.FPL_CLASSIC_TEAM_ID
    ctx["default_index"] = next((i for i, f in enumerate(fixtures)
                                 if my_team and my_team in (f["team1_id"], f["team2_id"])), 0)
    return ctx


def h2h_caption(ctx) -> str:
    if ctx["live"]:
        return "🔴 **LIVE**: Scores update as players finish. Projected points shown for players yet to play."
    sigma, n = ctx["sigma"], ctx.get("n_hist", 0)
    note = f"σ≈{sigma:.2f} from {n} historical scores" if n > 0 else f"σ≈{sigma:.2f} (default)"
    return f"Win probability model: P(A>B) = Φ((μA−μB)/√(2σ²)). {note}"


def _side(team_id, ctx, fetched=None):
    """One side's projected squad; ``fetched`` is `_fetch_squads`' result, if any."""
    raw = (fetched or {}).get(team_id)
    if raw is None:
        raw = _fetch_squad(team_id, ctx["gw"], ctx["bootstrap"], ctx["started"])
    if isinstance(raw, BaseException):
        raise raw
    return _finish_squad(*raw, ctx["pool"], ctx["gw"])


def h2h_overview(ctx, progress=None) -> List[Dict[str, Any]]:
    """Every fixture's projected (or live) score and win probability, from the
    same squads and scoring the detail view uses."""
    live, live_stats, sigma = ctx["live"], ctx["live_stats"] or {}, ctx["sigma"]
    fetched = _fetch_squads([t for f in ctx["fixtures"]
                             for t in (f["team1_id"], f["team2_id"])], ctx)
    rows = []
    for i, fixture in enumerate(ctx["fixtures"]):
        try:
            squad_1, chip_1, _ = _side(fixture["team1_id"], ctx, fetched)
            squad_2, chip_2, _ = _side(fixture["team2_id"], ctx, fetched)
            if squad_1.empty or squad_2.empty:
                continue
            if live and live_stats:
                squad_1, _ = _apply_auto_subs(squad_1, live_stats, ctx["bootstrap"], gw=ctx["gw"])
                squad_2, _ = _apply_auto_subs(squad_2, live_stats, ctx["bootstrap"], gw=ctx["gw"])
            orig_1 = _calculate_projected_score(squad_1, chip_1)
            orig_2 = _calculate_projected_score(squad_2, chip_2)
            if live and live_stats:
                squad_1, _ = _live_armband(_blend_live_with_squad(squad_1, live_stats), chip_1)
                squad_2, _ = _live_armband(_blend_live_with_squad(squad_2, live_stats), chip_2)
                blended_1 = _calculate_projected_score(squad_1, chip_1, use_blended=True)
                blended_2 = _calculate_projected_score(squad_2, chip_2, use_blended=True)
                live_1 = _calculate_live_score(squad_1, chip_1)
                live_2 = _calculate_live_score(squad_2, chip_2)
            else:
                blended_1, blended_2, live_1, live_2 = orig_1, orig_2, None, None
            shares = ((_share(squad_1, chip_1), _share(squad_2, chip_2))
                      if live and live_stats else (1.0, 1.0))
            p1 = win_probability(blended_1, blended_2, sigma, *shares)
            rows.append({"team1": fixture["team1_name"], "blended1": blended_1, "live1": live_1,
                         "orig1": orig_1, "pct1": p1 * 100, "pct2": (1.0 - p1) * 100,
                         "blended2": blended_2, "live2": live_2, "orig2": orig_2,
                         "team2": fixture["team2_name"]})
        except Exception:
            continue
        finally:
            if progress:
                progress((i + 1) / len(ctx["fixtures"]))
    return rows


def lineup_cards(squad_df: pd.DataFrame, is_live: bool, active_chip=None) -> List[Dict[str, Any]]:
    """A side's XI (all fifteen under Bench Boost) grouped by position, each
    card with what it shows: name, club, fixture, captaincy, live status and
    points, and the sources leaving him out where the projected XIs split."""
    df = squad_df.copy() if active_chip == "bboost" else squad_df[squad_df["squad_position"] <= 11].copy()
    groups = []
    for code in ['G', 'D', 'M', 'F']:
        info = POSITIONS.get(code, {'name': code, 'color': '#888'})
        players = df[df['Position'] == code]
        if players.empty:
            continue
        cards = []
        for _, row in players.iterrows():
            # Missing is not zero, and zero is not missing: `x or fallback`
            # printed "proj: nan" for a player with no blend (Reece James) and
            # swapped a blend of exactly 0 -- a player written off -- for
            # Rotowire's raw points.
            proj_pts = pd.to_numeric(row.get("Points", 0), errors="coerce")
            proj_pts = 0.0 if pd.isna(proj_pts) else float(proj_pts)
            display_pts = pd.to_numeric(row.get("Proj_Blended"), errors="coerce")
            display_pts = proj_pts if pd.isna(display_pts) else float(display_pts)
            is_captain = bool(row.get("is_captain", False))
            card = {"name": display_of(row, default="Unknown"), "team": row.get("Team", ""),
                    "matchup": row.get("Matchup", ""), "is_captain": is_captain,
                    "status": None, "live": None, "proj": None, "xi_out": xi_split_sources(row)}
            if is_live and "Has_Played" in row.index:
                live_pts = row.get("Live_Points", 0) or 0
                has_played = bool(row.get("Has_Played", False))
                card["status"] = live_player_status(
                    has_played, bool(row.get("Fixture_Finished", False)),
                    bool(row.get("Fixture_Started", False)))
                if is_captain:
                    mult = 3 if active_chip == "3xc" else 2
                    card["live"] = live_pts * mult if has_played else live_pts
                    card["proj"] = display_pts * mult
                else:
                    card["live"], card["proj"] = live_pts, display_pts
            else:
                card["proj"] = display_pts * (3 if active_chip == "3xc" else 2) if is_captain else display_pts
            cards.append(card)
        groups.append({"position": code, "name": info['name'], "color": info['color'], "players": cards})
    return groups


def bench_cards(bench_df: pd.DataFrame, is_live: bool, active_chip=None) -> List[Dict[str, Any]]:
    """The bench in auto-sub order -- the reserve keeper first, then the
    outfield three by projection. Empty under Bench Boost, where all fifteen
    are already in the lineup."""
    if bench_df.empty or active_chip == "bboost":
        return []
    bench_df = bench_df.copy()
    bench_df['Points'] = pd.to_numeric(bench_df.get('Points', 0), errors='coerce').fillna(0.0)
    bench_df['Proj_Blended'] = pd.to_numeric(bench_df.get('Proj_Blended'), errors='coerce').fillna(bench_df['Points'])
    sort_col = 'Proj_Blended' if bench_df['Proj_Blended'].gt(0).any() else 'Points'
    gk_rows = bench_df[bench_df['Position'] == 'G'] if 'Position' in bench_df.columns else pd.DataFrame()
    out_rows = (bench_df[bench_df['Position'] != 'G'].sort_values(sort_col, ascending=False)
                if 'Position' in bench_df.columns else bench_df.sort_values(sort_col, ascending=False))
    ordered = pd.concat([gk_rows, out_rows])
    labels = ['GK Sub'] + [f'{i+1}{"st" if i==0 else "nd" if i==1 else "rd"} Sub' for i in range(len(out_rows))]
    cards = []
    for i, (_, row) in enumerate(ordered.iterrows()):
        team, position = row.get('Team', ''), row.get('Position', '')
        card = {"label": labels[i] if i < len(labels) else f'{i}th Sub',
                "name": display_of(row, default="Unknown"),
                "meta": f"{team} · {position}" if team and position else team or position,
                "proj": float(row['Proj_Blended']), "status": None, "live": None}
        if is_live and 'Has_Played' in row.index:
            card["live"] = row.get('Live_Points', 0) or 0
            card["status"] = live_player_status(
                bool(row.get('Has_Played', False)), bool(row.get('Fixture_Finished', False)),
                bool(row.get('Fixture_Started', False)))
        cards.append(card)
    return cards


def xi_split_sources(row) -> List[str]:
    """The projected-XI sources leaving him out, where another names him --
    empty unless they genuinely disagree (a source with no opinion is no vote).
    """
    out_names, in_names = [], []
    for key, label in _XI_SOURCE_LABELS.items():
        val = pd.to_numeric(row.get("Start_XI__%s" % key), errors="coerce")
        if pd.isna(val):
            continue
        (out_names if float(val) <= 0 else in_names).append(label)
    return out_names if (out_names and in_names) else []


def _captain_info(squad_1, squad_2, live, predicted):
    cap_1 = squad_1[squad_1['is_captain'] == True] if 'is_captain' in squad_1.columns else pd.DataFrame()  # noqa: E712
    cap_2 = squad_2[squad_2['is_captain'] == True] if 'is_captain' in squad_2.columns else pd.DataFrame()  # noqa: E712
    if cap_1.empty and cap_2.empty:
        return None
    col = 'Blended_Points' if (live and 'Blended_Points' in squad_1.columns) else 'Points'

    def one(rows):
        if rows.empty:
            return "N/A", 0, 2
        r = rows.iloc[0]
        return (display_of(r, default="N/A"), float(r.get(col, 0) or 0),
                int(r.get('multiplier', 2) or 2))
    n1, p1, m1 = one(cap_1)
    n2, p2, m2 = one(cap_2)
    return {"team1_captain": n1, "team1_captain_pts": p1, "team1_multiplier": m1,
            "team2_captain": n2, "team2_captain_pts": p2, "team2_multiplier": m2,
            "is_predicted": predicted}


def h2h_detail(ctx, fixture) -> Optional[Dict[str, Any]]:
    """One fixture in full, or None where either squad cannot be loaded."""
    live, live_stats, bootstrap, gw = ctx["live"], ctx["live_stats"], ctx["bootstrap"], ctx["gw"]
    fetched = _fetch_squads([fixture["team1_id"], fixture["team2_id"]], ctx)
    squad_1, chip_1, predicted_1 = _side(fixture["team1_id"], ctx, fetched)
    squad_2, chip_2, predicted_2 = _side(fixture["team2_id"], ctx, fetched)
    if squad_1.empty or squad_2.empty:
        return None
    subs_1, subs_2 = [], []
    arm_1 = arm_2 = None
    if live and live_stats:
        squad_1, subs_1 = _apply_auto_subs(squad_1, live_stats, bootstrap, gw=gw)
        squad_2, subs_2 = _apply_auto_subs(squad_2, live_stats, bootstrap, gw=gw)
        squad_1, arm_1 = _live_armband(_blend_live_with_squad(squad_1, live_stats), chip_1)
        squad_2, arm_2 = _live_armband(_blend_live_with_squad(squad_2, live_stats), chip_2)
    bench_1 = squad_1[squad_1['squad_position'] > 11].sort_values('squad_position').copy()
    bench_2 = squad_2[squad_2['squad_position'] > 11].sort_values('squad_position').copy()
    orig_1 = _calculate_projected_score(squad_1, chip_1)
    orig_2 = _calculate_projected_score(squad_2, chip_2)
    if live and live_stats:
        score_1 = _calculate_projected_score(squad_1, chip_1, use_blended=True)
        score_2 = _calculate_projected_score(squad_2, chip_2, use_blended=True)
        live_1, live_2 = _calculate_live_score(squad_1, chip_1), _calculate_live_score(squad_2, chip_2)
    else:
        score_1, score_2, live_1, live_2 = orig_1, orig_2, None, None
    shares = ((_share(squad_1, chip_1), _share(squad_2, chip_2))
              if live and live_stats else (1.0, 1.0))
    p1 = win_probability(score_1, score_2, ctx["sigma"], *shares)
    n1, n2 = fixture["team1_name"], fixture["team2_name"]
    subs = [f"{n1}: {o} -> {i}" for o, i in subs_1] + [f"{n2}: {o} -> {i}" for o, i in subs_2]
    for name, arm in ((n1, arm_1), (n2, arm_2)):
        if arm:
            subs.append(f"{name}: armband {arm[0]} -> {arm[1]} (vice-captain)")
    starters_1 = squad_1.copy() if chip_1 == 'bboost' else squad_1[squad_1['squad_position'] <= 11].copy()
    starters_2 = squad_2.copy() if chip_2 == 'bboost' else squad_2[squad_2['squad_position'] <= 11].copy()
    diff_col = 'Blended_Points' if (live and 'Blended_Points' in starters_1.columns) else 'Points'
    diffs = compute_key_differentials(starters_1, starters_2, n1, n2, points_col=diff_col)

    def side(name, squad, bench, chip, predicted, score, orig, live_pts):
        return {"name": name, "chip": chip, "predicted": predicted, "score": score,
                "pre_match": orig, "live": live_pts,
                "lineup": lineup_cards(squad, live, chip), "bench": bench_cards(bench, live, chip),
                "squad": squad, "bench_frame": bench}
    return {"p_team1": p1, "subs": subs, "diffs": diffs,
            "captain_info": _captain_info(squad_1, squad_2, live, predicted_1 or predicted_2),
            "any_predicted": predicted_1 or predicted_2,
            "teams": [side(n1, squad_1, bench_1, chip_1, predicted_1, score_1, orig_1, live_1),
                      side(n2, squad_2, bench_2, chip_2, predicted_2, score_2, orig_2, live_2)]}


def h2h_history(league_id, fixture) -> Optional[Dict[str, Any]]:
    h2h = get_classic_h2h_record(league_id, fixture["team1_id"], fixture["team2_id"])
    total = h2h["wins"] + h2h["draws"] + h2h["losses"]
    if total <= 0:
        return None
    matches = (pd.DataFrame([{"Gameweek": f"GW{m['gameweek']}",
                              fixture["team1_name"]: m["my_pts"],
                              fixture["team2_name"]: m["opp_pts"], "Result": m["outcome"]}
                             for m in reversed(h2h["matches"])])
               if h2h["matches"] else None)
    return {"wins": h2h["wins"], "draws": h2h["draws"], "losses": h2h["losses"],
            "t1_pct": h2h["wins"] / total * 100, "t2_pct": h2h["losses"] / total * 100,
            "matches": matches}


def leaderboard_context(current_gw) -> Dict[str, Any]:
    """What a total-points league's table reads once; ``status`` is
    ``no_bootstrap`` or ``ok``."""
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        return {"status": "no_bootstrap"}
    started = _is_gameweek_started(current_gw, bootstrap)
    live = started and is_gameweek_live(current_gw)
    projections = _projections()
    feed = get_ffp_feed()
    return {"status": "ok", "gw": current_gw, "bootstrap": bootstrap, "started": started,
            "live": live, "projections": projections, "ffp_feed": feed,
            "pool": _squad_pool(current_gw),
            "projections_available": projections is not None and not projections.empty,
            "provenance": [] if started else squad_provenance(
                config.FPL_CLASSIC_TEAM_ID, bootstrap, current_gw),
            "live_stats": get_live_gameweek_stats(current_gw) if live else {}}


def my_team_name():
    my_team_id = config.FPL_CLASSIC_TEAM_ID
    if my_team_id:
        entry = get_entry_details(my_team_id)
        if entry:
            return entry.get("name")
    return None


def leaderboard(ctx, results, num_teams, progress=None) -> Dict[str, Any]:
    """Every analysed team's projected gameweek and total, the projected rank
    and the movement it implies. ``df`` is the full frame, ``table`` the
    displayed one."""
    live, live_stats = ctx["live"], ctx["live_stats"]
    rows, any_predicted = [], False
    fetched = _fetch_squads([e.get("entry") for e in results[:num_teams]], ctx)
    for i, entry in enumerate(results[:num_teams]):
        team_id, team_name = entry.get("entry"), entry.get("entry_name", "Unknown")
        squad_df, chip, predicted = _side(team_id, ctx, fetched)
        any_predicted = any_predicted or predicted
        projected_gw, live_gw, blended_gw = 0.0, 0, 0.0
        if not squad_df.empty:
            if live and live_stats:
                squad_df, _ = _apply_auto_subs(squad_df, live_stats, ctx["bootstrap"], gw=ctx["gw"])
            projected_gw = _calculate_projected_score(squad_df, chip)
            if live and live_stats:
                squad_df, _ = _live_armband(_blend_live_with_squad(squad_df, live_stats), chip)
                blended_gw = _calculate_projected_score(squad_df, chip, use_blended=True)
                live_gw = _calculate_live_score(squad_df, chip)
            else:
                blended_gw = projected_gw
        current_total = entry.get("total", 0)
        rows.append({"team_id": team_id, "Team": team_name,
                     "Manager": entry.get("player_name", "Unknown"),
                     "Current Rank": entry.get("rank", i + 1), "Current Total": current_total,
                     "Live GW": live_gw, "Proj GW": projected_gw, "Blended GW": blended_gw,
                     "Proj Total": current_total + blended_gw,
                     "Chip": chip.upper() if chip else "", "Predicted": predicted})
        if progress:
            progress((i + 1) / num_teams, f"Processing {team_name}...")
    df = pd.DataFrame(rows)
    df = df.sort_values("Proj Total", ascending=False).reset_index(drop=True)
    df["Proj Rank"] = df.index + 1
    df["Movement"] = df.apply(lambda r: _format_movement(r["Current Rank"], r["Proj Rank"]), axis=1)
    df = df.sort_values("Current Rank").reset_index(drop=True)
    if live:
        table = df[["Current Rank", "Team", "Manager", "Current Total", "Live GW", "Blended GW",
                    "Proj GW", "Proj Total", "Proj Rank", "Movement", "Chip"]].copy()
        table.columns = ["Rank", "Team", "Manager", "Current", "Live GW", "Blended GW",
                         "Orig Proj", "Proj Total", "Proj Rank", "Movement", "Chip"]
        for c in ("Blended GW", "Orig Proj", "Proj Total"):
            table[c] = table[c].apply(lambda x: f"{x:.1f}")
    else:
        table = df[["Current Rank", "Team", "Manager", "Current Total", "Proj GW", "Proj Total",
                    "Proj Rank", "Movement", "Chip"]].copy()
        table.columns = ["Rank", "Team", "Manager", "Current", "Proj GW", "Proj Total",
                         "Proj Rank", "Movement", "Chip"]
        for c in ("Proj GW", "Proj Total"):
            table[c] = table[c].apply(lambda x: f"{x:.1f}")
    return {"df": df, "table": table, "any_predicted": any_predicted}


def my_leaderboard_line(df, team_name, live, team_id=None) -> Optional[str]:
    """Your row, found by entry id -- a name is not a join key: two managers
    in this league who never renamed their squads are both "Change Name"."""
    if team_id is None:
        team_id = config.FPL_CLASSIC_TEAM_ID
    if not team_name or not team_id or "team_id" not in df.columns:
        return None
    mine = df[pd.to_numeric(df["team_id"], errors="coerce") == int(team_id)]
    if mine.empty:
        return None
    row = mine.iloc[0]
    if live:
        return (f"**Your Team ({team_name}):** "
                f"Current Rank: {row['Current Rank']} | "
                f"Live GW: {row['Live GW']} | "
                f"Blended GW: {row['Blended GW']:.1f} | "
                f"Projected Total: {row['Proj Total']:.1f} | "
                f"Projected Rank: {row['Proj Rank']} ({row['Movement']})")
    return (f"**Your Team ({team_name}):** "
            f"Current Rank: {row['Current Rank']} | "
            f"Projected GW: {row['Proj GW']:.1f} | "
            f"Projected Total: {row['Proj Total']:.1f} | "
            f"Projected Rank: {row['Proj Rank']} ({row['Movement']})")


def win_pct_color(pct: float) -> str:
    return _get_win_pct_color(pct)
