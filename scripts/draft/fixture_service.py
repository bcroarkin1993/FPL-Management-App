"""Draft Fixture Projections, computed: every fixture's projected (or live)
score and win probability, and each side's lineup, bench and differentials.

``scripts/draft/fixture_projections.py`` renders from this module, as does the
React app through ``api/routers/draft_fixtures.py``. The golden harness
freezes the legacy page as it renders (``figures.draft_fixture_figures``), so
an unchanged baseline is the proof this extraction moved nothing.

Live stats are keyed on the **Classic** element id, and so is every frame's
``Player_ID`` here (see "Player identity" in CLAUDE.md).
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Dict, List, Optional

import pandas as pd

import config
from scripts.common.analytics import blend_fixture_projections, numeric_col, simulate_auto_subs
from scripts.common.display_names import display_map, resolve_display
from scripts.common.error_helpers import get_logger
from scripts.common.fixture_helpers import (
    attach_matchups,
    compute_key_differentials,
    live_player_status,
)
from scripts.common.scraping import get_ffp_feed
from scripts.common.utils import (
    find_optimal_lineup,
    format_team_name,
    get_classic_bootstrap_static,
    get_current_gameweek,
    get_draft_h2h_record,
    get_fpl_player_mapping,
    get_gameweek_fixtures,
    get_gw_finished_teams,
    get_historical_team_scores,
    get_live_gameweek_stats,
    get_rotowire_player_projections,
    get_team_actual_lineup,
    get_team_composition_for_gameweek,
    get_team_id_by_name,
    is_gameweek_live,
    merge_fpl_players_and_projections,
)

_logger = get_logger("fpl_app.draft.fixture_projections")

POSITIONS = {
    'G': {'name': 'Goalkeeper', 'color': '#f39c12', 'short': 'GK'},
    'D': {'name': 'Defenders', 'color': '#3498db', 'short': 'DEF'},
    'M': {'name': 'Midfielders', 'color': '#2ecc71', 'short': 'MID'},
    'F': {'name': 'Forwards', 'color': '#e74c3c', 'short': 'FWD'},
}


def _blend_live_with_projections(team_df: pd.DataFrame, live_stats: dict, player_mapping: dict) -> pd.DataFrame:
    """
    Blend live points with projections for players who haven't played yet.

    For each player:
    - If they have played (minutes > 0): use actual points
    - If their match is over and they never came on: use their actual (0) points --
      an unused sub cannot score any more this week, so holding his projection in
      the team total quietly overstates the score for the rest of the gameweek
    - Otherwise: use projected points

    Matching prefers 'Player_ID' (the FPL element id) when the frame carries it.
    Name matching is a fallback only: this frame's names come from the projection
    source, so "Igor Thiago" never reached the bootstrap's "Igor Thiago Nascimento
    Rodrigues" and he showed as Upcoming through a full 90 minutes.

    Returns DataFrame with additional columns:
    - 'Live_Points': actual points scored (0 if not played)
    - 'Has_Played': bool indicating if player has played
    - 'Fixture_Started' / 'Fixture_Finished': state of the player's own match
    - 'Blended_Points': live points if their match is done, projected if not
    """
    from scripts.common.player_matching import canonical_normalize

    result = team_df.copy()

    # Name fallback for a row with no element id: a name (web or legal, as
    # given or normalised) that identifies exactly one player, at his club
    # where the frame says which. Every frame on this page carries the id, so
    # this is a safety net, not a path -- and it must never overrule the id:
    # it once ran after it, so Rayan Cherki's row took Bournemouth's Rayan's
    # live points through the shared name "Rayan".
    by_name: dict = {}
    for eid, pdata in player_mapping.items():
        if isinstance(pdata, dict):
            for n in (pdata.get('Web_Name'), pdata.get('Player')):
                if n:
                    for key in {n, canonical_normalize(n)}:
                        by_name.setdefault(key, set()).add((eid, pdata.get('Team')))

    def _by_name(name, team):
        cands = by_name.get(name) or by_name.get(canonical_normalize(name)) or set()
        if team:
            cands = {c for c in cands if c[1] == team} or set()
        ids = {c[0] for c in cands}
        return next(iter(ids)) if len(ids) == 1 else None

    result['Live_Points'] = 0
    result['Has_Played'] = False
    result['Fixture_Started'] = False
    result['Fixture_Finished'] = False
    result['Blended_Points'] = result['Points'].fillna(0)

    id_col = 'Player_ID' if 'Player_ID' in result.columns else (
        'element_id' if 'element_id' in result.columns else None
    )
    team_col = 'Team' if 'Team' in result.columns else None

    for idx in result.index:
        element_id = None
        if id_col is not None:
            raw_id = result.at[idx, id_col]
            if pd.notna(raw_id):
                try:
                    element_id = int(raw_id)
                except (TypeError, ValueError):
                    element_id = None
        if element_id is None:
            element_id = _by_name(str(idx), result.at[idx, team_col] if team_col else None)

        if element_id and element_id in live_stats:
            stats = live_stats[element_id]
            has_played = bool(stats.get('has_played', False))
            fixture_finished = bool(stats.get('fixture_finished', False))
            result.at[idx, 'Live_Points'] = stats.get('points', 0)
            result.at[idx, 'Has_Played'] = has_played
            result.at[idx, 'Fixture_Started'] = bool(stats.get('fixture_started', False))
            result.at[idx, 'Fixture_Finished'] = fixture_finished

            if has_played or fixture_finished:
                result.at[idx, 'Blended_Points'] = stats.get('points', 0)

    return result


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# League-wide prior for the spread of single-gameweek team scores, used whenever
# real history can't produce a usable estimate. Never let sigma reach 0: the win
# probability is Phi(diff / sqrt(2*sigma^2)), so a near-zero sigma turns a 1-point
# projection edge into a ~100% win call.
_DEFAULT_SCORE_STD = 15.0


def _weekly_score_std(df: pd.DataFrame) -> Optional[float]:
    """Std of single-gameweek team scores from a historical scores frame.

    Prefers the per-gameweek column ('points'/'score') over the cumulative
    season running total ('total_points') -- the model wants the spread of one
    week's scores, and the std of a monotonically increasing season total is a
    completely different (and much larger) number.

    Unplayed gameweeks are dropped: the Draft API returns a full 38-gameweek
    grid from day one, so preseason every row is 0 and the std collapses to 0.
    A gameweek is treated as unplayed only when *every* team scored 0 -- an
    individual 0 is left in, since it could in principle be a real result.

    Returns None when no usable estimate can be made.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None

    col = next((c for c in ('points', 'score', 'total_points') if c in df.columns), None)
    if col is None:
        return None
    if col == 'total_points' and 'event' in df.columns:
        # Cumulative totals -- recover per-gameweek scores by differencing per team.
        key = 'entry_id' if 'entry_id' in df.columns else ('entry_name' if 'entry_name' in df.columns else None)
        if key:
            tmp = df[[key, 'event', 'total_points']].copy()
            tmp['total_points'] = pd.to_numeric(tmp['total_points'], errors='coerce')
            tmp = tmp.sort_values([key, 'event'])
            tmp['__weekly'] = tmp.groupby(key)['total_points'].diff().fillna(tmp['total_points'])
            df, col = tmp, '__weekly'

    scores = df[[col] + (['event'] if 'event' in df.columns else [])].copy()
    scores[col] = pd.to_numeric(scores[col], errors='coerce')
    scores = scores.dropna(subset=[col])

    # Drop gameweeks nobody has played yet (every team on 0).
    if 'event' in scores.columns:
        played = scores.groupby('event')[col].transform(lambda g: (g != 0).any())
        scores = scores[played]
    elif not (scores[col] != 0).any():
        return None

    s = scores[col]
    if len(s) < 2:
        return None
    std = float(s.std(ddof=1))
    if not math.isfinite(std) or std <= 0:
        return None
    return std


def _estimate_score_std(league_id: int) -> tuple[float, int]:
    """
    Returns (std, n) for historical single-team weekly scores if available.
    Tries: scripts.common.utils.get_historical_team_scores(league_id).
    Fallback: CSV path in config.HISTORICAL_SCORES_CSV (or 'data/historical_team_scores.csv').
    Final fallback: (_DEFAULT_SCORE_STD, 0) — a reasonable league-wide prior.

    n is 0 whenever the returned std is the prior rather than a real estimate, so
    callers can label it as a default in the UI.
    """
    # Try utils function if it exists
    try:
        hist = get_historical_team_scores(league_id)
    except Exception:
        hist = None
    std = _weekly_score_std(hist)
    if std is not None:
        return std, int(len(hist))

    # Try CSV from config or default path
    try:
        csv_path = getattr(config, 'HISTORICAL_SCORES_CSV', 'data/historical_team_scores.csv')
        df = pd.read_csv(csv_path)
        std = _weekly_score_std(df)
        if std is not None:
            return std, int(len(df))
    except Exception:
        pass
    return _DEFAULT_SCORE_STD, 0  # conservative default if nothing available


def _winprob_denom(sigma: float) -> float:
    """sqrt(2*sigma^2) for P(A>B) = Phi((muA - muB) / denom).

    Falls back to the league prior rather than 1.0 when sigma is missing or
    degenerate -- a denominator of 1.0 makes a 1-point projection edge read as
    an ~85% win, which is what this guard exists to prevent.
    """
    if sigma is None or not math.isfinite(sigma) or sigma <= 0:
        sigma = _DEFAULT_SCORE_STD
    return math.sqrt(2.0 * (sigma ** 2))


def analyze_fixture_projections(fixture, league_id, projections_df, use_actual_lineup: bool = False,
                                live_stats: dict = None, ffp_df=None):
    """
    Returns two DataFrames representing lineups and points for each team in a fixture,
    sorted by position (GK, DEF, MID, FWD) and then by descending projected points within each position.

    Parameters:
    - fixture (str): The selected fixture, formatted as "Team1 (Player1) vs Team2 (Player2)".
    - league_id (int): The ID of the FPL Draft league.
    - projections_df (DataFrame): DataFrame containing player projections from Rotowire.
    - use_actual_lineup (bool): If True, use the manager's actual starting 11 picks.
                                If False, calculate the optimal lineup by projections.
    - live_stats (dict): Live gameweek stats for auto-sub simulation. If provided with
                         use_actual_lineup=True, auto-subs are applied before filtering to starters.

    Returns:
    - Tuple: (team1_df, team2_df, team1_name, team2_name, bench1_df, bench2_df) or
             (team1_df, team2_df, team1_name, team2_name, bench1_df, bench2_df, subs1, subs2) when live_stats provided.
    """
    # Normalize the apostrophes in the fixture string
    # Apostrophes only. `normalize_apostrophes` also lowercases, and the team
    # names are cut from this string: "RIP Gary's Boys" came out "rip gary's
    # boys" and `format_team_name` could only guess the capitals back ("Rip",
    # "Bigbobbygolazofc"). `get_team_id_by_name` lowercases both sides itself.
    fixture = unicodedata.normalize('NFKC', str(fixture)).replace("\u2019", "'").strip()

    # Extract the team names only (ignore player names inside parentheses)
    team1_name = fixture.split(' vs ')[0].split(' (')[0].strip()
    team2_name = fixture.split(' vs ')[1].split(' (')[0].strip()

    # Get the team ids based on the team names
    team1_id = get_team_id_by_name(league_id, team1_name)
    team2_id = get_team_id_by_name(league_id, team2_name)

    # Get the current gameweek
    gameweek = get_current_gameweek()

    subs1, subs2 = [], []
    bench1_df = bench2_df = pd.DataFrame()

    if use_actual_lineup:
        # Use actual picks from the FPL Draft API (full 15-player squad)
        team1_actual = get_team_actual_lineup(team1_id, gameweek)
        team2_actual = get_team_actual_lineup(team2_id, gameweek)

        # Apply auto-subs if live stats provided
        if live_stats and not team1_actual.empty and not team2_actual.empty:
            # Rename Player_ID to element_id for simulate_auto_subs compatibility
            for df in [team1_actual, team2_actual]:
                if 'Player_ID' in df.columns and 'element_id' not in df.columns:
                    df['element_id'] = df['Player_ID']

            finished_teams = get_gw_finished_teams(gameweek)
            if finished_teams:
                bootstrap = get_classic_bootstrap_static()
                if bootstrap:
                    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
                    element_to_team = {eid: p.get("team") for eid, p in elements.items()}

                    team1_actual, subs1 = simulate_auto_subs(
                        team1_actual, live_stats, element_to_team, finished_teams
                    )
                    team2_actual, subs2 = simulate_auto_subs(
                        team2_actual, live_stats, element_to_team, finished_teams
                    )

        # Filter to starters and extract bench (squad_position 12-15)
        if 'squad_position' in team1_actual.columns:
            team1_starters = team1_actual[team1_actual['squad_position'] <= 11].copy()
            team2_starters = team2_actual[team2_actual['squad_position'] <= 11].copy()
            team1_bench_raw = team1_actual[team1_actual['squad_position'] > 11].copy()
            team2_bench_raw = team2_actual[team2_actual['squad_position'] > 11].copy()
        else:
            team1_starters = team1_actual[team1_actual['Is_Starter'] == True].copy()
            team2_starters = team2_actual[team2_actual['Is_Starter'] == True].copy()
            team1_bench_raw = team1_actual[team1_actual['Is_Starter'] == False].copy()
            team2_bench_raw = team2_actual[team2_actual['Is_Starter'] == False].copy()

        # Merge starters with projections. Carry Player_ID through: the merge takes
        # matched names from the projection source, and live stats are keyed on the
        # FPL element id -- without it the live lookup falls back to name matching.
        team1_df = merge_fpl_players_and_projections(
            team1_starters[['Player', 'Team', 'Position', 'Player_ID']],
            projections_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank']],
            carry_cols=['Player_ID'],
        )
        team2_df = merge_fpl_players_and_projections(
            team2_starters[['Player', 'Team', 'Position', 'Player_ID']],
            projections_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank']],
            carry_cols=['Player_ID'],
        )

        # Blend starters with FFP
        # Fixtures come from the fixture list, not from whichever projection
        # source listed the player. Rotowire covers only expected starters, so
        # everyone else fell through merge_fpl_players_and_projections' unmatched
        # branch and rendered the literal string "N/A" beside a real projection.
        team1_df = attach_matchups(team1_df, config.CURRENT_GAMEWEEK)
        team2_df = attach_matchups(team2_df, config.CURRENT_GAMEWEEK)

        team1_df = blend_fixture_projections(team1_df, ffp_df)
        team2_df = blend_fixture_projections(team2_df, ffp_df)

        # Merge bench players with projections
        if not team1_bench_raw.empty:
            _bench1_carry = [c for c in ('squad_position', 'Player_ID') if c in team1_bench_raw.columns]
            bench1_merged = merge_fpl_players_and_projections(
                team1_bench_raw[['Player', 'Team', 'Position'] + _bench1_carry],
                projections_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank']],
                carry_cols=_bench1_carry,
            )
            bench1_merged = attach_matchups(bench1_merged, config.CURRENT_GAMEWEEK)
            bench1_merged = blend_fixture_projections(bench1_merged, ffp_df)
            bench1_df = bench1_merged.set_index('Player') if 'Player' in bench1_merged.columns else bench1_merged
        if not team2_bench_raw.empty:
            _bench2_carry = [c for c in ('squad_position', 'Player_ID') if c in team2_bench_raw.columns]
            bench2_merged = merge_fpl_players_and_projections(
                team2_bench_raw[['Player', 'Team', 'Position'] + _bench2_carry],
                projections_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank']],
                carry_cols=_bench2_carry,
            )
            bench2_merged = attach_matchups(bench2_merged, config.CURRENT_GAMEWEEK)
            bench2_merged = blend_fixture_projections(bench2_merged, ffp_df)
            bench2_df = bench2_merged.set_index('Player') if 'Player' in bench2_merged.columns else bench2_merged
    else:
        # Use optimal lineup calculation (original behavior)
        team1_composition = get_team_composition_for_gameweek(league_id, team1_id, gameweek)
        team2_composition = get_team_composition_for_gameweek(league_id, team2_id, gameweek)

        # Merge full squad with projections, then split into optimal XI + bench
        # carry_cols as in the actual-lineup branch above: the merge takes
        # matched rows' names from the projection source, so without this the
        # element id does not survive -- and the projection engine then cannot
        # apply anything keyed on it, including Rotowire's projected-XI start
        # signal. This branch is the one that runs *pre-deadline*, which is when
        # a projection is read.
        team1_full = merge_fpl_players_and_projections(
            team1_composition, projections_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank']],
            carry_cols=['Player_ID'],
        )
        team2_full = merge_fpl_players_and_projections(
            team2_composition, projections_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank']],
            carry_cols=['Player_ID'],
        )
        # As above: merge_fpl_players_and_projections writes the literal string
        # "N/A" into Matchup for anyone Rotowire did not list, and this branch --
        # the one that runs pre-deadline, when there are no picks to read -- was
        # the path the fixture-list backfill missed.
        team1_full = attach_matchups(team1_full, config.CURRENT_GAMEWEEK)
        team2_full = attach_matchups(team2_full, config.CURRENT_GAMEWEEK)
        team1_full = blend_fixture_projections(team1_full, ffp_df)
        team2_full = blend_fixture_projections(team2_full, ffp_df)
        team1_df = team1_full.copy()
        team2_df = team2_full.copy()

    # Check if 'Points' column exists
    if 'Points' not in team1_df or 'Points' not in team2_df:
        print("Error: 'Points' column not found in one or both dataframes.")
        return None

    # Fill NaN values in 'Points' column with 0.0
    team1_df['Points'] = pd.to_numeric(team1_df['Points'], errors='coerce').fillna(0.0)
    team2_df['Points'] = pd.to_numeric(team2_df['Points'], errors='coerce').fillna(0.0)

    if not use_actual_lineup:
        # Find the optimal lineup (top 11 players) for each team. Rank on the same
        # column the team total is reported on, otherwise the XI is chosen on raw
        # Rotowire points while the score shown comes from the blend.
        # Test the frames actually passed, not team1_full: find_optimal_lineup no
        # longer substitutes 'Points' silently, and these are column selections
        # of team1_full rather than team1_full itself.
        _xi_col = ('Proj_Blended'
                   if 'Proj_Blended' in team1_df.columns and 'Proj_Blended' in team2_df.columns
                   else 'Points')
        team1_df = find_optimal_lineup(team1_df, points_col=_xi_col)
        team2_df = find_optimal_lineup(team2_df, points_col=_xi_col)

        # Bench = players not in the optimal XI, sorted by blended proj pts desc (optimal auto-sub order)
        _bench_sort = 'Proj_Blended' if 'Proj_Blended' in team1_full.columns else 'Points'
        if 'Player' in team1_df.columns and 'Player' in team1_full.columns:
            selected1 = set(team1_df['Player'].tolist())
            bench1_raw = team1_full[~team1_full['Player'].isin(selected1)].sort_values(_bench_sort, ascending=False)
            bench1_df = bench1_raw.set_index('Player')
        if 'Player' in team2_df.columns and 'Player' in team2_full.columns:
            selected2 = set(team2_df['Player'].tolist())
            bench2_raw = team2_full[~team2_full['Player'].isin(selected2)].sort_values(_bench_sort, ascending=False)
            bench2_df = bench2_raw.set_index('Player')

    # Define the position order for sorting; prefer Blended_Points within each position
    position_order = ['G', 'D', 'M', 'F']
    _sort_col = 'Proj_Blended' if 'Proj_Blended' in team1_df.columns else 'Points'
    for df in [team1_df, team2_df]:
        df['Position'] = pd.Categorical(df['Position'], categories=position_order, ordered=True)
        df.sort_values(by=['Position', _sort_col], ascending=[True, False], inplace=True)

    # Select the final columns to use (include blend columns when present).
    # Player_ID rides along so the live blend can join on the element id.
    _extra = [c for c in ('Proj_Blended', '_proj_source', 'Player_ID') if c in team1_df.columns]
    team1_df = team1_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank'] + _extra]
    team2_df = team2_df[['Player', 'Team', 'Position', 'Matchup', 'Points', 'Pos Rank'] + _extra]

    # Format team DataFrames to use player names as the index
    team1_df.set_index('Player', inplace=True)
    team2_df.set_index('Player', inplace=True)

    # Return the final DataFrames, team names, bench, and subs (if live)
    if live_stats is not None:
        return team1_df, team2_df, team1_name, team2_name, bench1_df, bench2_df, subs1, subs2
    return team1_df, team2_df, team1_name, team2_name, bench1_df, bench2_df


def _get_win_pct_color(pct: float) -> str:
    """
    Returns a color on a red-to-green gradient based on win percentage.
    Uses a compressed scale so colors diverge more quickly from 50%.

    0-35% = strong red
    35-45% = red to yellow
    45-55% = yellow (narrow band)
    55-65% = yellow to green
    65-100% = strong green
    """
    if pct <= 35:
        # Strong red
        return "rgb(220, 53, 69)"  # Bootstrap danger red
    elif pct <= 45:
        # Red to Yellow (35-45%)
        ratio = (pct - 35) / 10
        r = 220 + int((255 - 220) * ratio)  # 220 to 255
        g = 53 + int((193 - 53) * ratio)    # 53 to 193
        b = 69 - int((69 - 7) * ratio)      # 69 to 7
        return f"rgb({r}, {g}, {b})"
    elif pct <= 55:
        # Yellow zone (45-55%) - narrow band
        ratio = (pct - 45) / 10
        r = 255 - int((255 - 200) * ratio)  # 255 to 200
        g = 193 + int((200 - 193) * ratio)  # 193 to 200
        b = 7 + int((80 - 7) * ratio)       # 7 to 80
        return f"rgb({r}, {g}, {b})"
    elif pct <= 65:
        # Yellow to Green (55-65%)
        ratio = (pct - 55) / 10
        r = 200 - int((200 - 40) * ratio)   # 200 to 40
        g = 200 - int((200 - 167) * ratio)  # 200 to 167
        b = 80 - int((80 - 69) * ratio)     # 80 to 69
        return f"rgb({r}, {g}, {b})"
    else:
        # Strong green (65%+)
        return "rgb(40, 167, 69)"  # Bootstrap success green


def remaining_share(team_df: pd.DataFrame) -> float:
    """How much of a side's projection is still to be played: 1.0 before the
    gameweek, 0.0 once every player's match is over.

    Weighted by each player's projection, so a goalkeeper still to play leaves
    less open than a premium forward. A player whose match is under way counts
    as wholly open -- he can still score -- which errs towards uncertainty.
    """
    if 'Fixture_Finished' not in team_df.columns or team_df.empty:
        return 1.0
    proj = numeric_col(team_df, 'Proj_Blended', float('nan')).fillna(
        numeric_col(team_df, 'Points', 0.0)).clip(lower=0)
    still_open = ~team_df['Fixture_Finished'].fillna(False).astype(bool)
    total = float(proj.sum())
    if total <= 0:
        return 1.0 if still_open.any() else 0.0
    return float(proj[still_open].sum()) / total


def win_probability(score1: float, score2: float, sigma: float,
                    share1: float = 1.0, share2: float = 1.0) -> float:
    """P(side 1 finishes ahead), with each side's spread scaled by how much of
    its gameweek is left.

    ``Phi((mu1 - mu2) / sqrt(sigma^2 * (share1 + share2)))``: before kick-off
    both shares are 1 and this is the familiar ``sqrt(2 sigma^2)``. The old
    form kept the full-week spread to the final whistle, so a 37-38 result
    with nobody left to play read 48% -- a decided match priced as a coin toss.
    With nothing left on either side the result is the probability: 1, 0, or
    0.5 for a tie.
    """
    sigma_eff = _winprob_denom(sigma) / math.sqrt(2.0)   # degenerate sigma -> prior
    var = (sigma_eff ** 2) * (max(0.0, share1) + max(0.0, share2))
    if var <= 0:
        return 1.0 if score1 > score2 else 0.0 if score1 < score2 else 0.5
    return _normal_cdf((score1 - score2) / math.sqrt(var))


# ============================================================================
# The page, as data
# ============================================================================
def page_context(league_id) -> Dict[str, Any]:
    """Everything the page reads once: the gameweek and whether it is live, the
    live stats, the fixtures, both projection sources and the league's sigma.

    ``status`` is ``no_fixtures``, ``no_projections`` or ``ok``.
    """
    gw = config.CURRENT_GAMEWEEK
    live = is_gameweek_live(gw)
    live_stats = get_live_gameweek_stats(gw) if live else {}
    # Re-keyed into the Classic element id space, because it is used to resolve
    # a name to an id that is then looked up in `live_stats` -- Classic ids.
    # `get_fpl_player_mapping()` is the Draft bootstrap, and the two APIs number
    # 64 of 669 players differently.
    player_mapping = {}
    if live:
        from scripts.common.element_ids import draft_to_classic_ids
        raw = get_fpl_player_mapping() or {}
        mapping = draft_to_classic_ids()
        player_mapping = ({mapping[eid]: v for eid, v in raw.items() if eid in mapping}
                          if mapping else raw)
    ctx = {"gameweek": gw, "is_live": live, "live_stats": live_stats,
           "player_mapping": player_mapping, "league_id": league_id,
           "fixtures": get_gameweek_fixtures(league_id, gw) or []}
    if not ctx["fixtures"]:
        return {**ctx, "status": "no_fixtures"}
    ctx["projections"] = get_rotowire_player_projections(config.ROTOWIRE_URL)
    ctx["ffp_feed"] = get_ffp_feed()
    ctx["ffp_df"] = ctx["ffp_feed"].df
    if ctx["projections"] is None or ctx["projections"].empty:
        return {**ctx, "status": "no_projections"}
    ctx["sigma"], ctx["n_hist"] = _estimate_score_std(league_id)
    return {**ctx, "status": "ok"}


def _analyse(fixture, ctx):
    live = ctx["is_live"]
    return analyze_fixture_projections(
        fixture, ctx["league_id"], ctx["projections"], use_actual_lineup=live,
        live_stats=ctx["live_stats"] if live else None, ffp_df=ctx["ffp_df"])


def overview(ctx) -> List[Dict[str, Any]]:
    """One row per fixture: each side's projected (or live + projected) score
    and win probability, from the same analysis the detail view uses -- so the
    two can never disagree about a fixture."""
    live_stats, mapping, live = ctx["live_stats"] or {}, ctx["player_mapping"] or {}, ctx["is_live"]
    rows = []
    for fixture in ctx["fixtures"]:
        try:
            result = _analyse(fixture, ctx)
            if result is None:
                continue
            team1_df, team2_df, team1_name, team2_name = result[:4]
            orig1, orig2 = team1_df['Points'].sum(), team2_df['Points'].sum()
            if live and live_stats:
                team1_df = _blend_live_with_projections(team1_df, live_stats, mapping)
                team2_df = _blend_live_with_projections(team2_df, live_stats, mapping)
                blended1, blended2 = team1_df['Blended_Points'].sum(), team2_df['Blended_Points'].sum()
                live1, live2 = team1_df['Live_Points'].sum(), team2_df['Live_Points'].sum()
                share1, share2 = remaining_share(team1_df), remaining_share(team2_df)
            else:
                col = 'Proj_Blended' if 'Proj_Blended' in team1_df.columns else 'Points'
                blended1, blended2 = team1_df[col].sum(), team2_df[col].sum()
                live1 = live2 = 0
                share1 = share2 = 1.0
            p1 = win_probability(blended1, blended2, ctx["sigma"], share1, share2)
            rows.append({
                "fixture": fixture,
                "team1": format_team_name(team1_name), "blended1": blended1,
                "live1": live1 if live else None, "orig1": orig1,
                "pct1": p1 * 100, "pct2": (1.0 - p1) * 100,
                "blended2": blended2, "live2": live2 if live else None, "orig2": orig2,
                "team2": format_team_name(team2_name),
            })
        except Exception:
            _logger.warning("Fixtures overview: skipping fixture %r", fixture, exc_info=True)
    return rows


def model_caption(ctx) -> str:
    if ctx["is_live"]:
        return "🔴 **LIVE**: Scores update as players finish. Projected points shown for players yet to play."
    sigma, n = ctx["sigma"], ctx["n_hist"]
    note = f"σ≈{sigma:.2f} from {n} historical scores" if n > 0 else f"σ≈{sigma:.2f} (default)"
    return f"Win probability model: P(A>B) = Φ((μA−μB)/√(2σ²)). {note}"


def lineup_cards(team_df: pd.DataFrame, is_live: bool) -> List[Dict[str, Any]]:
    """A side's XI grouped by position, each card with what it shows.

    ``status`` is None before the gameweek, else ``played`` / ``dnp`` /
    ``live`` / ``upcoming``. ``display_pts`` is the blend where there is one
    and Rotowire's points otherwise. Names resolve from the element id and
    code the merges carry (`resolve_display`), not from the frame's index,
    which is Rotowire's name for a matched row and the legal name otherwise.
    """
    dmap = display_map()
    groups = []
    for code in ['G', 'D', 'M', 'F']:
        info = POSITIONS.get(code, {'name': code, 'color': '#888', 'short': code})
        players = team_df[team_df['Position'] == code] if 'Position' in team_df.columns else pd.DataFrame()
        if players.empty:
            continue
        cards = []
        for player_name, row in players.iterrows():
            proj = pd.to_numeric(row.get('Points', 0), errors='coerce')
            proj = 0.0 if pd.isna(proj) else float(proj)
            shown_pts = pd.to_numeric(row.get('Proj_Blended'), errors='coerce')
            shown_pts = proj if pd.isna(shown_pts) else float(shown_pts)
            card = {"name": resolve_display(row, dmap, default=str(player_name)),
                    "team": row.get('Team', ''), "matchup": row.get('Matchup', ''),
                    "display_pts": shown_pts, "status": None, "live_pts": None}
            if is_live:
                card["live_pts"] = row.get('Live_Points', 0) or 0
                card["status"] = live_player_status(
                    bool(row.get('Has_Played', False)),
                    bool(row.get('Fixture_Finished', False)),
                    bool(row.get('Fixture_Started', False)))
            cards.append(card)
        groups.append({"position": code, "name": info['name'], "color": info['color'],
                       "players": cards})
    return groups


def bench_cards(bench_df: pd.DataFrame, is_live: bool) -> List[Dict[str, Any]]:
    """The bench in auto-sub order: the reserve keeper first (a fixed sub),
    then the outfield three by projection, best first."""
    if bench_df.empty:
        return []
    dmap = display_map()
    bench_df = bench_df.copy()
    bench_df['Points'] = numeric_col(bench_df, 'Points', 0.0)
    bench_df['Proj_Blended'] = numeric_col(bench_df, 'Proj_Blended', float('nan')).fillna(bench_df['Points'])
    sort_col = 'Proj_Blended' if bench_df['Proj_Blended'].gt(0).any() else 'Points'
    if 'Position' in bench_df.columns:
        gk_rows = bench_df[bench_df['Position'] == 'G']
        out_rows = bench_df[bench_df['Position'] != 'G'].sort_values(sort_col, ascending=False)
        ordered = pd.concat([gk_rows, out_rows])
        labels = ['GK Sub'] + [f'{i+1}{"st" if i==0 else "nd" if i==1 else "rd"} Sub'
                               for i in range(len(out_rows))]
    else:
        ordered = bench_df
        labels = ['GK Sub', '1st Sub', '2nd Sub', '3rd Sub']
    cards = []
    for i, (player_name, row) in enumerate(ordered.iterrows()):
        team, position = row.get('Team', ''), row.get('Position', '')
        proj = pd.to_numeric(row.get('Points', 0), errors='coerce')
        proj = 0.0 if pd.isna(proj) else float(proj)
        shown_pts = pd.to_numeric(row.get('Proj_Blended'), errors='coerce')
        shown_pts = proj if pd.isna(shown_pts) else float(shown_pts)
        card = {"label": labels[i] if i < len(labels) else f'{i}th Sub',
                "name": resolve_display(row, dmap, default=str(player_name)),
                "meta": f"{team} · {position}" if team and position else team or position,
                "display_pts": shown_pts, "status": None, "live_pts": None}
        if is_live and 'Has_Played' in row.index:
            card["live_pts"] = row.get('Live_Points', 0) or 0
            card["status"] = live_player_status(
                bool(row.get('Has_Played', False)),
                bool(row.get('Fixture_Finished', False)),
                bool(row.get('Fixture_Started', False)))
        cards.append(card)
    return cards


def detail(fixture, ctx) -> Optional[Dict[str, Any]]:
    """One fixture in full, or None when it cannot be analysed (projections
    missing, or a roster that would not resolve)."""
    result = _analyse(fixture, ctx)
    if result is None:
        return None
    live, live_stats, mapping = ctx["is_live"], ctx["live_stats"], ctx["player_mapping"]
    bench1 = bench2 = pd.DataFrame()
    subs1, subs2 = [], []
    if live and live_stats:
        team1_df, team2_df, name1, name2, bench1, bench2, subs1, subs2 = result
    else:
        team1_df, team2_df, name1, name2, bench1, bench2 = result
    use_blended = 'Proj_Blended' in team1_df.columns
    if live and live_stats:
        team1_df = _blend_live_with_projections(team1_df, live_stats, mapping)
        team2_df = _blend_live_with_projections(team2_df, live_stats, mapping)
        score1, score2 = team1_df['Blended_Points'].sum(), team2_df['Blended_Points'].sum()
        live1, live2 = team1_df['Live_Points'].sum(), team2_df['Live_Points'].sum()
        if not bench1.empty:
            bench1 = _blend_live_with_projections(bench1, live_stats, mapping)
        if not bench2.empty:
            bench2 = _blend_live_with_projections(bench2, live_stats, mapping)
    else:
        score1 = team1_df['Proj_Blended'].sum() if use_blended else team1_df['Points'].sum()
        score2 = team2_df['Proj_Blended'].sum() if use_blended else team2_df['Points'].sum()
        live1 = live2 = None
    shares = ((remaining_share(team1_df), remaining_share(team2_df))
              if live and live_stats else (1.0, 1.0))
    p1 = win_probability(score1, score2, ctx["sigma"], *shares)
    f1, f2 = format_team_name(name1), format_team_name(name2)
    subs = ([f"{f1}: {o} -> {i}" for o, i in subs1] + [f"{f2}: {o} -> {i}" for o, i in subs2])
    points_col = 'Blended_Points' if (live and 'Blended_Points' in team1_df.columns) else 'Points'
    diffs1, diffs2 = compute_key_differentials(team1_df, team2_df, f1, f2, points_col=points_col)

    def side(name, df, score, live_pts, bench):
        return {"name": name, "display_name": format_team_name(name), "score": score,
                "live": live_pts, "pre_match": df['Points'].sum(),
                "lineup": lineup_cards(df, live), "bench": bench_cards(bench, live) if not bench.empty else [],
                "frame": df, "bench_frame": bench}
    return {"fixture": fixture, "p_team1": p1, "use_blended": use_blended,
            "subs": subs, "diffs": (diffs1, diffs2),
            "teams": [side(name1, team1_df, score1, live1, bench1),
                      side(name2, team2_df, score2, live2, bench2)]}


def head_to_head(league_id, name1, name2) -> Optional[Dict[str, Any]]:
    """The two managers' record against each other, or None before they have met."""
    id1, id2 = get_team_id_by_name(league_id, name1), get_team_id_by_name(league_id, name2)
    if not (id1 and id2):
        return None
    h2h = get_draft_h2h_record(league_id, id1, id2)
    total = h2h["wins"] + h2h["draws"] + h2h["losses"]
    if total <= 0:
        return None
    f1, f2 = format_team_name(name1), format_team_name(name2)
    matches = pd.DataFrame([{"Gameweek": f"GW{m['gameweek']}", f1: m["my_pts"], f2: m["opp_pts"],
                             "Result": m["outcome"]} for m in reversed(h2h["matches"])]) \
        if h2h["matches"] else None
    return {"wins": h2h["wins"], "draws": h2h["draws"], "losses": h2h["losses"],
            "t1_pct": h2h["wins"] / total * 100, "t2_pct": h2h["losses"] / total * 100,
            "matches": matches}


def win_pct_color(pct: float) -> str:
    return _get_win_pct_color(pct)
