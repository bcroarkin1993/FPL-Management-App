"""
Classic FPL - Fixture Projections Page

Handles both league formats:
- H2H leagues: Show matchups between teams with win probability
- Classic scoring leagues: Show projected leaderboard with standings movement
"""

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from scripts.classic import fixture_service as svc
# Re-exported: tests and other pages read these from the page.
from scripts.classic.fixture_service import (  # noqa: F401
    _XI_SOURCE_LABELS,
    _add_projections_to_squad,
    _apply_auto_subs,
    _blend_live_with_squad,
    _build_squad_dataframe,
    _build_squad_from_elements,
    _calculate_live_score,
    _calculate_projected_score,
    _format_movement,
    _get_league_display_options,
    _get_team_squad_and_lineup,
    _get_win_pct_color,
    _is_gameweek_started,
    _normal_cdf,
)
from scripts.common.cache import purge_cache_prefix
from scripts.common.display_names import display_of
from scripts.common.error_helpers import show_api_error
from scripts.common.fixture_helpers import render_key_differentials
from scripts.common.fpl_auth import fetch_my_team
from scripts.common.fpl_classic_api import get_classic_team_history
from scripts.common.scraping import render_ffp_status
from scripts.common.styled_tables import render_styled_table
from scripts.common.utils import (
    get_classic_team_picks,
    get_classic_transfers,
    get_current_gameweek,
    get_live_gameweek_stats,
    is_gameweek_live,
)


# =============================================================================
# Helper Functions
# =============================================================================

def _row_display_name(rows: pd.DataFrame) -> str:
    """The rendered name of a one-row selection.

    Thin wrapper over the shared `display_of`, which owns the
    ``Display_Name`` -> ``Player`` -> ``Web_Name`` order. Four copies of that
    fallback had drifted on their default and on whether they accepted a
    non-string.
    """
    return display_of(rows.iloc[0], default="N/A")








# Re-exported from `scripts.common.chips` so the four copies of this map that
# existed across the Classic pages are now one. "Assistant Manager" is gone with
# it: `bootstrap-static.chips` publishes eight chips this season and none of
# them is a manager chip, so the label could only ever have mislabelled
# something else.
from scripts.common.chips import CHIP_LABELS  # noqa: E402  (placed with the constants)


def _render_squad_provenance(team_id: int, bootstrap: dict, current_gw: int) -> None:
    """Say where the user's own squad came from (`svc.squad_provenance`)."""
    for kind, text in svc.squad_provenance(team_id, bootstrap, current_gw):
        getattr(st, kind)(text)


def _xi_split_badge(row) -> str:
    """A badge when the projected XIs disagree about whether this player
    starts (`svc.xi_split_sources`). Renders "" unless they genuinely do."""
    return _xi_badge_html(svc.xi_split_sources(row))


def _xi_badge_html(names) -> str:
    if not names:
        return ""
    return ('<span class="xi-split" title="%s %s him out of the XI; another '
            'source names him, so the projection defers to FFP\'s start probability.">XI?</span>'
            % (" and ".join(names), "leave" if len(names) > 1 else "leaves"))


def _render_winprob_bar(team1_name: str, team2_name: str, p_team1: float):
    """Render a two-color win probability bar."""
    p1 = max(0.0, min(100.0, round(p_team1 * 100, 1)))
    p2 = round(100.0 - p1, 1)
    html = f"""
    <style>
      .wpb-wrap {{
        margin-top: 0.25rem;
        margin-bottom: 0.5rem;
      }}
      .wpb-labels, .wpb-bar {{
        display: grid;
        grid-template-columns: {p1}% {p2}%;
        gap: 0;
        width: 100%;
      }}
      .wpb-labels div {{
        text-align: center;
        font-weight: 600;
        font-size: 0.95rem;
        line-height: 1.2;
        white-space: nowrap;
      }}
      .wpb-bar {{
        height: 36px;
        border-radius: 9999px;
        overflow: hidden;
        box-shadow: inset 0 0 0 1px rgba(0,0,0,0.08);
      }}
      .wpb-left  {{ background: #2563eb; }}
      .wpb-right {{ background: #dc2626; }}
      .wpb-subtle {{ color: rgba(0,0,0,0.65); }}
    </style>
    <div class="wpb-wrap">
      <div class="wpb-labels">
        <div class="wpb-subtle">{team1_name} {p1}%</div>
        <div class="wpb-subtle">{p2}% {team2_name}</div>
      </div>
      <div class="wpb-bar" role="img" aria-label="Win probability: {team1_name} {p1} percent, {team2_name} {p2} percent.">
        <div class="wpb-left"></div>
        <div class="wpb-right"></div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _render_classic_team_lineup(squad_df: pd.DataFrame, team_name: str, is_live: bool = False, active_chip: str = None):
    """
    Render a styled team lineup with player cards grouped by position.
    Shows live points, projected points, and played/upcoming indicators.

    Parameters:
    - squad_df: DataFrame with player data (including Live_Points, Has_Played, Blended_Points if live).
    - team_name: Display name for the team.
    - is_live: Whether the gameweek is live.
    - active_chip: Active chip for the GW.
    """
    # Filter to starting XI (or all for bench boost)
    if active_chip == "bboost":
        display_df = squad_df.copy()
    else:
        display_df = squad_df[squad_df["squad_position"] <= 11].copy()

    html = """
    <style>
        .lineup-container { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
        .pos-group { margin-bottom: 12px; }
        .pos-header {
            font-size: 11px; font-weight: 600; text-transform: uppercase;
            letter-spacing: 0.5px; padding: 6px 10px; border-radius: 4px;
            margin-bottom: 6px; color: white;
        }
        .player-card {
            display: flex; align-items: center; justify-content: space-between;
            background: #f8f9fa; border-radius: 6px; padding: 8px 12px;
            margin-bottom: 4px; border-left: 3px solid #ddd;
        }
        .player-card.played { border-left-color: #28a745; background: #f0fff4; }
        .player-card.dnp { border-left-color: #b0b3b8; background: #f1f2f3; opacity: 0.75; }
        .player-card.upcoming { border-left-color: #6c757d; }
        .player-info { flex: 1; min-width: 0; }
        .player-name { font-weight: 600; font-size: 13px; line-height: 18px; color: #1a1a2e; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .xi-split { display: inline-block; margin-left: 5px; padding: 0 5px; border-radius: 7px;
                    background: #fff3cd; color: #8a6116; font-size: 10px; font-weight: 700;
                    vertical-align: middle; }
        .player-team { font-size: 10px; line-height: 14px; color: #888; text-transform: uppercase; }
        .player-matchup { font-size: 10px; line-height: 14px; color: #666; }
        .player-points { text-align: right; min-width: 70px; }
        .live-pts { font-size: 18px; font-weight: 700; color: #28a745; }
        .proj-pts { font-size: 12px; color: #666; }
        .proj-only { font-size: 16px; font-weight: 600; color: #555; }
        .perf-indicator { font-size: 10px; margin-top: 2px; }
        .perf-up { color: #28a745; }
        .perf-down { color: #dc3545; }
        .status-badge {
            font-size: 9px; padding: 2px 6px; border-radius: 3px;
            text-transform: uppercase; font-weight: 600; margin-left: 8px;
        }
        .status-played { background: #d4edda; color: #155724; }
        .status-dnp { background: #e6d9d9; color: #7a1f1f; }
        .status-live { background: #fff3cd; color: #7a5b00; }
        .status-upcoming { background: #e2e3e5; color: #383d41; }
        .captain-badge { background: #fff3cd; color: #856404; }
    </style>
    <div class="lineup-container">
    """

    for group in svc.lineup_cards(squad_df, is_live, active_chip):
        html += f"""
        <div class="pos-group">
            <div class="pos-header" style="background: {group['color']};">{group['name']}</div>
        """

        for card in group['players']:
            player_name, team, matchup = card['name'], card['team'], card['matchup']
            captain_html = '<span class="status-badge captain-badge">C</span>' if card['is_captain'] else ""
            status, live_display, proj_display = card['status'], card['live'], card['proj']

            if status is not None:
                if status == 'played':
                    diff = live_display - proj_display
                    diff_sign = "+" if diff > 0 else ""
                    diff_class = "perf-up" if diff > 0 else "perf-down" if diff < 0 else ""

                    points_html = f"""
                        <div class="live-pts">{live_display:.0f}</div>
                        <div class="perf-indicator {diff_class}">proj: {proj_display:.1f} ({diff_sign}{diff:.1f})</div>
                    """
                    card_class = "player-card played"
                    status_html = '<span class="status-badge status-played">Played</span>'
                elif status == 'dnp':
                    # Match over, never came on - the projection can no longer arrive
                    points_html = f"""
                        <div class="live-pts">0</div>
                        <div class="perf-indicator perf-down">proj: {proj_display:.1f} (-{proj_display:.1f})</div>
                    """
                    card_class = "player-card dnp"
                    status_html = '<span class="status-badge status-dnp">Did not play</span>'
                else:
                    points_html = f"""
                        <div class="proj-only">{proj_display:.1f}</div>
                        <div class="proj-pts">projected</div>
                    """
                    card_class = "player-card upcoming"
                    if status == 'live':
                        status_html = '<span class="status-badge status-live">In play</span>'
                    else:
                        status_html = '<span class="status-badge status-upcoming">Upcoming</span>'
            else:
                points_html = f'<div class="proj-only">{proj_display:.1f}</div>'
                card_class = "player-card"
                status_html = ""

            # When the projected XIs disagree, say so (`svc.xi_split_sources`):
            # the engine then takes FFP's start probability, so the number is
            # neither a starter's nor a substitute's.
            split_html = _xi_badge_html(card['xi_out'])

            matchup_html = f'<div class="player-matchup">{matchup}</div>' if matchup else ""

            html += f"""
            <div class="{card_class}">
                <div class="player-info">
                    <div class="player-name">{player_name}{captain_html}{status_html}{split_html}</div>
                    <div class="player-team">{team}</div>
                    {matchup_html}
                </div>
                <div class="player-points">{points_html}</div>
            </div>
            """

        html += "</div>"

    html += "</div>"

    # Height is measured from the CSS above; the iframe does not scroll, so an
    # underestimate silently clips the last card. Cards with a matchup line are
    # 14px taller, and the matchup div is only rendered when there is one.
    player_count = len(display_df)
    pos_groups = display_df['Position'].nunique() if 'Position' in display_df.columns else 4
    with_matchup = sum(1 for v in display_df.get('Matchup', pd.Series(dtype=object)) if v)
    height = 8 + (with_matchup * 66) + ((player_count - with_matchup) * 52) + (pos_groups * 44)
    components.html(html, height=height, scrolling=False)


def _render_classic_bench_section(bench_df: pd.DataFrame, is_live: bool = False, active_chip: str = None):
    """
    Render bench slots below the starting XI. GK is shown first (fixed sub), then the
    3 outfield players sorted by projected points descending (optimal auto-sub order).
    Skip when Bench Boost is active (all 15 players already shown in lineup).
    """
    cards = svc.bench_cards(bench_df, is_live, active_chip)
    if not cards:
        return

    html = """
    <style>
        .bench-section { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin-top: 8px; }
        .bench-header {
            font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;
            padding: 6px 10px; border-radius: 4px; margin-bottom: 6px; color: #555;
            background: #e8e8e8;
        }
        .bench-card {
            display: flex; align-items: center; justify-content: space-between;
            background: #f4f4f4; border-radius: 6px; padding: 7px 12px;
            margin-bottom: 4px; border-left: 3px dashed #bbb;
        }
        .bench-card.played { border-left-color: #28a745; background: #f0fff4; }
        .bench-card.dnp { border-left-color: #b0b3b8; background: #f1f2f3; opacity: 0.75; }
        .sub-label { font-size: 9px; font-weight: 700; color: #888; text-transform: uppercase;
                     min-width: 48px; }
        .bench-player-info { flex: 1; min-width: 0; }
        .bench-player-name { font-weight: 500; font-size: 12px; line-height: 17px; color: #333;
                             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .bench-player-meta { font-size: 10px; line-height: 14px; color: #999; text-transform: uppercase; }
        .bench-pts { text-align: right; min-width: 55px; }
        .bench-live-pts { font-size: 15px; font-weight: 700; color: #28a745; }
        .bench-proj-pts { font-size: 13px; font-weight: 500; color: #777; }
        .bench-proj-label { font-size: 10px; color: #aaa; }
    </style>
    <div class="bench-section">
        <div class="bench-header">Bench</div>
    """

    for card in cards:
        label, player_name, meta = card['label'], card['name'], card['meta']
        display_pts, live_pts, status = card['proj'], card['live'], card['status']
        if status is not None:
            if status == 'played':
                points_html = f'<div class="bench-live-pts">{live_pts:.0f}</div><div class="bench-proj-label">proj: {display_pts:.1f}</div>'
                card_class = "bench-card played"
            elif status == 'dnp':
                points_html = f'<div class="bench-live-pts">0</div><div class="bench-proj-label">did not play</div>'
                card_class = "bench-card dnp"
            else:
                points_html = f'<div class="bench-proj-pts">{display_pts:.1f}</div><div class="bench-proj-label">projected</div>'
                card_class = "bench-card"
        else:
            points_html = f'<div class="bench-proj-pts">{display_pts:.1f}</div>'
            card_class = "bench-card"

        html += f"""
        <div class="{card_class}">
            <div class="sub-label">{label}</div>
            <div class="bench-player-info">
                <div class="bench-player-name">{player_name}</div>
                <div class="bench-player-meta">{meta}</div>
            </div>
            <div class="bench-pts">{points_html}</div>
        </div>
        """

    html += "</div>"
    # 7+7 padding + 17 name + 14 meta + 4 margin = 49 per card, + header (32) + margin (8)
    height = 40 + (len(cards) * 49) + 8
    components.html(html, height=height, scrolling=False)


















# =============================================================================
# H2H Fixture Projections
# =============================================================================





def _render_h2h_fixtures_overview(ctx):
    """The H2H overview table, from `svc.h2h_overview` rows -- the same
    squads and scoring the detail view uses."""
    gw_is_live = ctx["live"]
    spinner_msg = "Calculating live scores..." if gw_is_live else "Calculating projections for all fixtures..."
    progress_bar = st.progress(0, text=spinner_msg)
    overview_data = svc.h2h_overview(ctx, progress=progress_bar.progress)
    progress_bar.empty()

    if not overview_data:
        st.warning("Could not calculate projections for fixtures.")
        return

    # Build HTML table - different layout for live vs pre-match
    if gw_is_live:
        # Live layout: Team | Live / Proj | Win % | vs | Win % | Live / Proj | Team
        html = """
        <!DOCTYPE html>
        <html>
        <head>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: transparent; }
            .fixtures-table { width: 100%; border-collapse: separate; border-spacing: 0; margin: 10px 0; }
            .fixtures-table th {
                background: linear-gradient(135deg, #37003c 0%, #5a0050 100%);
                color: white; padding: 12px 8px; text-align: center;
                font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px;
            }
            .fixtures-table th:first-child { border-radius: 10px 0 0 0; }
            .fixtures-table th:last-child { border-radius: 0 10px 0 0; }
            .fixtures-table td { padding: 12px 8px; text-align: center; border-bottom: 1px solid #e0e0e0; font-size: 13px; vertical-align: middle; }
            .fixtures-table tr:last-child td:first-child { border-radius: 0 0 0 10px; }
            .fixtures-table tr:last-child td:last-child { border-radius: 0 0 10px 0; }
            .fixtures-table tr:hover td { background-color: #f8f4f9; }
            .team-name { font-weight: 600; color: #1a1a2e; min-width: 120px; }
            .team-left { text-align: right !important; padding-right: 12px !important; }
            .team-right { text-align: left !important; padding-left: 12px !important; }
            .score-cell { min-width: 90px; }
            .live-score { font-size: 22px; font-weight: 700; color: #e74c3c; }
            .blended-score { font-size: 13px; color: #555; margin-top: 2px; }
            .orig-proj { font-size: 10px; color: #999; margin-top: 1px; }
            .perf-up { color: #28a745; }
            .perf-down { color: #dc3545; }
            .win-pct { font-weight: 700; font-size: 14px; min-width: 55px; padding: 6px 10px !important; border-radius: 6px; }
            .vs-cell { color: #888; font-weight: 500; font-size: 12px; min-width: 30px; }
        </style>
        </head>
        <body>
        <table class="fixtures-table">
        <thead>
            <tr>
                <th>Team</th>
                <th>Live / Proj</th>
                <th>Win %</th>
                <th></th>
                <th>Win %</th>
                <th>Live / Proj</th>
                <th>Team</th>
            </tr>
        </thead>
        <tbody>
        """

        for row in overview_data:
            color1 = _get_win_pct_color(row["pct1"])
            color2 = _get_win_pct_color(row["pct2"])

            diff1 = row["blended1"] - row["orig1"]
            diff2 = row["blended2"] - row["orig2"]
            diff1_class = "perf-up" if diff1 > 0 else "perf-down" if diff1 < 0 else ""
            diff2_class = "perf-up" if diff2 > 0 else "perf-down" if diff2 < 0 else ""
            diff1_sign = "+" if diff1 > 0 else ""
            diff2_sign = "+" if diff2 > 0 else ""

            score1_html = f'''
                <div class="live-score">{row["live1"]:.0f}</div>
                <div class="blended-score">&rarr; {row["blended1"]:.1f} proj</div>
                <div class="orig-proj">orig: {row["orig1"]:.1f} <span class="{diff1_class}">({diff1_sign}{diff1:.1f})</span></div>
            '''
            score2_html = f'''
                <div class="live-score">{row["live2"]:.0f}</div>
                <div class="blended-score">&rarr; {row["blended2"]:.1f} proj</div>
                <div class="orig-proj">orig: {row["orig2"]:.1f} <span class="{diff2_class}">({diff2_sign}{diff2:.1f})</span></div>
            '''

            html += f"""
            <tr>
                <td class="team-name team-left">{row["team1"]}</td>
                <td class="score-cell">{score1_html}</td>
                <td class="win-pct" style="background: {color1}; color: white;">{row["pct1"]:.0f}%</td>
                <td class="vs-cell">vs</td>
                <td class="win-pct" style="background: {color2}; color: white;">{row["pct2"]:.0f}%</td>
                <td class="score-cell">{score2_html}</td>
                <td class="team-name team-right">{row["team2"]}</td>
            </tr>
            """
    else:
        # Pre-match layout: Team | Proj | Win % | vs | Win % | Proj | Team
        html = """
        <!DOCTYPE html>
        <html>
        <head>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif; background: transparent; }
            .fixtures-table { width: 100%; border-collapse: separate; border-spacing: 0; margin: 10px 0; }
            .fixtures-table th {
                background: linear-gradient(135deg, #37003c 0%, #5a0050 100%);
                color: white; padding: 14px 12px; text-align: center;
                font-weight: 600; font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px;
            }
            .fixtures-table th:first-child { border-radius: 10px 0 0 0; }
            .fixtures-table th:last-child { border-radius: 0 10px 0 0; }
            .fixtures-table td { padding: 14px 12px; text-align: center; border-bottom: 1px solid #e0e0e0; font-size: 14px; }
            .fixtures-table tr:last-child td:first-child { border-radius: 0 0 0 10px; }
            .fixtures-table tr:last-child td:last-child { border-radius: 0 0 10px 0; }
            .fixtures-table tr:hover td { background-color: #f8f4f9; }
            .team-name { font-weight: 600; color: #1a1a2e; min-width: 140px; }
            .team-left { text-align: right !important; padding-right: 20px !important; }
            .team-right { text-align: left !important; padding-left: 20px !important; }
            .proj-score { font-weight: 500; color: #444; min-width: 55px; }
            .win-pct { font-weight: 700; font-size: 15px; min-width: 65px; padding: 8px 12px !important; border-radius: 6px; }
            .vs-cell { color: #888; font-weight: 500; font-size: 12px; min-width: 40px; }
        </style>
        </head>
        <body>
        <table class="fixtures-table">
        <thead>
            <tr>
                <th>Team</th>
                <th>Proj</th>
                <th>Win %</th>
                <th></th>
                <th>Win %</th>
                <th>Proj</th>
                <th>Team</th>
            </tr>
        </thead>
        <tbody>
        """

        for row in overview_data:
            color1 = _get_win_pct_color(row["pct1"])
            color2 = _get_win_pct_color(row["pct2"])

            html += f"""
            <tr>
                <td class="team-name team-left">{row["team1"]}</td>
                <td class="proj-score">{row["blended1"]:.1f}</td>
                <td class="win-pct" style="background: {color1}; color: white;">{row["pct1"]:.0f}%</td>
                <td class="vs-cell">vs</td>
                <td class="win-pct" style="background: {color2}; color: white;">{row["pct2"]:.0f}%</td>
                <td class="proj-score">{row["blended2"]:.1f}</td>
                <td class="team-name team-right">{row["team2"]}</td>
            </tr>
            """

    html += """
    </tbody>
    </table>
    </body>
    </html>
    """

    # Calculate height based on number of fixtures (taller rows for live view with 3 lines of text)
    row_height = 90 if gw_is_live else 52
    table_height = 60 + (len(overview_data) * row_height)
    components.html(html, height=table_height, scrolling=False)


def _render_side_header(t, gw_is_live):
    """A side's score card: live points heading for the blended total, or
    the projection, with any chip and a [Predicted] tag."""
    chip_text = f" ({t['chip'].upper()})" if t["chip"] else ""
    predicted_text = " [Predicted]" if t["predicted"] else ""
    name, score, orig, live = t["name"], t["score"], t["pre_match"], t["live"]
    if gw_is_live and live is not None:
        diff = score - orig
        diff_sign = "+" if diff > 0 else ""
        st.markdown(f"""
            <div style="background: linear-gradient(135deg, #37003c 0%, #5a0050 100%); padding: 16px; border-radius: 10px; margin-bottom: 12px;">
                <div style="color: white; font-size: 14px; font-weight: 500; margin-bottom: 4px;">{name}{chip_text}{predicted_text}</div>
                <div style="display: flex; align-items: baseline; gap: 12px;">
                    <span style="color: #00ff87; font-size: 32px; font-weight: 700;">{live:.0f}</span>
                    <span style="color: rgba(255,255,255,0.7); font-size: 16px;">&rarr; {score:.1f} proj</span>
                </div>
                <div style="color: rgba(255,255,255,0.6); font-size: 12px; margin-top: 4px;">
                    Pre-match: {orig:.1f} <span style="color: {'#00ff87' if diff > 0 else '#ff6b6b' if diff < 0 else 'rgba(255,255,255,0.6)'};">({diff_sign}{diff:.1f})</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div style="background: linear-gradient(135deg, #37003c 0%, #5a0050 100%); padding: 16px; border-radius: 10px; margin-bottom: 12px;">
                <div style="color: white; font-size: 14px; font-weight: 500; margin-bottom: 4px;">{name}{chip_text}{predicted_text}</div>
                <div style="color: #00ff87; font-size: 32px; font-weight: 700;">{score:.1f}</div>
                <div style="color: rgba(255,255,255,0.6); font-size: 12px;">Projected Points</div>
            </div>
            """, unsafe_allow_html=True)


def _show_h2h_fixture_projections(league_id: int, league_name: str, current_gw: int):
    """Display H2H fixture projections with matchups and win probability."""
    ctx = svc.h2h_context(league_id, current_gw)
    if ctx["status"] == "no_bootstrap":
        show_api_error("loading player data for fixture projections")
        return
    gw_is_live = ctx["live"]

    if gw_is_live:
        st.subheader(f"🔴 LIVE - Gameweek {current_gw} H2H Fixtures")
    else:
        st.subheader(f"Gameweek {current_gw} H2H Fixtures Overview")

    if not ctx["started"]:
        st.info(
            f"**Pre-deadline mode:** Gameweek {current_gw} hasn't started yet. "
            "Showing predicted optimal lineups based on current squads."
        )
        for kind, text in ctx["provenance"]:
            getattr(st, kind)(text)

    if ctx["status"] == "no_matches":
        st.warning("No H2H fixtures found for this gameweek.")
        return
    if ctx["status"] == "no_gw_matches":
        st.info(f"No fixtures scheduled for Gameweek {current_gw}.")
        return
    if ctx["status"] == "no_valid":
        st.info("No valid H2H matchups found.")
        return

    if ctx["projections"] is None or ctx["projections"].empty:
        st.warning("Rotowire projections unavailable. Scores will show 0.")
    render_ffp_status(ctx["ffp_feed"], current_gw)

    _render_h2h_fixtures_overview(ctx)
    st.caption(svc.h2h_caption(ctx))

    st.divider()
    st.subheader("Detailed Match Analysis")
    fixture_options = ctx["fixtures"]
    selected_fixture = st.selectbox(
        "Select a fixture to analyze:",
        options=[opt["display"] for opt in fixture_options],
        index=ctx["default_index"],
        key="h2h_fixture_selector"
    )
    selected = next((f for f in fixture_options if f["display"] == selected_fixture), None)
    if not selected:
        return

    spinner_msg = "Loading live team data..." if gw_is_live else "Loading detailed team data..."
    with st.spinner(spinner_msg):
        d = svc.h2h_detail(ctx, selected)
    if d is None:
        show_api_error("loading team data")
        return
    t1, t2 = d["teams"]

    st.subheader("Win Probability")
    _render_winprob_bar(selected["team1_name"], selected["team2_name"], d["p_team1"])
    if d["subs"]:
        st.info("**Auto-subs:** " + " | ".join(d["subs"]))

    st.subheader("Team Lineups")
    col1, col2 = st.columns(2)
    for col, t in ((col1, t1), (col2, t2)):
        with col:
            _render_side_header(t, gw_is_live)
            _render_classic_team_lineup(t["squad"], t["name"], is_live=gw_is_live, active_chip=t["chip"])
            _render_classic_bench_section(t["bench_frame"], is_live=gw_is_live, active_chip=t["chip"])

    if d["any_predicted"]:
        st.caption(
            "**Note:** [Predicted] lineups show optimal starting XI based on current squad and projections. "
            "Actual lineups may differ. Captain marked with (C*) is predicted based on highest projected scorer."
        )

    team1_diffs, team2_diffs = d["diffs"]
    if team1_diffs or team2_diffs or d["captain_info"]:
        render_key_differentials(
            team1_diffs, team2_diffs,
            selected['team1_name'], selected['team2_name'],
            captain_info=d["captain_info"],
        )

    h2h = svc.h2h_history(league_id, selected)
    if h2h:
        _render_h2h_history(h2h, selected["team1_name"], selected["team2_name"])


def _render_h2h_history(h2h, name1, name2):
    """The head-to-head record and past meetings (`svc.h2h_history`)."""
    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
    st.subheader("Head-to-Head History")
    t1_pct, t2_pct = h2h["t1_pct"], h2h["t2_pct"]
    st.markdown(f"""
        <div style="background: #f8f9fa; border-radius: 10px; padding: 20px; margin-bottom: 16px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="text-align: center; flex: 1;">
                    <div style="font-size: 36px; font-weight: 700; color: #28a745;">{h2h["wins"]}</div>
                    <div style="font-size: 12px; color: #666; text-transform: uppercase;">{name1} Wins</div>
                </div>
                <div style="text-align: center; flex: 1;">
                    <div style="font-size: 36px; font-weight: 700; color: #6c757d;">{h2h["draws"]}</div>
                    <div style="font-size: 12px; color: #666; text-transform: uppercase;">Draws</div>
                </div>
                <div style="text-align: center; flex: 1;">
                    <div style="font-size: 36px; font-weight: 700; color: #dc3545;">{h2h["losses"]}</div>
                    <div style="font-size: 12px; color: #666; text-transform: uppercase;">{name2} Wins</div>
                </div>
            </div>
            <div style="height: 8px; background: #e9ecef; border-radius: 4px; overflow: hidden; display: flex;">
                <div style="width: {t1_pct}%; background: #28a745;"></div>
                <div style="width: {100 - t1_pct - t2_pct}%; background: #6c757d;"></div>
                <div style="width: {t2_pct}%; background: #dc3545;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    if h2h["matches"] is not None:
        with st.expander("View Past Matchups"):
            render_styled_table(
                h2h["matches"],
                text_align={"Gameweek": "center", "Result": "center"},
            )


# =============================================================================
# Classic Leaderboard Projections
# =============================================================================

def _show_classic_leaderboard_projections(league_id: int, league_name: str, current_gw: int, standings_data: dict):
    """Display projected leaderboard with standings movement for Classic scoring leagues."""
    results = standings_data.get("standings", {}).get("results", [])
    if not results:
        st.warning("No standings data available.")
        return
    ctx = svc.leaderboard_context(current_gw)
    if ctx["status"] == "no_bootstrap":
        show_api_error("loading player data")
        return
    gw_is_live = ctx["live"]

    if gw_is_live:
        st.subheader(f"🔴 LIVE - Gameweek {current_gw} Projected Standings")
    else:
        st.subheader(f"Gameweek {current_gw} Projected Standings")

    max_teams = len(results)
    num_teams = st.slider(
        "Number of teams to analyze:",
        min_value=1,
        max_value=max_teams,
        value=min(20, max_teams),
        help="Limit the number of teams to reduce API calls and loading time."
    )
    my_team_name = svc.my_team_name()

    with st.spinner("Loading player data and projections..."):
        if not ctx["started"]:
            st.info(
                f"**Pre-deadline mode:** Gameweek {current_gw} hasn't started yet. "
                "Showing predicted optimal lineups based on current squads."
            )
            for kind, text in ctx["provenance"]:
                getattr(st, kind)(text)
        render_ffp_status(ctx["ffp_feed"], current_gw)
        if not ctx["projections_available"]:
            st.warning("Rotowire projections unavailable. Projected GW points will show 0.")

    spinner_msg = "Calculating live scores..." if gw_is_live else "Calculating projections..."
    progress_bar = st.progress(0, text=spinner_msg)
    board = svc.leaderboard(ctx, results, num_teams,
                            progress=lambda v, text: progress_bar.progress(v, text=text))
    progress_bar.empty()

    st.markdown("---")
    render_styled_table(
        board["table"],
        text_align={"Rank": "center", "Proj Rank": "center", "Movement": "center", "Chip": "center",
                     "Live GW": "center"},
    )
    if gw_is_live:
        st.caption(
            "🔴 **LIVE**: Live GW = actual points so far. Blended GW = live + projected for remaining players. "
            "Orig Proj = pre-match projection."
        )
    st.markdown("""
    **Legend:**
    - ↑ N (green) = Projected to move up N positions
    - ↓ N (red) = Projected to move down N positions
    - → 0 = No change in position
    - **Chip**: Active chip for this gameweek (BBOOST, 3XC, etc.)
    """)
    if board["any_predicted"]:
        st.caption(
            "**Note:** Lineups are predicted based on optimal starting XI using current squads and projections. "
            "Actual lineups may differ. Captain is predicted based on highest projected scorer."
        )
    line = svc.my_leaderboard_line(board["df"], my_team_name, gw_is_live)
    if line:
        st.info(line)


# =============================================================================
# Main Page Function
# =============================================================================

def show_classic_fixture_projections_page():
    """Display Classic FPL fixture projections page with league selector."""

    current_gw = get_current_gameweek()
    gw_is_live = is_gameweek_live(current_gw)

    # Title with live indicator, auto-refresh toggle, and refresh button
    col1, col2, col3 = st.columns([5, 1, 1])
    with col1:
        if gw_is_live:
            st.title("🔴 Classic League Fixture Projections")
        else:
            st.title("Classic League Fixture Projections")
    with col2:
        if gw_is_live:
            auto_refresh = st.checkbox("Auto", value=False, help="Auto-refresh every 60s", key="classic_auto_refresh")
            if auto_refresh:
                import time
                time.sleep(0.1)
                st.rerun()
    with col3:
        if st.button("🔄", help="Refresh data", key="classic_gw_refresh"):
            # Clear all relevant caches (team picks, transfers, live stats)
            get_classic_team_picks.clear()
            get_classic_team_history.clear()
            fetch_my_team.clear()
            # This page renders a whole league, so purge every team's picks.
            # Clearing only the Streamlit layer (as this button used to) leaves
            # permanently-cached rows in place, which is exactly what a user
            # clicking Refresh is trying to escape.
            purge_cache_prefix("classic_picks:")
            get_classic_transfers.clear()
            get_live_gameweek_stats.clear()
            is_gameweek_live.clear()
            config.refresh_gameweek()
            st.rerun()

    league_options = svc._get_league_display_options()

    if not league_options:
        st.warning("No Classic leagues configured. Add leagues to FPL_CLASSIC_LEAGUE_IDS in your .env file.")
        st.code("FPL_CLASSIC_LEAGUE_IDS=123456:My League,789012:Friends League")
        return

    # Initialize random league selection on first load
    if "classic_proj_league_index" not in st.session_state:
        import random
        st.session_state.classic_proj_league_index = random.randint(0, len(league_options) - 1)

    # League selector
    display_options = [opt["display"] for opt in league_options]
    selected_display = st.selectbox(
        "Select League",
        options=display_options,
        index=st.session_state.classic_proj_league_index,
        key="classic_proj_league_selector"
    )

    # Update session state when user changes selection
    new_index = display_options.index(selected_display)
    if new_index != st.session_state.classic_proj_league_index:
        st.session_state.classic_proj_league_index = new_index

    # Get selected league
    selected_league = league_options[st.session_state.classic_proj_league_index]
    league_id = selected_league["id"]
    league_name = selected_league["name"]

    with st.spinner("Loading league data..."):
        view = svc.league_view(league_id)
    if not view:
        show_api_error(f"loading league data for league {league_id}", hint_key="league_id")
        return
    data, league_info, is_h2h = view["data"], view["info"], view["is_h2h"]

    # Display league info
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.markdown(f"### {league_info.get('name', league_name)}")
    with col2:
        st.metric("Format", "H2H" if is_h2h else "Classic")
    with col3:
        st.metric("Gameweek", current_gw)

    st.divider()

    # Branch based on league type
    if is_h2h:
        _show_h2h_fixture_projections(league_id, league_name, current_gw)
    else:
        _show_classic_leaderboard_projections(league_id, league_name, current_gw, data)
