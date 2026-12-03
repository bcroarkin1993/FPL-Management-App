"""Draft Fixture Projections: every fixture's projected (or live) score and
win probability, then one fixture in detail.

Everything shown is computed by ``scripts/draft/fixture_service.py``, which
the React app reads too; this module draws it.
"""

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from scripts.common.error_helpers import get_logger
from scripts.common.fixture_helpers import render_key_differentials
from scripts.common.scraping import render_ffp_status
from scripts.common.styled_tables import render_styled_table
from scripts.common.utils import get_live_gameweek_stats, is_gameweek_live
from scripts.draft import fixture_service as svc
# Re-exported: tests, season_odds and the live suite read these from the page.
from scripts.draft.fixture_service import (  # noqa: F401
    _DEFAULT_SCORE_STD,
    _blend_live_with_projections,
    _estimate_score_std,
    _get_win_pct_color,
    _normal_cdf,
    _weekly_score_std,
    _winprob_denom,
    analyze_fixture_projections,
)

_logger = get_logger("fpl_app.draft.fixture_projections")


def _render_team_lineup(team_df: pd.DataFrame, team_name: str, is_live: bool = False):
    """
    Render a styled team lineup with player cards grouped by position.
    Shows live points, projected points, and performance indicators.
    """
    html = f"""
    <style>
        .lineup-container {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }}
        .pos-group {{ margin-bottom: 12px; }}
        .pos-header {{
            font-size: 11px; font-weight: 600; text-transform: uppercase;
            letter-spacing: 0.5px; padding: 6px 10px; border-radius: 4px;
            margin-bottom: 6px; color: white;
        }}
        .player-card {{
            display: flex; align-items: center; justify-content: space-between;
            background: #f8f9fa; border-radius: 6px; padding: 8px 12px;
            margin-bottom: 4px; border-left: 3px solid #ddd;
        }}
        .player-card.played {{ border-left-color: #28a745; background: #f0fff4; }}
        .player-card.dnp {{ border-left-color: #b0b3b8; background: #f1f2f3; opacity: 0.75; }}
        .player-card.upcoming {{ border-left-color: #6c757d; }}
        .player-info {{ flex: 1; min-width: 0; }}
        .player-name {{ font-weight: 600; font-size: 13px; line-height: 18px; color: #1a1a2e; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .player-team {{ font-size: 10px; line-height: 14px; color: #888; text-transform: uppercase; }}
        .player-matchup {{ font-size: 10px; line-height: 14px; color: #666; }}
        .player-points {{ text-align: right; min-width: 70px; }}
        .live-pts {{ font-size: 18px; font-weight: 700; color: #28a745; }}
        .proj-pts {{ font-size: 12px; color: #666; }}
        .proj-only {{ font-size: 16px; font-weight: 600; color: #555; }}
        .perf-indicator {{ font-size: 10px; margin-top: 2px; }}
        .perf-up {{ color: #28a745; }}
        .perf-down {{ color: #dc3545; }}
        .status-badge {{
            font-size: 9px; padding: 2px 6px; border-radius: 3px;
            text-transform: uppercase; font-weight: 600; margin-left: 8px;
        }}
        .status-played {{ background: #d4edda; color: #155724; }}
        .status-dnp {{ background: #e6d9d9; color: #7a1f1f; }}
        .status-live {{ background: #fff3cd; color: #7a5b00; }}
        .status-upcoming {{ background: #e2e3e5; color: #383d41; }}
    </style>
    <div class="lineup-container">
    """

    # Cards from `svc.lineup_cards`: what each shows, grouped by position.
    for group in svc.lineup_cards(team_df, is_live):
        html += f"""
        <div class="pos-group">
            <div class="pos-header" style="background: {group['color']};">{group['name']}</div>
        """

        for card in group['players']:
            shown, team, matchup = card['name'], card['team'], card['matchup']
            display_pts, live_pts, status = card['display_pts'], card['live_pts'], card['status']
            if is_live:
                if status == 'played':
                    diff = live_pts - display_pts
                    diff_sign = "+" if diff > 0 else ""
                    diff_class = "perf-up" if diff > 0 else "perf-down" if diff < 0 else ""

                    points_html = f"""
                        <div class="live-pts">{live_pts:.0f}</div>
                        <div class="perf-indicator {diff_class}">proj: {display_pts:.1f} ({diff_sign}{diff:.1f})</div>
                    """
                    card_class = "player-card played"
                    status_html = '<span class="status-badge status-played">Played</span>'
                elif status == 'dnp':
                    # Match over, never came on - the projection can no longer arrive
                    points_html = f"""
                        <div class="live-pts">0</div>
                        <div class="perf-indicator perf-down">proj: {display_pts:.1f} (-{display_pts:.1f})</div>
                    """
                    card_class = "player-card dnp"
                    status_html = '<span class="status-badge status-dnp">Did not play</span>'
                else:
                    points_html = f"""
                        <div class="proj-only">{display_pts:.1f}</div>
                        <div class="proj-pts">projected</div>
                    """
                    if status == 'live':
                        card_class = "player-card upcoming"
                        status_html = '<span class="status-badge status-live">In play</span>'
                    else:
                        card_class = "player-card upcoming"
                        status_html = '<span class="status-badge status-upcoming">Upcoming</span>'
            else:
                points_html = f'<div class="proj-only">{display_pts:.1f}</div>'
                card_class = "player-card"
                status_html = ""

            html += f"""
            <div class="{card_class}">
                <div class="player-info">
                    <div class="player-name">{shown}{status_html}</div>
                    <div class="player-team">{team}</div>
                    <div class="player-matchup">{matchup}</div>
                </div>
                <div class="player-points">{points_html}</div>
            </div>
            """

        html += "</div>"

    html += "</div>"

    # Calculate total height based on player count. Every term is measured from the
    # CSS above -- the iframe does not scroll, so an underestimate silently clips the
    # last card off the bottom of the lineup.
    #   card    = 8+8 padding + 18 name + 14 team + 14 matchup + 4 margin = 66
    #   heading = 6+6 padding + 14 text + 6 margin                       = 32
    #   group   = 12 margin-bottom
    player_count = len(team_df)
    pos_groups = team_df['Position'].nunique() if 'Position' in team_df.columns else 4
    height = 8 + (player_count * 66) + (pos_groups * 44)
    components.html(html, height=height, scrolling=False)


def _render_draft_bench_section(bench_df: pd.DataFrame, is_live: bool = False):
    """
    Render bench slots below the starting XI. GK is shown first (fixed sub), then the
    3 outfield players sorted by projected points descending (optimal auto-sub order).
    """
    cards = svc.bench_cards(bench_df, is_live)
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
        label, meta, display_pts = card['label'], card['meta'], card['display_pts']
        live_pts, status = card['live_pts'], card['status']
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
                <div class="bench-player-name">{card['name']}</div>
                <div class="bench-player-meta">{meta}</div>
            </div>
            <div class="bench-pts">{points_html}</div>
        </div>
        """

    html += "</div>"
    # 7+7 padding + 17 name + 14 meta + 4 margin = 49 per card, + header (32) + margin (8)
    height = 40 + (len(cards) * 49) + 8
    components.html(html, height=height, scrolling=False)


# --- Win % bar (two-color) ---
def _render_winprob_bar(team1_name: str, team2_name: str, p_team1: float):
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
        height: 36px;                  /* thicker bar */
        border-radius: 9999px;
        overflow: hidden;
        box-shadow: inset 0 0 0 1px rgba(0,0,0,0.08);
      }}
      .wpb-left  {{ background: #2563eb; }}  /* blue  */
      .wpb-right {{ background: #dc2626; }}  /* red   */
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




def _render_fixtures_overview(overview_data: list, gw_is_live: bool = False):
    """The overview table, from `svc.overview` rows.

    Those rows come from the same analysis the Detailed Match Analysis uses,
    with the same FFP frame -- the two once printed different projected scores
    for one fixture when the overview was not given it.
    """
    if not overview_data:
        st.warning("Could not calculate projections for fixtures.")
        return

    # Build HTML table with fancy styling - different layout for live vs pre-match
    if gw_is_live:
        # Live layout: Live Score | Updated Proj | Win % | vs | Win % | Updated Proj | Live Score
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

            # Calculate performance vs original projection
            perf1 = row["live1"] - (row["orig1"] * (row["live1"] / row["blended1"])) if row["blended1"] > 0 else 0
            perf2 = row["live2"] - (row["orig2"] * (row["live2"] / row["blended2"])) if row["blended2"] > 0 else 0

            # Format: Live pts on top, blended proj below, original proj as reference
            diff1 = row["blended1"] - row["orig1"]
            diff2 = row["blended2"] - row["orig2"]
            diff1_class = "perf-up" if diff1 > 0 else "perf-down" if diff1 < 0 else ""
            diff2_class = "perf-up" if diff2 > 0 else "perf-down" if diff2 < 0 else ""
            diff1_sign = "+" if diff1 > 0 else ""
            diff2_sign = "+" if diff2 > 0 else ""

            score1_html = f'''
                <div class="live-score">{row["live1"]:.0f}</div>
                <div class="blended-score">→ {row["blended1"]:.1f} proj</div>
                <div class="orig-proj">orig: {row["orig1"]:.1f} <span class="{diff1_class}">({diff1_sign}{diff1:.1f})</span></div>
            '''
            score2_html = f'''
                <div class="live-score">{row["live2"]:.0f}</div>
                <div class="blended-score">→ {row["blended2"]:.1f} proj</div>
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
            body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: transparent; }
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
    table_height = 70 + (len(overview_data) * row_height)
    components.html(html, height=table_height, scrolling=False)


def _render_team_header(t, gw_is_live, use_blended):
    """A side's score card: live points heading for the blended total, or
    the pre-match projection."""
    name, score, live, pre = t["display_name"], t["score"], t["live"], t["pre_match"]
    if gw_is_live and live is not None:
        diff = score - pre
        sign = "+" if diff > 0 else ""
        tone = '#00ff87' if diff > 0 else '#ff6b6b' if diff < 0 else 'rgba(255,255,255,0.6)'
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #37003c 0%, #5a0050 100%); padding: 16px; border-radius: 10px; margin-bottom: 12px;">
            <div style="color: white; font-size: 14px; font-weight: 500; margin-bottom: 4px;">{name}</div>
            <div style="display: flex; align-items: baseline; gap: 12px;">
                <span style="color: #00ff87; font-size: 32px; font-weight: 700;">{live:.0f}</span>
                <span style="color: rgba(255,255,255,0.7); font-size: 16px;">→ {score:.1f} proj</span>
            </div>
            <div style="color: rgba(255,255,255,0.6); font-size: 12px; margin-top: 4px;">
                Pre-match: {pre:.1f} <span style="color: {tone};">({sign}{diff:.1f})</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        label = "Projected Points (Rotowire + FFP)" if use_blended else "Projected Points (Rotowire)"
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #37003c 0%, #5a0050 100%); padding: 16px; border-radius: 10px; margin-bottom: 12px;">
            <div style="color: white; font-size: 14px; font-weight: 500; margin-bottom: 4px;">{name}</div>
            <div style="color: #00ff87; font-size: 32px; font-weight: 700;">{score:.1f}</div>
            <div style="color: rgba(255,255,255,0.6); font-size: 12px;">{label}</div>
        </div>
        """, unsafe_allow_html=True)


def _render_h2h(h2h, name1, name2):
    """The head-to-head record and past meetings (`svc.head_to_head`)."""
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
            render_styled_table(h2h["matches"],
                                text_align={"Gameweek": "center", "Result": "center"})


def show_fixtures_page():
    st.title("Upcoming Fixtures & Projections")

    current_gw = config.CURRENT_GAMEWEEK
    gw_is_live = is_gameweek_live(current_gw)

    # Header with refresh button and live indicator
    col1, col2, col3 = st.columns([5, 1, 1])
    with col1:
        if gw_is_live:
            st.subheader(f"🔴 LIVE - Gameweek {current_gw}")
        else:
            st.subheader(f"Gameweek {current_gw} Fixtures Overview")
    with col2:
        if gw_is_live:
            # Auto-refresh toggle for live games
            auto_refresh = st.checkbox("Auto", value=False, help="Auto-refresh every 60s")
            if auto_refresh:
                import time
                time.sleep(0.1)  # Small delay to prevent infinite loop
                st.rerun()
    with col3:
        if st.button("🔄", help="Refresh live data"):
            # Clear cached live stats
            get_live_gameweek_stats.clear()
            is_gameweek_live.clear()
            config.refresh_gameweek()
            st.rerun()

    ctx = svc.page_context(config.FPL_DRAFT_LEAGUE_ID)
    if ctx["status"] == "no_fixtures":
        st.warning("No fixtures found for the current gameweek.")
        return
    render_ffp_status(ctx["ffp_feed"], config.CURRENT_GAMEWEEK)
    if ctx["status"] == "no_projections":
        st.warning("Rotowire projections unavailable.")
        for fixture in ctx["fixtures"]:
            st.text(fixture)
        return

    spinner_msg = "Calculating live scores..." if gw_is_live else "Calculating projections for all fixtures..."
    with st.spinner(spinner_msg):
        rows = svc.overview(ctx)
    _render_fixtures_overview(rows, gw_is_live=gw_is_live)
    st.caption(svc.model_caption(ctx))

    st.divider()
    st.subheader("Detailed Match Analysis")
    fixture_selection = st.selectbox("Select a fixture to analyze:", ctx["fixtures"])
    if not fixture_selection:
        return
    d = svc.detail(fixture_selection, ctx)
    if d is None:
        st.error(
            "**Could not analyze this fixture.** Player projections may be unavailable "
            "or team rosters could not be resolved. Try selecting a different fixture."
        )
        return
    t1, t2 = d["teams"]

    st.subheader("Win Probability")
    _render_winprob_bar(t1["display_name"], t2["display_name"], d["p_team1"])
    if d["subs"]:
        st.info("**Auto-subs:** " + " | ".join(d["subs"]))

    st.subheader("Team Lineups")
    col1, col2 = st.columns(2)
    for col, t in ((col1, t1), (col2, t2)):
        with col:
            _render_team_header(t, gw_is_live, d["use_blended"])
            _render_team_lineup(t["frame"], t["name"], is_live=gw_is_live)
            if not t["bench_frame"].empty:
                _render_draft_bench_section(t["bench_frame"], is_live=gw_is_live)

    team1_diffs, team2_diffs = d["diffs"]
    if team1_diffs or team2_diffs:
        render_key_differentials(team1_diffs, team2_diffs, t1["display_name"],
                                 t2["display_name"], is_draft=True)

    h2h = svc.head_to_head(config.FPL_DRAFT_LEAGUE_ID, t1["name"], t2["name"])
    if h2h:
        _render_h2h(h2h, t1["display_name"], t2["display_name"])
