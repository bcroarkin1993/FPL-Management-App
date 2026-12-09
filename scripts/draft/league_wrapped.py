"""
FPL Draft League Wrapped — league-wide end-of-season summary page.

9-part narrative:
  1. League Champion     (hero banner + final standings)
  2. Season Journey      (cumulative points race + league position timeline)
  3. Season's Top Players (FPL award winners + position leaderboards + league ownership)
  4. League Awards       (8 superlatives)
  5. Gameweek Highlights (highest/lowest GW, closest H2H, biggest rank swing)
  6. Head-to-Head Records (full W-D-L matrix + notable rivalries)
  7. Draft Board         (league-wide steals & busts)
  8. Transfer Window     (activity leaderboard + best/worst moves)
  9. Lineup Management   (bench points missed leaderboard)
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

import config
from scripts.common import charts
from scripts.common.bench_analysis import compute_draft_league_bench_data
from scripts.common.display_names import display_of
from scripts.common.error_helpers import get_logger
from scripts.common.styled_tables import render_styled_table
from scripts.common.fpl_draft_api import (
    _get_draft_gw_live_points,
    get_current_gameweek,
    get_draft_league_details,
    get_draft_team_players_with_points,
    get_fpl_player_mapping,
    get_waiver_transactions_up_to_gameweek,
    is_season_complete,
    pull_fpl_player_stats,
)
from scripts.common.luck_analysis import calculate_all_play_standings, extract_draft_gw_scores
from scripts.common.player_matching import canonical_normalize
from scripts.draft.home import build_draft_history_df, season_label_from_league_data as _season_label_from_league_data
from scripts.draft.league_analysis import build_h2h_matrix, get_matches_df, get_team_names
from scripts.draft.pdf_export import generate_league_wrapped_pdf
from scripts.draft.season_wrapped import (
    _compute_league_superlatives,
    show_season_wrapped_page,
)
from scripts.common.wrapped_archive import (
    list_archived_seasons,
    load_archived_season,
    save_archived_season,
)

_logger = get_logger("fpl_app.draft.league_wrapped")

# The compute half lives in wrapped_service (shared with the API); these are
# the names this page has always used for it.
from scripts.draft import wrapped_service  # noqa: E402
from scripts.draft.wrapped_service import (  # noqa: E402,F401
    _build_player_ownership, _compute_gw_highlights, _compute_h2h_matrix_df,
    _compute_league_awards_list, _compute_league_draft_board, _compute_league_transfer_stats,
    _compute_top_players, _fpl_display_name, _h2h_df_to_dict, _standings_list_from_league_data,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_PURPLE = "#7B2FBE"
_GOLD = "#FFD700"
_RED = "#FF4B4B"
_GREEN = "#00ff87"

# One of nine page-local copies of this dict, in five variants. This one was
# byte-identical to Season Wrapped's, so the alias is a provable no-op --
# scripts/common/charts.py carries the rationale and the two that diverged.
_DARK_CHART_LAYOUT = charts.DARK_LAYOUT_BARE

_TEAM_COLORS = [
    "#7B2FBE", "#00b4d8", "#f72585", "#4cc9f0", "#43aa8b",
    "#f8961e", "#90be6d", "#f94144", "#9d4edd", "#3a86ff",
    "#06d6a0", "#ef476f",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _section_header(icon: str, title: str, subtitle: str = "") -> None:
    sub_html = f'<p style="color:#9ca3af;margin-top:4px;font-size:14px;">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<h2 style="color:{_PURPLE};border-bottom:2px solid {_PURPLE};padding-bottom:8px;">'
        f'{icon} {title}</h2>{sub_html}',
        unsafe_allow_html=True,
    )


def _award_card(icon: str, title: str, team: str, detail: str, accent: str = _PURPLE) -> str:
    return (
        f'<div style="border:1px solid {accent};border-radius:10px;padding:16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;'
        f'color:#e0e0e0;height:100%;">'
        f'<div style="font-size:2em;margin-bottom:8px;">{icon}</div>'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{title}</div>'
        f'<div style="color:{accent};font-size:16px;font-weight:700;margin-bottom:4px;">{team}</div>'
        f'<div style="color:#888;font-size:12px;">{detail}</div>'
        f'</div>'
    )


def _mini_card(label: str, value: str, detail: str = "", accent: str = _PURPLE) -> str:
    det = f'<div style="color:#888;font-size:11px;margin-top:3px;">{detail}</div>' if detail else ""
    return (
        f'<div style="border:1px solid #333;border-radius:8px;padding:12px 14px;'
        f'background:#16213e;text-align:center;color:#e0e0e0;">'
        f'<div style="color:#9ca3af;font-size:10px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:4px;">{label}</div>'
        f'<div style="color:{accent};font-size:18px;font-weight:700;">{value}</div>'
        f'{det}</div>'
    )


# ---------------------------------------------------------------------------
# Data: GW highlights
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Data: Season's top players
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Render: Season's top players
# ---------------------------------------------------------------------------

def _render_top_players(data: Dict) -> None:
    if not data:
        st.info("No player data available.")
        return

    awards = data.get("awards", {})
    by_position = data.get("by_position", {})

    # FPL season awards row
    st.markdown(
        '<p style="color:#9ca3af;font-size:13px;margin-bottom:14px;">'
        'Global FPL award winners this season, with a note on who in your league held them.</p>',
        unsafe_allow_html=True,
    )

    AWARD_CONFIG = [
        ("points_leader", "🏅", "Points Champion", _GOLD),
        ("golden_boot", "⚽", "Golden Boot", _GREEN),
        ("assist_king", "🅰️", "Assist King", "#00b4d8"),
        ("golden_glove", "🧤", "Golden Glove", _PURPLE),
        ("bonus_king", "⭐", "Bonus King", "#f8961e"),
    ]

    cols = st.columns(5)
    for col, (key, icon, title, accent) in zip(cols, AWARD_CONFIG):
        award = awards.get(key)
        if not award:
            continue
        owned_by = award.get("owned_by")
        if owned_by:
            owner_html = f'<span style="color:{_GREEN};font-weight:600;">✓ {owned_by}</span>'
        else:
            owner_html = '<span style="color:#555;">Unclaimed</span>'
        detail = (
            f'{award["stat_value"]} {award["stat_label"]} · {award["club"]}'
            f'<br>{owner_html}'
        )
        with col:
            st.markdown(_award_card(icon, title, award["name"], detail, accent), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Position leaderboards
    st.markdown(
        '<p style="color:#9ca3af;font-size:13px;margin-bottom:10px;">'
        'Top 3 FPL players at each position by total season points.</p>',
        unsafe_allow_html=True,
    )

    RANK_COLORS = ["#FFD700", "#C0C0C0", "#CD7F32", "#9ca3af", "#9ca3af"]
    RANK_LABELS = ["1st", "2nd", "3rd", "4th", "5th"]
    POS_ICONS = {"GK": "🧤", "DEF": "🛡️", "MID": "⚡", "FWD": "⚽"}

    pos_cols = st.columns(4)
    for col, pos in zip(pos_cols, ["GK", "DEF", "MID", "FWD"]):
        players = by_position.get(pos, [])
        with col:
            st.markdown(
                f'<div style="text-align:center;color:#9ca3af;font-weight:700;font-size:13px;'
                f'text-transform:uppercase;letter-spacing:1px;margin-bottom:10px;">'
                f'{POS_ICONS.get(pos, "")} {pos}</div>',
                unsafe_allow_html=True,
            )
            for i, p in enumerate(players):
                rank_color = RANK_COLORS[i] if i < 3 else "#888"
                rank_label = RANK_LABELS[i] if i < 3 else f"{i + 1}th"
                owned_by = p.get("owned_by")
                owner_html = (
                    f'<div style="color:{_GREEN};font-size:10px;margin-top:2px;">✓ {owned_by}</div>'
                    if owned_by
                    else '<div style="color:#444;font-size:10px;margin-top:2px;">Unclaimed</div>'
                )
                card_html = (
                    f'<div style="border:1px solid #2a2a3e;border-radius:8px;padding:10px 12px;'
                    f'background:#16213e;margin-bottom:8px;color:#e0e0e0;">'
                    f'<div style="display:flex;align-items:flex-start;gap:8px;">'
                    f'<span style="color:{rank_color};font-weight:700;font-size:12px;'
                    f'min-width:26px;padding-top:1px;">{rank_label}</span>'
                    f'<div style="flex:1;min-width:0;">'
                    f'<div style="color:#e0e0e0;font-size:13px;font-weight:600;'
                    f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{p["name"]}</div>'
                    f'<div style="color:#888;font-size:11px;">{p["club"]} · '
                    f'<span style="color:{rank_color};font-weight:700;">{p["total_points"]} pts</span></div>'
                    f'{owner_html}'
                    f'</div></div></div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data: League draft board (all teams)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Data: League transfer stats
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Part 1: League Champion
# ---------------------------------------------------------------------------

def _render_champion_banner(league_data: dict) -> None:
    standings = league_data.get("standings", [])
    entries = league_data.get("league_entries", [])
    if not standings or not entries:
        st.info("No standings data yet.")
        return

    entry_names = {e["id"]: e["entry_name"] for e in entries}
    sorted_standings = sorted(standings, key=lambda s: s.get("rank", 999))

    winner = sorted_standings[0]
    winner_name = entry_names.get(winner.get("league_entry"), "?")
    w = winner.get("matches_won", 0)
    d = winner.get("matches_drawn", 0)
    l = winner.get("matches_lost", 0)
    pts_for = winner.get("points_for", 0)
    league_pts = w * 3 + d

    st.markdown(
        f'<div style="background:linear-gradient(135deg,#1a1a2e 0%,#2d1b69 50%,#1a1a2e 100%);'
        f'border:2px solid {_GOLD};border-radius:16px;padding:32px;text-align:center;margin-bottom:20px;">'
        f'<div style="font-size:3em;margin-bottom:8px;">🏆</div>'
        f'<div style="color:{_GOLD};font-size:2.2em;font-weight:800;margin-bottom:4px;">{winner_name}</div>'
        f'<div style="color:#e0e0e0;font-size:1.1em;margin-bottom:12px;">{config.display_pl_season_label()} League Champion</div>'
        f'<div style="color:#9ca3af;font-size:1em;">'
        f'{w}W – {d}D – {l}L &nbsp;|&nbsp; {league_pts} league pts &nbsp;|&nbsp; {pts_for:,} FPL pts'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Runner-up + Relegated side by side
    if len(sorted_standings) >= 2:
        ru = sorted_standings[1]
        ru_name = entry_names.get(ru.get("league_entry"), "?")
        ru_w = ru.get("matches_won", 0)
        ru_d = ru.get("matches_drawn", 0)
        ru_l = ru.get("matches_lost", 0)
        ru_lp = ru_w * 3 + ru_d

        ru_html = (
            f'<div style="flex:1;border:1px solid #9d4edd;border-radius:10px;padding:16px 14px;'
            f'background:#16213e;text-align:center;color:#e0e0e0;">'
            f'<div style="font-size:1.8em;margin-bottom:6px;">🥈</div>'
            f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;'
            f'letter-spacing:2px;margin-bottom:6px;">Runner-Up</div>'
            f'<div style="color:#9d4edd;font-size:17px;font-weight:700;margin-bottom:5px;">{ru_name}</div>'
            f'<div style="color:#888;font-size:12px;">'
            f'{ru_w}W – {ru_d}D – {ru_l}L &nbsp;·&nbsp; {ru_lp} league pts</div>'
            f'</div>'
        )

        rel_html = ""
        if len(sorted_standings) >= 3:
            rel = sorted_standings[-1]
            rel_name = entry_names.get(rel.get("league_entry"), "?")
            rel_w = rel.get("matches_won", 0)
            rel_d = rel.get("matches_drawn", 0)
            rel_l = rel.get("matches_lost", 0)
            rel_lp = rel_w * 3 + rel_d
            rel_html = (
                f'<div style="flex:1;background:linear-gradient(135deg,#2d0000 0%,#1a0000 100%);'
                f'border:2px solid {_RED};border-radius:10px;padding:16px 14px;text-align:center;">'
                f'<div style="font-size:1.8em;margin-bottom:6px;">❌</div>'
                f'<div style="color:{_RED};font-size:12px;font-weight:900;'
                f'text-transform:uppercase;letter-spacing:3px;margin-bottom:6px;">Relegated</div>'
                f'<div style="color:#ff8080;font-size:17px;font-weight:700;margin-bottom:5px;">{rel_name}</div>'
                f'<div style="color:#cc4444;font-size:12px;">'
                f'{rel_w}W – {rel_d}D – {rel_l}L &nbsp;·&nbsp; {rel_lp} league pts'
                f'&nbsp;·&nbsp; <em>Removed for 2026/27</em></div>'
                f'</div>'
            )

        st.markdown(
            f'<div style="display:flex;gap:12px;margin-bottom:14px;">'
            f'{ru_html}{rel_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Final standings table
    rows = []
    for row in sorted_standings:
        eid = row.get("league_entry")
        name = entry_names.get(eid, "?")
        rw = row.get("matches_won", 0)
        rd = row.get("matches_drawn", 0)
        rl = row.get("matches_lost", 0)
        pf = row.get("points_for", 0)
        pa = row.get("points_against", 0)
        lp = rw * 3 + rd
        rank = row.get("rank", "?")
        rows.append({"Rank": rank, "Team": name, "W": rw, "D": rd, "L": rl,
                     "League Pts": lp, "Pts For": pf, "Pts Against": pa,
                     "Pts Diff": pf - pa})
    if rows:
        df_standings = pd.DataFrame(rows)
        render_styled_table(
            df_standings,
            title="Final League Standings",
            col_formats={"Pts For": "{:,}", "Pts Against": "{:,}", "Pts Diff": "{:+,}"},
            text_align={"Rank": "center", "Team": "left",
                        "W": "center", "D": "center", "L": "center"},
            positive_color_cols=["League Pts", "Pts For", "Pts Diff"],
            negative_color_cols=["Pts Against"],
            highlight_row=lambda row: row.get("Rank") == 1,
        )


# ---------------------------------------------------------------------------
# Part 2: Season Journey
# ---------------------------------------------------------------------------

def _render_season_journey(history_df: pd.DataFrame) -> None:
    if history_df is None or history_df.empty:
        st.info("No season history data available.")
        return

    teams = sorted(history_df["Team"].unique().tolist())

    # Identify champion (lowest final League_Position)
    last_gw = history_df["Gameweek"].max()
    final = history_df[history_df["Gameweek"] == last_gw][["Team", "League_Position"]]
    champion = final.loc[final["League_Position"].idxmin(), "Team"] if not final.empty else None

    color_map = {team: _TEAM_COLORS[i % len(_TEAM_COLORS)] for i, team in enumerate(teams)}
    if champion:
        color_map[champion] = _GOLD

    # Cumulative points race
    fig1 = go.Figure()
    for team in teams:
        tdf = history_df[history_df["Team"] == team].sort_values("Gameweek")
        is_champ = team == champion
        fig1.add_trace(go.Scatter(
            x=tdf["Gameweek"],
            y=tdf["Total_Points"],
            name=team,
            mode="lines",
            line=dict(color=color_map[team], width=3 if is_champ else 1.5),
        ))
    fig1.update_layout(
        **_DARK_CHART_LAYOUT,
        title=dict(text="📈 Cumulative Points Race", font=dict(size=18, color="#ffffff"),
                   x=0.5, xanchor="center"),
        height=420,
    )
    fig1.update_xaxes(title="Gameweek", dtick=2, gridcolor="#2a2a3e")
    fig1.update_yaxes(title="Total FPL Points", gridcolor="#2a2a3e")
    st.plotly_chart(fig1, use_container_width=True)

    # League position timeline
    fig2 = go.Figure()
    num_teams = len(teams)
    for team in teams:
        tdf = history_df[history_df["Team"] == team].sort_values("Gameweek")
        is_champ = team == champion
        fig2.add_trace(go.Scatter(
            x=tdf["Gameweek"],
            y=tdf["League_Position"],
            name=team,
            mode="lines",
            line=dict(color=color_map[team], width=3 if is_champ else 1.5),
        ))
    fig2.update_layout(
        **_DARK_CHART_LAYOUT,
        title=dict(text="🏅 League Position Timeline", font=dict(size=18, color="#ffffff"),
                   x=0.5, xanchor="center"),
        height=420,
    )
    fig2.update_xaxes(title="Gameweek", dtick=2, gridcolor="#2a2a3e")
    fig2.update_yaxes(
        title="League Position",
        autorange="reversed",
        dtick=1,
        range=[num_teams + 0.5, 0.5],
        gridcolor="#2a2a3e",
    )
    st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------------------
# Part 3: League Awards
# ---------------------------------------------------------------------------

def _render_league_awards(superlatives: Dict, history_df: pd.DataFrame) -> None:
    awards = _compute_league_awards_list(superlatives, history_df)
    _render_archived_league_awards(awards)


# ---------------------------------------------------------------------------
# Part 4: Gameweek Highlights
# ---------------------------------------------------------------------------

def _render_gw_highlights(highlights: Dict) -> None:
    if not highlights:
        st.info("Not enough data for GW highlights.")
        return

    high = highlights.get("highest_gw", {})
    low = highlights.get("lowest_gw", {})
    blowout = highlights.get("biggest_blowout", {})
    swing = highlights.get("biggest_rank_swing", {})

    cards = []

    if high:
        cards.append(_mini_card(
            "🔥 Highest GW Score",
            f'{high.get("score", "?")} pts',
            f'{high.get("team", "?")} — GW{high.get("gw", "?")}',
            _GOLD,
        ))
    if low:
        cards.append(_mini_card(
            "🥶 Lowest GW Score",
            f'{low.get("score", "?")} pts',
            f'{low.get("team", "?")} — GW{low.get("gw", "?")}',
            _RED,
        ))
    if blowout:
        cards.append(_mini_card(
            "💥 Biggest Blowout",
            f'{blowout.get("score1", "?")} – {blowout.get("score2", "?")}',
            f'{blowout.get("winner", "?")} def. {blowout.get("loser", "?")} by {blowout.get("margin", "?")} pts (GW{blowout.get("gw", "?")})',
            "#00b4d8",
        ))
    if swing:
        cards.append(_mini_card(
            f'{swing.get("direction", "📊")} Biggest Rank Swing',
            f'{swing.get("swing", "?")} places',
            f'{swing.get("team", "?")} — #{swing.get("from_rank", "?")} → #{swing.get("to_rank", "?")} in GW{swing.get("gw", "?")}',
            "#9d4edd",
        ))

    cols = st.columns(len(cards)) if cards else st.columns(1)
    for col, card in zip(cols, cards):
        col.markdown(card, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Part 5: Head-to-Head Records
# ---------------------------------------------------------------------------

def _render_h2h_records(league_data: dict) -> None:
    h2h_matrix = _compute_h2h_matrix_df(league_data)
    if h2h_matrix.empty:
        st.info("No match data available.")
        return
    _render_h2h_matrix_table(h2h_matrix)


def _render_h2h_matrix_table(h2h_matrix: pd.DataFrame) -> None:
    """Render an H2H W-D-L matrix + notable rivalries. Pure function of the
    matrix itself — shared by the live path above (which computes the
    matrix from match records) and the archived-season path (which
    reconstructs the same matrix shape from stored data instead)."""
    if h2h_matrix.empty:
        st.info("No H2H data available.")
        return

    teams = h2h_matrix.index.tolist()

    def _parse_wdl(cell: str) -> Tuple[int, int, int]:
        if cell == "-" or not cell:
            return (0, 0, 0)
        parts = cell.split("-")
        if len(parts) == 3:
            try:
                return (int(parts[0]), int(parts[1]), int(parts[2]))
            except ValueError:
                return (0, 0, 0)
        return (0, 0, 0)

    _TH = (
        "background:linear-gradient(135deg,#37003c,#5a0060);color:#00ff87;"
        "font-weight:600;font-size:12px;padding:10px 12px;"
        "border-bottom:2px solid #5a0060;white-space:nowrap;text-align:center;"
    )
    _TD_TEAM = (
        "padding:10px 12px;background:#1e1e2e;color:#e0e0e0;font-weight:700;"
        "white-space:nowrap;border:1px solid #2a2a3a;font-size:13px;"
    )

    def _cell_bg(cell: str) -> str:
        if cell == "-":
            return "background:#1a1a2e;color:#444;"
        w, d, l = _parse_wdl(cell)
        if w > l:
            return f"background:rgba(0,168,85,0.18);color:#00a855;font-weight:700;"
        if w < l:
            return f"background:rgba(255,75,75,0.15);color:{_RED};font-weight:600;"
        return f"background:rgba(255,215,0,0.10);color:{_GOLD};"

    # Build HTML table (Season Wrapped–style: purple gradient header)
    header_cells = "".join(
        f'<th style="{_TH}max-width:90px;overflow:hidden;text-overflow:ellipsis;">'
        f'{t[:12]}</th>'
        for t in teams
    )
    html = (
        f'<div style="border:1px solid #333;border-radius:10px;overflow:hidden;'
        f'overflow-x:auto;margin-bottom:1rem;">'
        f'<table style="width:100%;border-collapse:collapse;background:#1a1a2e;font-size:13px;">'
        f'<thead><tr>'
        f'<th style="{_TH}text-align:left;">Team</th>'
        f'{header_cells}'
        f'</tr></thead><tbody>'
    )
    for i, team in enumerate(teams):
        row_bg = "rgba(255,255,255,0.03)" if i % 2 == 1 else "#1a1a2e"
        row_cells = "".join(
            f'<td style="padding:10px 12px;text-align:center;border:1px solid #2a2a3a;'
            f'{_cell_bg(h2h_matrix.loc[team, opp])}">'
            f'{h2h_matrix.loc[team, opp]}</td>'
            for opp in teams
        )
        html += (
            f'<tr style="background:{row_bg};">'
            f'<td style="{_TD_TEAM}">{team}</td>'
            f'{row_cells}</tr>'
        )
    html += "</tbody></table></div>"
    st.markdown(html, unsafe_allow_html=True)
    st.caption("Green = winning record · Red = losing record · Gold = .500")

    # Notable rivalries
    _render_notable_rivalries(h2h_matrix, _parse_wdl)


def _render_notable_rivalries(h2h_matrix: pd.DataFrame, parse_fn) -> None:
    """Find and display the most one-sided and most evenly matched H2H pairs."""
    teams = h2h_matrix.index.tolist()
    seen: set = set()
    most_lopsided = {"margin": -1, "team1": "", "team2": "", "record": ""}
    most_even = {"margin": float("inf"), "team1": "", "team2": "", "record": ""}

    for i, t1 in enumerate(teams):
        for t2 in teams[i + 1:]:
            pair_key = tuple(sorted([t1, t2]))
            if pair_key in seen:
                continue
            seen.add(pair_key)
            w1, d1, l1 = parse_fn(h2h_matrix.loc[t1, t2])
            total = w1 + d1 + l1
            if total == 0:
                continue
            lopsided_margin = abs(w1 - l1)
            if lopsided_margin > most_lopsided["margin"]:
                most_lopsided = {
                    "margin": lopsided_margin,
                    "team1": t1 if w1 >= l1 else t2,
                    "team2": t2 if w1 >= l1 else t1,
                    "record": f"{max(w1, l1)}-{d1}-{min(w1, l1)}",
                }
            even_margin = abs(w1 - l1)
            if even_margin < most_even["margin"]:
                most_even = {
                    "margin": even_margin,
                    "team1": t1,
                    "team2": t2,
                    "record": f"{w1}-{d1}-{l1}",
                }

    st.markdown("<br>", unsafe_allow_html=True)
    cols = st.columns(2)
    if most_lopsided["team1"]:
        with cols[0]:
            st.markdown(
                _award_card("⚔️", "Most One-Sided Rivalry",
                            f'{most_lopsided["team1"]} vs {most_lopsided["team2"]}',
                            most_lopsided["record"], _RED),
                unsafe_allow_html=True,
            )
    if most_even["team1"]:
        with cols[1]:
            st.markdown(
                _award_card("🤝", "Most Evenly Matched",
                            f'{most_even["team1"]} vs {most_even["team2"]}',
                            most_even["record"], "#00b4d8"),
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Part 6: Draft Board
# ---------------------------------------------------------------------------

def _render_draft_board(draft_data: Dict) -> None:
    if not draft_data:
        st.info("No draft data available.")
        return

    steals = draft_data.get("steals", [])
    busts = draft_data.get("busts", [])

    def _pick_card(pick: Dict, accent: str) -> str:
        return (
            f'<div style="border:1px solid {accent};border-radius:8px;padding:12px;'
            f'background:#16213e;margin-bottom:8px;color:#e0e0e0;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<div><div style="color:{accent};font-weight:700;font-size:14px;">{pick["player"]}</div>'
            f'<div style="color:#888;font-size:11px;">{pick["team"]} · Rd {pick["round"]} Pick {pick["pick"]}</div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<div style="color:{accent};font-size:16px;font-weight:700;">{pick["grade"]}</div>'
            f'<div style="color:#9ca3af;font-size:11px;">{pick["pts"]} pts · Δ{pick["delta"]:+.0f}</div>'
            f'</div></div></div>'
        )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div style="color:{_GREEN};font-size:14px;font-weight:700;margin-bottom:8px;">🔥 Top 5 Steals</div>', unsafe_allow_html=True)
        if steals:
            for p in steals:
                st.markdown(_pick_card(p, _GREEN), unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#888;font-size:13px;">No steals found.</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div style="color:{_RED};font-size:14px;font-weight:700;margin-bottom:8px;">💀 Top 5 Busts</div>', unsafe_allow_html=True)
        if busts:
            for p in busts:
                st.markdown(_pick_card(p, _RED), unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#888;font-size:13px;">No busts found.</div>', unsafe_allow_html=True)

    # Per-team grade summary table
    team_grades = draft_data.get("team_grades", {})
    if team_grades:
        st.markdown("<br>", unsafe_allow_html=True)
        rows = []
        for team, grades in team_grades.items():
            rows.append({
                "Team": team,
                "Steals 🔥": grades.get("Steal 🔥", 0),
                "Value ✅": grades.get("Value ✅", 0),
                "Fair ⚖️": grades.get("Fair ⚖️", 0),
                "Miss 📉": grades.get("Miss 📉", 0),
                "Busts 💀": grades.get("Bust 💀", 0),
            })
        df_grades = pd.DataFrame(rows).sort_values("Steals 🔥", ascending=False)
        render_styled_table(
            df_grades,
            title="Draft Grade Summary by Team",
            text_align={"Team": "left"},
            positive_color_cols=["Steals 🔥", "Value ✅"],
            negative_color_cols=["Busts 💀", "Miss 📉"],
        )


# ---------------------------------------------------------------------------
# Part 7: Transfer Window
# ---------------------------------------------------------------------------

def _render_transfer_window(transfer_data: Dict) -> None:
    if not transfer_data:
        st.info("No transfer data available.")
        return

    per_team = transfer_data.get("per_team", {})
    best = transfer_data.get("best_transfer", {})
    worst = transfer_data.get("worst_transfer", {})
    most_in = transfer_data.get("most_in", [])
    most_out = transfer_data.get("most_out", [])

    # Activity leaderboard
    if per_team:
        sorted_teams = sorted(per_team.items(), key=lambda x: x[1], reverse=True)
        counts = [c for _, c in sorted_teams]
        min_c, max_c = min(counts), max(counts)
        def _bar_color(c):
            t = (c - min_c) / (max_c - min_c) if max_c > min_c else 1.0
            return f'rgb({int(123 + 132*t)},{int(47 + 168*t)},{int(190*(1-t))})'
        bar_colors = [_bar_color(c) for c in counts]
        fig = go.Figure(go.Bar(
            x=[t for t, _ in sorted_teams],
            y=counts,
            marker_color=bar_colors,
            text=counts,
            textposition="outside",
            textfont=dict(color="#e0e0e0", size=13),
        ))
        fig.update_layout(
            **_DARK_CHART_LAYOUT,
            title=dict(text="Transfer Activity by Team", font=dict(size=15, color="#ffffff"),
                       x=0.5, xanchor="center", y=0.97),
            height=360,
            showlegend=False,
            margin=dict(t=55, l=65, r=20, b=90),
        )
        fig.update_xaxes(tickangle=-35, gridcolor="#2a2a3e")
        fig.update_yaxes(gridcolor="#2a2a3e", range=[0, max(counts) * 1.25])
        st.plotly_chart(fig, use_container_width=True)

    # Best and worst transfer cards
    if best or worst:
        col1, col2 = st.columns(2)
        if best:
            with col1:
                st.markdown(
                    f'<div style="border:1px solid {_GREEN};border-radius:10px;padding:16px;'
                    f'background:#16213e;color:#e0e0e0;">'
                    f'<div style="color:{_GREEN};font-weight:700;margin-bottom:6px;">✅ Best Transfer In (League)</div>'
                    f'<div style="font-size:15px;font-weight:700;color:#e0e0e0;">{best.get("player_in", "?")} picked up for {best.get("player_out", "?")}</div>'
                    f'<div style="color:#888;font-size:12px;margin-top:4px;">'
                    f'{best.get("team", "?")} · GW{best.get("gw", "?")} · '
                    f'+{best.get("net", 0)} net pts ({best.get("pts_in", 0)} in vs {best.get("pts_out", 0)} out)</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        if worst:
            with col2:
                st.markdown(
                    f'<div style="border:1px solid {_RED};border-radius:10px;padding:16px;'
                    f'background:#16213e;color:#e0e0e0;">'
                    f'<div style="color:{_RED};font-weight:700;margin-bottom:6px;">❌ Biggest Mistake Drop (League)</div>'
                    f'<div style="font-size:15px;font-weight:700;color:#e0e0e0;">{worst.get("player_out", "?")} dropped for {worst.get("player_in", "?")}</div>'
                    f'<div style="color:#888;font-size:12px;margin-top:4px;">'
                    f'{worst.get("team", "?")} · GW{worst.get("gw", "?")} · '
                    f'{worst.get("player_out", "?")} went on to score {worst.get("pts_out_after", 0)} pts</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Most in/out tables
    if most_in or most_out:
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        def _ranked_table(items, header_color, count_label):
            if not items:
                return
            rows_html = "".join(
                f'<tr style="border-bottom:1px solid #2a2a3a;background:{"rgba(255,255,255,0.03)" if i % 2 else "#1a1a2e"};">'
                f'<td style="padding:10px 14px;color:#e0e0e0;font-size:13px;">{i + 1}. {name}</td>'
                f'<td style="padding:10px 14px;text-align:right;">'
                f'<span style="background:{header_color};color:#000;border-radius:12px;'
                f'padding:3px 12px;font-size:13px;font-weight:700;">{cnt}</span>'
                f'</td></tr>'
                for i, (name, cnt) in enumerate(items)
            )
            st.markdown(
                f'<div style="border:1px solid #333;border-radius:10px;overflow:hidden;">'
                f'<table style="width:100%;border-collapse:collapse;background:#1a1a2e;">'
                f'<thead><tr style="background:linear-gradient(135deg,#37003c,#5a0060);">'
                f'<th style="padding:10px 14px;color:#00ff87;text-align:left;font-size:13px;'
                f'font-weight:600;text-transform:uppercase;">Player</th>'
                f'<th style="padding:10px 14px;color:#00ff87;text-align:right;font-size:13px;'
                f'font-weight:600;text-transform:uppercase;">{count_label}</th>'
                f'</tr></thead><tbody>{rows_html}</tbody></table></div>',
                unsafe_allow_html=True,
            )

        with col1:
            st.markdown("##### 📥 Most Transferred In")
            _ranked_table(most_in, _GREEN, "Times In")
        with col2:
            st.markdown("##### 📤 Most Transferred Out")
            _ranked_table(most_out, _RED, "Times Out")


# ---------------------------------------------------------------------------
# Part 8: Lineup Management
# ---------------------------------------------------------------------------

def _render_lineup_management(bench_data_list: List[Dict]) -> None:
    if not bench_data_list:
        st.info("No bench data available.")
        return

    df = pd.DataFrame(bench_data_list)

    # Show scored vs possible totals as a summary table at top
    totals_cols = [c for c in ["Team", "Pts Scored", "Pts Possible", "Total Pts Lost"] if c in df.columns]
    if len(totals_cols) >= 3:
        df_totals = df[totals_cols].copy()
        if "Pts Scored" in df_totals.columns and "Pts Possible" in df_totals.columns:
            df_totals["Efficiency %"] = (
                df_totals["Pts Scored"] / df_totals["Pts Possible"] * 100
            ).round(1)
        render_styled_table(
            df_totals,
            title="Points Scored vs. Optimal (Season Totals)",
            text_align={"Team": "left"},
            positive_color_cols=["Pts Scored", "Efficiency %"],
            negative_color_cols=["Total Pts Lost"],
            col_formats={"Efficiency %": "{:.1f}%"},
        )
        st.markdown("<br>", unsafe_allow_html=True)

    # Lineup management detail table
    detail_cols = [c for c in ["Team", "Avg Lost/GW", "Selection %", "Bench Mgmt Score",
                                "Avg Bench/GW", "Worst GW"] if c in df.columns]
    if detail_cols:
        df_detail = df[detail_cols].copy()
        render_styled_table(
            df_detail,
            title="Lineup Management Detail",
            text_align={"Team": "left", "Worst GW": "left"},
            col_formats={
                "Avg Lost/GW": "{:.1f}",
                "Selection %": "{:.1f}%",
                "Bench Mgmt Score": "{:.1f}",
                "Avg Bench/GW": "{:.1f}",
            },
            positive_color_cols=["Bench Mgmt Score", "Selection %"],
            negative_color_cols=["Avg Lost/GW"],
        )
        st.caption("Sorted by Bench Mgmt Score (best → worst)")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Archived-season rendering (no live API calls — reads from wrapped_archive)
# ---------------------------------------------------------------------------

def _render_archived_champion_banner(standings: list) -> None:
    """Champion/runner-up/last-place banner + final standings, from archived
    (already name-resolved) standings — the raw-API entry_id -> name lookup
    _render_champion_banner() needs isn't relevant here, everything is
    already flat."""
    if not standings:
        st.info("No standings data available.")
        return

    def _league_pts(row):
        return row.get("league_pts", row.get("w", 0) * 3 + row.get("d", 0))

    sorted_standings = sorted(standings, key=lambda s: s.get("rank", 999))
    winner = sorted_standings[0]

    st.markdown(
        f'<div style="background:linear-gradient(135deg,#1a1a2e 0%,#2d1b69 50%,#1a1a2e 100%);'
        f'border:2px solid {_GOLD};border-radius:16px;padding:32px;text-align:center;margin-bottom:20px;">'
        f'<div style="font-size:3em;margin-bottom:8px;">🏆</div>'
        f'<div style="color:{_GOLD};font-size:2.2em;font-weight:800;margin-bottom:4px;">{winner.get("team", "?")}</div>'
        f'<div style="color:#e0e0e0;font-size:1.1em;margin-bottom:12px;">League Champion</div>'
        f'<div style="color:#9ca3af;font-size:1em;">'
        f'{winner.get("w", 0)}W – {winner.get("d", 0)}D – {winner.get("l", 0)}L &nbsp;|&nbsp; '
        f'{_league_pts(winner)} league pts &nbsp;|&nbsp; {winner.get("pts_for", 0):,} FPL pts'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    if len(sorted_standings) >= 2:
        ru = sorted_standings[1]
        ru_html = (
            f'<div style="flex:1;border:1px solid #9d4edd;border-radius:10px;padding:16px 14px;'
            f'background:#16213e;text-align:center;color:#e0e0e0;">'
            f'<div style="font-size:1.8em;margin-bottom:6px;">🥈</div>'
            f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;'
            f'letter-spacing:2px;margin-bottom:6px;">Runner-Up</div>'
            f'<div style="color:#9d4edd;font-size:17px;font-weight:700;margin-bottom:5px;">{ru.get("team", "?")}</div>'
            f'<div style="color:#888;font-size:12px;">'
            f'{ru.get("w", 0)}W – {ru.get("d", 0)}D – {ru.get("l", 0)}L &nbsp;·&nbsp; {_league_pts(ru)} league pts</div>'
            f'</div>'
        )
        rel_html = ""
        if len(sorted_standings) >= 3:
            rel = sorted_standings[-1]
            rel_html = (
                f'<div style="flex:1;background:linear-gradient(135deg,#2d0000 0%,#1a0000 100%);'
                f'border:2px solid {_RED};border-radius:10px;padding:16px 14px;text-align:center;">'
                f'<div style="font-size:1.8em;margin-bottom:6px;">📍</div>'
                f'<div style="color:{_RED};font-size:12px;font-weight:900;'
                f'text-transform:uppercase;letter-spacing:3px;margin-bottom:6px;">Last Place</div>'
                f'<div style="color:#ff8080;font-size:17px;font-weight:700;margin-bottom:5px;">{rel.get("team", "?")}</div>'
                f'<div style="color:#cc4444;font-size:12px;">'
                f'{rel.get("w", 0)}W – {rel.get("d", 0)}D – {rel.get("l", 0)}L &nbsp;·&nbsp; {_league_pts(rel)} league pts</div>'
                f'</div>'
            )
        st.markdown(
            f'<div style="display:flex;gap:12px;margin-bottom:14px;">{ru_html}{rel_html}</div>',
            unsafe_allow_html=True,
        )

    rows = [
        {
            "Rank": row.get("rank", "?"), "Team": row.get("team", "?"),
            "W": row.get("w", 0), "D": row.get("d", 0), "L": row.get("l", 0),
            "League Pts": _league_pts(row),
            "Pts For": row.get("pts_for", 0), "Pts Against": row.get("pts_against", 0),
            "Pts Diff": row.get("pts_diff", row.get("pts_for", 0) - row.get("pts_against", 0)),
        }
        for row in sorted_standings
    ]
    render_styled_table(
        pd.DataFrame(rows),
        title="Final League Standings",
        col_formats={"Pts For": "{:,}", "Pts Against": "{:,}", "Pts Diff": "{:+,}"},
        text_align={"Rank": "center", "Team": "left", "W": "center", "D": "center", "L": "center"},
        positive_color_cols=["League Pts", "Pts For", "Pts Diff"],
        negative_color_cols=["Pts Against"],
        highlight_row=lambda row: row.get("Rank") == 1,
    )


def _render_archived_league_awards(awards: list) -> None:
    """8 league-award cards from an archived flat award list — reuses
    _award_card(), the same card-drawing helper the live section uses."""
    if not awards:
        st.info("No league awards data available.")
        return
    for row_start in range(0, len(awards), 4):
        cols = st.columns(4)
        for col, award in zip(cols, awards[row_start:row_start + 4]):
            col.markdown(
                _award_card(
                    award.get("icon", "🏆"), award.get("title", "?"),
                    award.get("team", "?"), award.get("detail", ""),
                    award.get("accent", _PURPLE),
                ),
                unsafe_allow_html=True,
            )
        st.markdown("<br>", unsafe_allow_html=True)


def _render_archived_league_wrapped(season: str, data: dict) -> None:
    """Render a fully-archived past season's League Wrapped — no live API
    calls, everything reads from the stored archive."""
    st.write(f"The complete {season} FPL Draft season — league-wide story. *(archived)*")

    _section_header("🏆", "League Champion", f"The {season} Draft League final standings")
    _render_archived_champion_banner(data.get("standings", []))
    st.markdown("---")

    _section_header("📈", "Season Journey", "Cumulative points race and league position over the season")
    st.info(
        "📈 Chart data isn't available for archived seasons — only the final PDF "
        "export was preserved, not the underlying per-gameweek data it was built from."
    )
    st.markdown("---")

    _section_header("🌟", "Season's Top Players",
                     f"The FPL stars who defined the {season} season — and who in your league owned them")
    _render_top_players(data.get("top_players", {}))
    st.markdown("---")

    _section_header("🎖️", "League Awards", "Eight superlatives celebrating the best (and worst) of the season")
    _render_archived_league_awards(data.get("league_awards", []))
    st.markdown("---")

    _section_header("⚡", "Gameweek Highlights", "The most memorable moments of the season")
    _render_gw_highlights(data.get("gw_highlights", {}))
    st.markdown("---")

    _section_header("⚔️", "Head-to-Head Records", "Full W-D-L matrix across all league matchups")
    h2h = data.get("h2h_matrix", {})
    teams, cells = h2h.get("teams", []), h2h.get("cells", {})
    if teams and cells:
        h2h_df = pd.DataFrame(cells).T.reindex(index=teams, columns=teams).fillna("-")
        _render_h2h_matrix_table(h2h_df)
    else:
        st.info("No H2H data available.")
    st.markdown("---")

    _section_header("🃏", "Draft Board Retrospective", "League-wide draft steals and busts")
    _render_draft_board(data.get("draft_board", {}))
    st.markdown("---")

    _section_header("🔀", "Transfer Window", "Who was most active and who won (or lost) the transfer game")
    _render_transfer_window(data.get("transfer_window", {}))
    st.markdown("---")

    _section_header("🧩", "Lineup Management", "Bench points missed — who managed their squad best?")
    _render_lineup_management(data.get("lineup_management", []))


def show_league_wrapped_page():
    st.title("League Wrapped 🏆")

    # Determine the live season from this league's own draft date (not a
    # generic calendar guess — display_pl_season_label() doesn't roll over
    # until September and previously caused a real archived season to be
    # hidden from the selector because it wrongly matched an in-progress
    # one). Fetched early and reused below; get_draft_league_details() is
    # cached, so this doesn't cost a second live request.
    league_id = config.FPL_DRAFT_LEAGUE_ID
    league_data = None
    current_season_label = None
    if league_id:
        try:
            league_data = get_draft_league_details(league_id)
        except Exception:
            league_data = None
        if league_data:
            current_season_label = _season_label_from_league_data(league_data)

    # The live season auto-archives itself on every visit (see the
    # auto-archive block below), so exclude it from the picker once that's
    # happened — otherwise it would show up twice: once as "Current Season"
    # (live) and once as its own season label (the frozen snapshot).
    archived_seasons = [s for s in list_archived_seasons() if s != current_season_label]
    season_choice = "Current Season"
    if archived_seasons:
        options = archived_seasons + ["Current Season"]
        season_choice = st.selectbox(
            "Season", options=options, index=len(options) - 1,
            key="league_wrapped_season_select",
        )

    if season_choice != "Current Season":
        archived_data = load_archived_season(season_choice)
        if not archived_data:
            st.error(f"Could not load archived data for {season_choice}.")
            return
        _render_archived_league_wrapped(season_choice, archived_data)
        return

    if not league_id:
        st.error("FPL_DRAFT_LEAGUE_ID is not configured. Check your .env file.")
        return

    # League Wrapped is an end-of-season recap, not a live progress tracker
    # — champion, awards, draft retrospective, and everything else here are
    # only meaningful once computed from final results, so the page stays
    # hidden (with no mention of the in-progress current season at all)
    # until the season has actually concluded.
    if not is_season_complete():
        st.info(
            "🏆 **League Wrapped isn't available yet.** This is an end-of-season "
            "recap, so it unlocks once the season has fully concluded. Check back "
            "after the final gameweek!"
        )
        return

    # ---------------------------------------------------------------------------
    # Load all data under a single spinner
    # ---------------------------------------------------------------------------
    with st.spinner("Building League Wrapped..."):
        if league_data is None:
            try:
                league_data = get_draft_league_details(league_id)
            except Exception as exc:
                st.error(f"Could not fetch league data: {exc}")
                return

        if not league_data:
            st.error("No league data returned. Check your FPL_DRAFT_LEAGUE_ID setting.")
            return

        season_label = current_season_label or _season_label_from_league_data(league_data)
        st.write(f"The complete {season_label} FPL Draft season — league-wide story.")

        live = wrapped_service.assemble_league_live(league_id, league_data)
        history_df = live["history_df"]
        bench_data_list = live["bench_data_list"]
        superlatives = live["superlatives"]
        highlights = live["highlights"]
        draft_data = live["draft_data"]
        transfer_data = live["transfer_data"]
        top_players_data = live["top_players"]

    # The assembly above has already auto-archived this season's snapshot:
    # that is what lets it outlive next season's Draft league-ID rollover.

    # ---------------------------------------------------------------------------
    # Render sections
    # ---------------------------------------------------------------------------

    # Part 1: League Champion
    _section_header("🏆", "League Champion", f"The {config.display_pl_season_label()} Draft League final standings")
    try:
        _render_champion_banner(league_data)
    except Exception as exc:
        _logger.warning("champion banner failed", exc_info=True)
        st.warning(f"Could not render champion banner: {exc}")
    st.markdown("---")

    # Part 2: Season Journey
    _section_header("📈", "Season Journey", "Cumulative points race and league position over the season")
    try:
        _render_season_journey(history_df)
    except Exception as exc:
        _logger.warning("season journey failed", exc_info=True)
        st.warning(f"Could not render season journey: {exc}")
    st.markdown("---")

    # Part 3: Season's Top Players
    _section_header("🌟", "Season's Top Players", f"The FPL stars who defined the {config.display_pl_season_label()} season — and who in your league owned them")
    try:
        _render_top_players(top_players_data)
    except Exception as exc:
        _logger.warning("top players failed", exc_info=True)
        st.warning(f"Could not render top players: {exc}")
    st.markdown("---")

    # Part 4: League Awards
    _section_header("🎖️", "League Awards", "Eight superlatives celebrating the best (and worst) of the season")
    try:
        _render_league_awards(superlatives, history_df)
    except Exception as exc:
        _logger.warning("league awards failed", exc_info=True)
        st.warning(f"Could not render league awards: {exc}")
    st.markdown("---")

    # Part 5: Gameweek Highlights
    _section_header("⚡", "Gameweek Highlights", "The most memorable moments of the season")
    try:
        _render_gw_highlights(highlights)
    except Exception as exc:
        _logger.warning("gw highlights failed", exc_info=True)
        st.warning(f"Could not render GW highlights: {exc}")
    st.markdown("---")

    # Part 6: Head-to-Head Records
    _section_header("⚔️", "Head-to-Head Records", "Full W-D-L matrix across all league matchups")
    try:
        _render_h2h_records(league_data)
    except Exception as exc:
        _logger.warning("h2h records failed", exc_info=True)
        st.warning(f"Could not render H2H records: {exc}")
    st.markdown("---")

    # Part 7: Draft Board Retrospective
    _section_header("🃏", "Draft Board Retrospective", "League-wide draft steals and busts")
    try:
        _render_draft_board(draft_data)
    except Exception as exc:
        _logger.warning("draft board failed", exc_info=True)
        st.warning(f"Could not render draft board: {exc}")
    st.markdown("---")

    # Part 8: Transfer Window
    _section_header("🔀", "Transfer Window", "Who was most active and who won (or lost) the transfer game")
    try:
        _render_transfer_window(transfer_data)
    except Exception as exc:
        _logger.warning("transfer window failed", exc_info=True)
        st.warning(f"Could not render transfer window: {exc}")
    st.markdown("---")

    # Part 9: Lineup Management
    _section_header("🧩", "Lineup Management", "Bench points missed — who managed their squad best?")
    try:
        _render_lineup_management(bench_data_list)
    except Exception as exc:
        _logger.warning("lineup management failed", exc_info=True)
        st.warning(f"Could not render lineup management: {exc}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")
    if st.button("📄 Generate PDF Report", type="primary"):
        with st.spinner("Generating PDF... (this may take ~30 seconds)"):
            try:
                pdf_bytes = generate_league_wrapped_pdf(
                    league_data=league_data,
                    history_df=history_df,
                    bench_data_list=bench_data_list,
                    superlatives=superlatives,
                    highlights=highlights,
                    draft_data=draft_data,
                    transfer_data=transfer_data,
                    top_players=top_players_data,
                )
                st.download_button(
                    label="⬇️ Download League Wrapped PDF",
                    data=pdf_bytes,
                    file_name=f"league_wrapped_{season_label.replace('/', '_')}.pdf",
                    mime="application/pdf",
                )
            except Exception as exc:
                _logger.error("PDF generation failed", exc_info=True)
                st.error(f"PDF generation failed: {exc}")


# ---------------------------------------------------------------------------
# Combined entry point (tabs: League + My Team)
# ---------------------------------------------------------------------------

def show_wrapped_page():
    """Single entry point with tabs for League Wrapped and My Team Wrapped."""
    tab_league, tab_team = st.tabs(["🏆  League Wrapped", "🎬  My Team Wrapped"])
    with tab_league:
        show_league_wrapped_page()
    with tab_team:
        show_season_wrapped_page()
