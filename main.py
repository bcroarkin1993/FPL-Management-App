# main.py
import logging
import os
from datetime import datetime

import streamlit as st

import config
from scripts.common.error_helpers import page_error_boundary
from scripts.common.text_helpers import TZ_ET
from scripts.fpl import app_home_service as app_home
from scripts.common.utils import (
    get_classic_bootstrap_static,
    get_fpl_player_mapping,
    get_league_entries,
    get_league_player_ownership,
    get_rotowire_player_projections,
)

_logger = logging.getLogger(__name__)

# --- Draft pages ---
from scripts.draft.home import show_home_page
from scripts.draft.fixture_projections import show_fixtures_page
from scripts.draft.team_analysis import show_team_stats_page
from scripts.draft.waiver_wire import show_waiver_wire_page
from scripts.draft.draft_helper import show_draft_helper_page
from scripts.draft.league_analysis import show_draft_league_analysis_page
from scripts.draft.trade_analyzer import show_trade_analyzer_page
from scripts.draft.league_wrapped import show_wrapped_page
from scripts.draft.commish_mode import show_commish_mode_page

# --- FPL cross-format pages ---
from scripts.fpl.fixtures import show_club_fixtures_section
from scripts.fpl.player_statistics import show_player_stats_page
from scripts.fpl.player_projections import show_player_projections_page
from scripts.fpl.projected_lineups import show_projected_lineups
from scripts.fpl.availability import show_availability_page
from scripts.fpl.price_changes import show_price_changes_page
from scripts.fpl.gameweek_review import show_gw_review_page
from scripts.fpl.settings import show_settings_page
from scripts.fpl.league_setup import show_league_setup_page

# --- Classic pages ---
from scripts.classic.home import show_classic_home_page
from scripts.classic.team_analysis import show_classic_team_analysis_page
from scripts.classic.fixture_projections import show_classic_fixture_projections_page
from scripts.classic.transfers import show_classic_transfers_page
from scripts.classic.free_hit import show_free_hit_page
from scripts.classic.chip_strategy import show_chip_strategy_page
from scripts.classic.wildcard import show_wildcard_page
from scripts.classic.initial_squad import show_initial_squad_optimizer_page
from scripts.classic.league_analysis import show_classic_league_analysis_page

# ------------------------------------------------------------
# Page config (must be first Streamlit command in the script)
# ------------------------------------------------------------
st.set_page_config(
    page_title="FPL Manager — Draft & Classic",
    page_icon="⚽",
    layout="wide",
)

# ------------------------------------------------------------
# FPL-themed CSS
# ------------------------------------------------------------
def apply_custom_styles():
    st.markdown(
        """
        <style>
        /* Sidebar: FPL deep purple */
        [data-testid="stSidebar"] {
            background-color: #37003c;
            min-width: 260px;
            padding-top: 1.5rem;
        }
        [data-testid="stSidebar"] * {
            color: #ffffff;
            font-size: 16px;
        }
        /* Radio buttons in sidebar: remove default bullet styling */
        [data-testid="stSidebar"] .stRadio label {
            cursor: pointer;
            padding: 2px 0;
        }
        [data-testid="stSidebar"] .stRadio label:hover {
            color: #04f5ff !important;
        }
        /* Active/selected radio option (FPL green) */
        [data-testid="stSidebar"] .stRadio [data-checked="true"] label {
            color: #00ff87 !important;
            font-weight: 600;
        }
        /* Section dividers */
        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.2);
        }
        /* Headings in main area */
        .main h1, .main h2, .main h3 {
            color: #37003c;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

# ------------------------------------------------------------
# Dashboard home page
# ------------------------------------------------------------
def _dashboard_css():
    """All CSS for the dashboard landing page, injected once globally."""
    return """
    <style>
    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #37003c 0%, #5a0060 50%, #37003c 100%);
        border-radius: 12px; padding: 1.2rem 1.8rem; margin-bottom: 1rem;
        color: white; position: relative; overflow: hidden;
    }
    .hero-banner::before {
        content: ''; position: absolute; top: -50%; right: -10%;
        width: 300px; height: 300px;
        background: radial-gradient(circle, rgba(0,255,135,0.15) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-banner h1 { color: #ffffff !important; font-size: 1.8rem; margin: 0 0 0.2rem 0; }
    .hero-banner .hero-sub { color: rgba(255,255,255,0.85); font-size: 0.95rem; margin: 0; }
    .hero-badges { display: flex; gap: 10px; margin-top: 0.7rem; flex-wrap: wrap; }
    .hero-badge {
        display: inline-flex; align-items: center; gap: 5px;
        padding: 4px 12px; border-radius: 16px; font-size: 0.82rem; font-weight: 600;
    }
    .badge-gw { background: rgba(0,255,135,0.2); color: #00ff87; border: 1px solid rgba(0,255,135,0.4); }
    .badge-live {
        background: rgba(0,255,135,0.25); color: #00ff87; border: 1px solid rgba(0,255,135,0.5);
        animation: pulse-glow 2s ease-in-out infinite;
    }
    .badge-upcoming { background: rgba(4,245,255,0.15); color: #04f5ff; border: 1px solid rgba(4,245,255,0.4); }
    @keyframes pulse-glow {
        0%, 100% { box-shadow: 0 0 4px rgba(0,255,135,0.3); }
        50% { box-shadow: 0 0 12px rgba(0,255,135,0.6); }
    }
    /* Section headers */
    .section-header { display: flex; align-items: center; gap: 8px; margin: 0.3rem 0 0.6rem 0; font-size: 1.1rem; font-weight: 700; color: #00ff87; background: linear-gradient(135deg, #37003c, #5a0060); padding: 10px 16px; border-radius: 8px; }
    .section-icon { font-size: 1.2rem; }
    /* Fixture cards */
    .fixture-card {
        display: flex; align-items: stretch; justify-content: space-between;
        border-radius: 8px; padding: 8px 12px; margin-bottom: 5px;
        border-left: 4px solid transparent; color: #e0e0e0;
    }
    .fixture-ft { background: #16213e; border-left-color: #555; }
    .fixture-live { background: linear-gradient(135deg, rgba(0,255,135,0.12), rgba(0,255,135,0.05)); border-left-color: #00cc6a; }
    .fixture-upcoming-card { background: #1a1a2e; border: 1px solid #333; border-left: 4px solid #5a0060; }
    .fixture-side { display: flex; flex-direction: column; justify-content: flex-start; flex: 1; }
    .fixture-side-home { align-items: flex-end; text-align: right; }
    .fixture-side-away { align-items: flex-start; text-align: left; }
    .fixture-team-row { display: flex; align-items: center; gap: 6px; min-height: 24px; }
    .fixture-side-home .fixture-team-row { justify-content: flex-end; }
    .fixture-side-away .fixture-team-row { justify-content: flex-start; }
    .fixture-team { font-weight: 700; font-size: 0.88rem; }
    .fixture-badge-img { width: 18px; height: 18px; object-fit: contain; }
    .fixture-win { color: #4ade80; }
    .fixture-loss { color: #f87171; }
    .fixture-draw { color: #9ca3af; }
    .fixture-upcoming { color: #e0e0e0; }
    .fixture-scorers { font-size: 0.72rem; color: #9ca3af; min-height: 16px; }
    .fixture-center { display: flex; flex-direction: column; align-items: center; justify-content: flex-start; min-width: 65px; padding: 0 6px; }
    .fixture-score { font-weight: 800; font-size: 0.9rem; padding: 3px 10px; border-radius: 6px; text-align: center; }
    .score-live { background: linear-gradient(135deg, #00ff87, #02efaa); color: #37003c; }
    .score-vs { background: #5a0060; color: #ffffff; }
    .score-ft { background: #333; color: #e0e0e0; }
    .fixture-status { font-size: 0.6rem; font-weight: 700; text-transform: uppercase; margin-top: 2px; letter-spacing: 0.5px; }
    .status-ft { color: #9ca3af; }
    .status-live { color: #00ff87; }
    .status-upcoming { color: #c0c0c0; }
    /* League cards */
    .league-card { background: #1a1a2e; border: 1px solid #333; border-radius: 10px; padding: 14px 16px; margin-bottom: 10px; color: #e0e0e0; }
    .league-card-header { font-weight: 700; font-size: 0.95rem; color: #00ff87; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 2px solid rgba(0,255,135,0.2); }
    .standings-row { display: flex; align-items: center; padding: 7px 12px; border-radius: 8px; margin-bottom: 5px; border: 1px solid #333; }
    .standings-row-1 { background: linear-gradient(135deg, rgba(255,215,0,0.15), rgba(255,215,0,0.05)); border-color: rgba(255,215,0,0.3); }
    .standings-row-2 { background: linear-gradient(135deg, rgba(192,192,192,0.12), rgba(192,192,192,0.05)); border-color: rgba(192,192,192,0.25); }
    .standings-row-3 { background: linear-gradient(135deg, rgba(205,127,50,0.12), rgba(205,127,50,0.05)); border-color: rgba(205,127,50,0.25); }
    .my-team-row { background: linear-gradient(135deg, rgba(0,255,135,0.15), rgba(0,255,135,0.05)) !important; border: 2px solid rgba(0,255,135,0.5) !important; }
    .my-team-row .standings-name::after { content: ' ★'; color: #00ff87; }
    .league-separator { text-align: center; color: #555; font-size: 0.8rem; padding: 1px 0; letter-spacing: 3px; }
    .standings-rank { font-size: 1.05rem; min-width: 28px; text-align: center; color: #e0e0e0; }
    .standings-name { flex: 1; font-weight: 600; color: #e0e0e0; font-size: 0.85rem; }
    .standings-record { color: #9ca3af; font-size: 0.75rem; margin-right: 8px; }
    .standings-pts { font-weight: 800; color: #00ff87; font-size: 0.88rem; background: rgba(0,255,135,0.15); padding: 2px 8px; border-radius: 10px; }
    .league-category-header { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: #9ca3af; margin: 12px 0 6px; }
    .league-category-header:first-child { margin-top: 0; }
    .league-card-info { display: flex; justify-content: space-between; align-items: center; }
    .league-card-members { color: #e0e0e0; font-size: 0.85rem; font-weight: 600; }
    .league-card-subtitle { color: #9ca3af; font-size: 0.78rem; font-style: italic; }
    /* In-form players */
    .performer-row { display: flex; align-items: center; padding: 5px 10px; border-radius: 8px; margin-bottom: 4px; background: #16213e; border: 1px solid #333; }
    .performer-rank { font-weight: 800; color: #00ff87; min-width: 24px; font-size: 0.9rem; }
    .performer-name { flex: 1; font-weight: 600; color: #e0e0e0; font-size: 0.88rem; }
    .pos-badge { display: inline-block; padding: 1px 6px; border-radius: 5px; font-size: 0.7rem; font-weight: 700; margin-right: 8px; min-width: 32px; text-align: center; }
    .pos-gk  { background: #f0c040; color: #333; }
    .pos-def { background: #4caf50; color: white; }
    .pos-mid { background: #2196f3; color: white; }
    .pos-fwd { background: #e91e63; color: white; }
    .form-badge { font-weight: 800; padding: 2px 10px; border-radius: 10px; font-size: 0.82rem; }
    .form-hot  { background: linear-gradient(135deg, #ff6b35, #ff4500); color: white; }
    .form-warm { background: linear-gradient(135deg, #ffa726, #ff9800); color: white; }
    .form-ok   { background: #e0e0e0; color: #333; }
    .team-badge { color: #9ca3af; font-size: 0.78rem; margin-right: 8px; min-width: 32px; }
    .pts-label { color: #9ca3af; font-size: 0.78rem; margin-left: 8px; }
    /* Injury watchlist */
    .injury-row { display: flex; align-items: center; padding: 5px 10px; border-radius: 8px; margin-bottom: 4px; border: 1px solid #333; background: #1a1a2e; }
    .injury-out { border-left: 3px solid #b91c1c; }
    .injury-doubtful { border-left: 3px solid #b45309; }
    .injury-name { flex: 1; font-weight: 700; color: #e0e0e0; font-size: 0.88rem; }
    .status-badge { display: inline-block; padding: 2px 8px; border-radius: 8px; font-size: 0.72rem; font-weight: 700; }
    .status-out { background: #5f2121; color: #fca5a5; }
    .status-doubtful { background: #4a3728; color: #fbbf24; }
    .injury-news { color: #9ca3af; font-size: 0.78rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .injury-info { display: flex; flex-direction: column; justify-content: center; flex: 1; }
    .injury-meta { display: flex; align-items: center; gap: 6px; }
    </style>
    """


def render_app_home():
    gw = config.CURRENT_GAMEWEEK

    # Inject all dashboard CSS once at the top
    st.markdown(_dashboard_css(), unsafe_allow_html=True)

    # ── Hero Banner ────────────────────────────────────────────────
    _render_hero_banner(gw)

    # ── Section 2: Fixtures + League snapshots ────────────────────
    col_left, col_right = st.columns(2)
    with col_left:
        _render_fixtures(gw)
    with col_right:
        _render_league_snapshots()

    # ── Section 3: In-form players + Injury watchlist ────────────────
    col_left2, col_right2 = st.columns(2)
    with col_left2:
        _render_top_performers()
    with col_right2:
        _render_injury_watchlist()


def _render_hero_banner(gw):
    """Render a styled hero banner with GW number and live/upcoming badge."""
    live = app_home.hero(gw)["live"]
    if live:
        status_badge = '<span class="hero-badge badge-live">🟢 LIVE</span>'
    else:
        status_badge = '<span class="hero-badge badge-upcoming">📅 Upcoming</span>'

    st.markdown(
        f'<div class="hero-banner">'
        f'<h1>⚽ FPL Manager Dashboard</h1>'
        f'<p class="hero-sub">Your command center for Draft &amp; Classic FPL</p>'
        f'<div class="hero-badges">'
        f'<span class="hero-badge badge-gw">🏟️ Gameweek {gw}</span>'
        f'{status_badge}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def _scorers_text(scorers):
    names = [s["name"] if s["goals"] == 1 else f"{s['name']} ({s['goals']})" for s in scorers]
    return ", ".join(names) if names else "&nbsp;"


def _render_fixtures(gw):
    """Show this GW's Premier League fixtures with status and result indicators."""
    st.markdown(
        '<div class="section-header"><span class="section-icon">📅</span> This Week\'s Fixtures</div>',
        unsafe_allow_html=True,
    )
    try:
        fixtures = app_home.fixtures(gw)
        if not fixtures:
            st.caption("No fixtures found for this gameweek.")
            return

        badge_url = "https://resources.premierleague.com/premierleague/badges/25/t{code}.png"

        cards_html = ""
        for fix in fixtures:
            home, away = fix["home"], fix["away"]
            h_badge = badge_url.format(code=fix["home_code"])
            a_badge = badge_url.format(code=fix["away_code"])
            h_score, a_score = fix["home_score"], fix["away_score"]

            kickoff_str = fix["kickoff"]
            if kickoff_str:
                dt_utc = datetime.fromisoformat(kickoff_str.replace("Z", "+00:00"))
                dt_et = dt_utc.astimezone(TZ_ET)
                kickoff_display = dt_et.strftime("%-m/%-d %-I:%M %p %Z")
            else:
                kickoff_display = ""

            h_scorers_text = _scorers_text(fix["home_scorers"])
            a_scorers_text = _scorers_text(fix["away_scorers"])

            if fix["state"] == "ft":
                score_text = f"{h_score} - {a_score}"
                score_cls = "score-ft"
                card_cls = "fixture-ft"
                status_html = '<span class="fixture-status status-ft">FT</span>'
                if h_score > a_score:
                    home_cls, away_cls = "fixture-win", "fixture-loss"
                elif a_score > h_score:
                    home_cls, away_cls = "fixture-loss", "fixture-win"
                else:
                    home_cls, away_cls = "fixture-draw", "fixture-draw"
            elif fix["state"] == "live":
                score_text = f"{h_score or 0} - {a_score or 0}"
                score_cls = "score-live"
                card_cls = "fixture-live"
                status_html = '<span class="fixture-status status-live">LIVE</span>'
                home_cls = away_cls = "fixture-upcoming"
            else:
                score_text = "vs"
                score_cls = "score-vs"
                card_cls = "fixture-upcoming-card"
                if kickoff_display:
                    status_html = f'<span class="fixture-status status-upcoming">{kickoff_display}</span>'
                else:
                    status_html = '<span class="fixture-status status-upcoming">Upcoming</span>'
                home_cls = away_cls = "fixture-upcoming"

            cards_html += (
                f'<div class="fixture-card {card_cls}">'
                f'<div class="fixture-side fixture-side-home">'
                f'<div class="fixture-team-row">'
                f'<span class="fixture-team {home_cls}">{home}</span>'
                f'<img class="fixture-badge-img" src="{h_badge}" alt="{home}">'
                f'</div>'
                f'<div class="fixture-scorers">{h_scorers_text}</div></div>'
                f'<div class="fixture-center">'
                f'<span class="fixture-score {score_cls}">{score_text}</span>'
                f'{status_html}</div>'
                f'<div class="fixture-side fixture-side-away">'
                f'<div class="fixture-team-row">'
                f'<img class="fixture-badge-img" src="{a_badge}" alt="{away}">'
                f'<span class="fixture-team {away_cls}">{away}</span>'
                f'</div>'
                f'<div class="fixture-scorers">{a_scorers_text}</div></div>'
                f'</div>'
            )
        st.markdown(cards_html, unsafe_allow_html=True)
    except Exception:
        _logger.warning("Could not load fixtures", exc_info=True)
        st.caption("Could not load fixtures.")


_CARD_ICONS = {"draft": "📋", "classic": "🏆", "h2h": "⚔️"}


def _card_html(card):
    """One league card's markup from app_home_service's card."""
    icon = _CARD_ICONS[card["kind"]]
    if card["rows"] is None:
        return _build_league_info_card(icon, card["name"], card["members"], card["subtitle"])
    pts = (lambda v: str(v)) if card["kind"] == "draft" else (lambda v: f"{v:,}")
    rows = [(r["rank"], r["name"], pts(r["points"]), r["record"], r["is_me"]) for r in card["rows"]]
    return _build_league_card_html(card["name"], rows, icon)


def _render_league_snapshots():
    """Show a directory of all configured leagues, grouped by type (Draft,
    Classic, Head-to-Head). Each league shows full standings when available,
    or a basic name + member-count card before the season has standings to show.
    """
    st.markdown(
        '<div class="section-header"><span class="section-icon">🏆</span> My Leagues</div>',
        unsafe_allow_html=True,
    )

    result = app_home.league_cards()
    groups = {"draft": "", "classic": "", "h2h": ""}
    for card in result["cards"]:
        groups[card["kind"]] += _card_html(card)

    if not any(groups.values()):
        if result["configured"]:
            # A league IS configured — it just couldn't be resolved at all right
            # now (e.g. a transient API issue), not that setup is missing.
            st.caption("Your league(s) are configured, but couldn't be loaded right now. Try refreshing.")
        else:
            st.caption("No leagues configured yet.")
            if st.button("🆔 Go to League Setup", key="home_league_setup_link"):
                st.session_state["_pending_nav_section"] = "⚽  FPL App Home"
                st.session_state["_pending_nav_page"] = "🆔  League Setup"
                st.rerun()
        return

    if groups["draft"]:
        st.markdown('<div class="league-category-header">📋 Draft</div>', unsafe_allow_html=True)
        st.markdown(groups["draft"], unsafe_allow_html=True)
    if groups["classic"]:
        st.markdown('<div class="league-category-header">🏆 Classic</div>', unsafe_allow_html=True)
        st.markdown(groups["classic"], unsafe_allow_html=True)
    if groups["h2h"]:
        st.markdown('<div class="league-category-header">⚔️ Head-to-Head</div>', unsafe_allow_html=True)
        st.markdown(groups["h2h"], unsafe_allow_html=True)


def _build_league_card_html(league_name, all_rows, icon):
    """Build HTML for a league snapshot card (the rows to show are chosen by
    app_home_service.display_rows).

    all_rows: list of (rank, team_name, pts_display, record_or_none, is_me)
    """
    rank_icons = {1: "🥇", 2: "🥈", 3: "🥉"}
    keyed = [{"rank": r[0], "is_me": r[4], "row": r} for r in all_rows]
    shown = app_home.display_rows(keyed)

    def _row_html(rank, team_name, pts_display, record, is_me):
        # A single unranked row must not raise and cost the reader every league
        # on the page -- render it without a medal instead.
        rank_icon = rank_icons.get(rank, f"<b>{rank}</b>" if rank is not None else "–")
        is_podium = rank is not None and rank <= 3
        row_class = f"standings-row-{rank}" if is_podium and not is_me else ""
        highlight = "my-team-row" if is_me else ""
        record_part = f'<span class="standings-record">{record}</span>' if record else ""
        return (
            f'<div class="standings-row {row_class} {highlight}">'
            f'<span class="standings-rank">{rank_icon}</span>'
            f'<span class="standings-name">{team_name}</span>'
            f'{record_part}'
            f'<span class="standings-pts">{pts_display}</span>'
            f'</div>'
        )

    rows_html = "".join(_row_html(*k["row"]) for k in shown["rows"])
    if shown["mine"]:
        rows_html += '<div class="league-separator">• • •</div>'
        rows_html += _row_html(*shown["mine"]["row"])

    return (
        f'<div class="league-card">'
        f'<div class="league-card-header">{icon} {league_name}</div>'
        f'{rows_html}'
        f'</div>'
    )


_format_draft_countdown = app_home.draft_countdown
_has_ranked_rows = app_home.has_ranked_rows


def _build_league_info_card(icon, league_name, member_count, subtitle):
    """Fallback card for a league with no standings/results yet (e.g.
    preseason, before any gameweek has been played) — shows the league
    name and member count instead of a ranked table."""
    return (
        f'<div class="league-card">'
        f'<div class="league-card-header">{icon} {league_name}</div>'
        f'<div class="league-card-info">'
        f'<span class="league-card-members">👥 {member_count} teams</span>'
        f'<span class="league-card-subtitle">{subtitle}</span>'
        f'</div>'
        f'</div>'
    )


def _build_draft_snapshot(league_id):
    """HTML for the Draft league's card, or None."""
    card = app_home.draft_card(league_id)
    return _card_html(card) if card else None


def _build_classic_snapshot(league_id, league_name_override=None):
    """(scoring_type, html) for a Classic ('c') or H2H ('h') league, or None."""
    card = app_home.classic_card(league_id, league_name_override)
    if not card:
        return None
    return ("h" if card["kind"] == "h2h" else "c"), _card_html(card)


_POS_CLASS = {"GK": "pos-gk", "DEF": "pos-def", "MID": "pos-mid", "FWD": "pos-fwd"}


def _render_top_performers():
    """Show top 10 players by form with colored badges."""
    st.markdown(
        '<div class="section-header"><span class="section-icon">🔥</span> In-Form Players</div>',
        unsafe_allow_html=True,
    )
    try:
        rows_html = ""
        for i, p in enumerate(app_home.in_form(), 1):
            form = p["form"]
            form_class = "form-hot" if form >= 7.0 else "form-warm" if form >= 5.0 else "form-ok"
            rows_html += (
                f'<div class="performer-row">'
                f'<span class="performer-rank">{i}</span>'
                f'<span class="pos-badge {_POS_CLASS.get(p["position"], "")}">{p["position"]}</span>'
                f'<span class="performer-name">{p["name"]}</span>'
                f'<span class="team-badge">{p["team"]}</span>'
                f'<span class="form-badge {form_class}">{form:.1f}</span>'
                f'<span class="pts-label">{p["points"]} pts</span>'
                f'</div>'
            )
        st.markdown(rows_html, unsafe_allow_html=True)
    except Exception:
        _logger.warning("Could not load top performers", exc_info=True)
        st.caption("Could not load top performers.")


def _render_injury_watchlist():
    """Show players flagged as Out or Doubtful with status badges."""
    st.markdown(
        '<div class="section-header"><span class="section-icon">🏥</span> Injury Watchlist</div>',
        unsafe_allow_html=True,
    )
    try:
        flagged = app_home.injuries()
        if not flagged:
            st.caption("No flagged players — all clear! ✅")
            return

        rows_html = ""
        for p in flagged:
            if p["status"] == "out":
                status_text, badge_cls, row_cls = "OUT", "status-out", "injury-out"
            else:
                status_text, badge_cls, row_cls = "DOUBT", "status-doubtful", "injury-doubtful"
            rows_html += (
                f'<div class="injury-row {row_cls}">'
                f'<span class="pos-badge {_POS_CLASS.get(p["position"], "")}" style="margin-right:10px">{p["position"]}</span>'
                f'<div class="injury-info">'
                f'<div class="injury-meta">'
                f'<span class="injury-name">{p["name"]}</span>'
                f'<span class="team-badge">{p["team"]}</span>'
                f'<span class="status-badge {badge_cls}">{status_text}</span>'
                f'</div>'
                f'<div class="injury-news">{p["news"]}</div>'
                f'</div></div>'
            )
        st.markdown(rows_html, unsafe_allow_html=True)
    except Exception:
        _logger.warning("Could not load injury watchlist", exc_info=True)
        st.caption("Could not load injury watchlist.")

# ------------------------------------------------------------
# Page routing tables (label → function)
# ------------------------------------------------------------
FPL_PAGES = {
    "🏠  Home": render_app_home,
    "📋  Gameweek Review": show_gw_review_page,
    "📅  Gameweek Fixtures": show_club_fixtures_section,
    "📋  Projected Lineups": show_projected_lineups,
    "📊  Projections Hub": show_player_projections_page,
    "📈  Player Statistics": show_player_stats_page,
    "💰  Price Changes": show_price_changes_page,
    "🚦  Availability": show_availability_page,
    "⚙️  Alert Settings": show_settings_page,
    "🆔  League Setup": show_league_setup_page,
}

DRAFT_PAGES = {
    "🏠  Home": show_home_page,
    "📅  Fixture Projections": show_fixtures_page,
    "🔄  Waiver Wire": show_waiver_wire_page,
    "🔀  Trade Analyzer": show_trade_analyzer_page,
    "👥  Team Analysis": show_team_stats_page,
    "🏆  League Analysis": show_draft_league_analysis_page,
    "📝  Draft Helper": show_draft_helper_page,
    "🎬  Season Wrapped": show_wrapped_page,
    "💰  Commish Mode": show_commish_mode_page,
}

CLASSIC_PAGES = {
    "🏠  Home": show_classic_home_page,
    "📅  Fixture Projections": show_classic_fixture_projections_page,
    "🔄  Transfer Suggestions": show_classic_transfers_page,
    "⚡  Free Hit Optimizer": show_free_hit_page,
    "🃏  Wildcard Optimizer": show_wildcard_page,
    "🎯  Chip Strategy": show_chip_strategy_page,
    "🆕  Initial Squad Optimizer": show_initial_squad_optimizer_page,
    "👥  Team Analysis": show_classic_team_analysis_page,
    "🏆  League Analysis": show_classic_league_analysis_page,
}

SECTIONS = {
    "⚽  FPL App Home": FPL_PAGES,
    "📋  Draft": DRAFT_PAGES,
    "🏆  Classic": CLASSIC_PAGES,
}

#: Where each legacy page lives in the new app. Every page is ported, so
#: this is the whole table; tests/test_new_app_routes.py checks it against
#: web/src/lib/pages.ts so a rename cannot leave a dead link.
NEW_APP_URL = os.getenv("FPL_NEW_APP_URL", "http://localhost:5180")
NEW_APP_ROUTES = {
    "⚽  FPL App Home": {
        "🏠  Home": "/fpl", "📋  Gameweek Review": "/fpl/review", "📅  Gameweek Fixtures": "/fpl/fixtures",
        "📋  Projected Lineups": "/fpl/lineups", "📊  Projections Hub": "/projections",
        "📈  Player Statistics": "/fpl/player-stats", "💰  Price Changes": "/fpl/prices",
        "🚦  Availability": "/fpl/availability", "⚙️  Alert Settings": "/fpl/alerts", "🆔  League Setup": "/fpl/setup",
    },
    "📋  Draft": {
        "🏠  Home": "/draft", "📅  Fixture Projections": "/draft/fixtures", "🔄  Waiver Wire": "/draft/waivers",
        "🔀  Trade Analyzer": "/draft/trades", "👥  Team Analysis": "/draft/team", "🏆  League Analysis": "/draft/league",
        "📝  Draft Helper": "/draft/helper", "🎬  Season Wrapped": "/draft/wrapped", "💰  Commish Mode": "/draft/commish",
    },
    "🏆  Classic": {
        "🏠  Home": "/classic", "📅  Fixture Projections": "/classic/fixtures",
        "🔄  Transfer Suggestions": "/classic/transfers", "⚡  Free Hit Optimizer": "/classic/free-hit",
        "🃏  Wildcard Optimizer": "/classic/wildcard", "🎯  Chip Strategy": "/classic/chips",
        "🆕  Initial Squad Optimizer": "/classic/initial-squad", "👥  Team Analysis": "/classic/team",
        "🏆  League Analysis": "/classic/league",
    },
}


def _render_new_app_notice(section: str, page: str) -> None:
    """Tell the reader this is the legacy app, and link this page's twin."""
    path = NEW_APP_ROUTES.get(section, {}).get(page, "/")
    st.sidebar.info(
        f"This is the **legacy** app, kept for a few gameweeks while the new one "
        f"settles in. [Open this page in the new app ↗]({NEW_APP_URL}{path})"
    )


# ------------------------------------------------------------
# Startup Preload - warm caches for faster page navigation
# ------------------------------------------------------------
#: How deep to warm transfer news at startup. Matches the Draft Helper's
#: default scan depth so opening that page usually finds the work already done.
TRANSFER_NEWS_PREFETCH_DEPTH = 150


@st.cache_resource(show_spinner="Loading app data...")
def preload_app_data():
    """
    Preload commonly used data at app startup.

    Uses @st.cache_resource so this runs once per session and persists
    across page navigations. Individual functions use @st.cache_data
    which will be warm after this initial load.
    """
    data = {}

    # Best-effort: archive locked league IDs once the PL season has concluded,
    # so they survive next season's rollover (see league_config.py). Runs once
    # per session via @st.cache_resource.
    try:
        from scripts.common.league_config import auto_archive_completed_season
        if auto_archive_completed_season():
            config.refresh_league_settings()
    except Exception:
        pass

    # Core player data (used by almost every page)
    data['fpl_players'] = get_fpl_player_mapping()
    data['bootstrap_static'] = get_classic_bootstrap_static()

    # Draft league data (if configured)
    draft_league_id = getattr(config, 'FPL_DRAFT_LEAGUE_ID', None)
    if draft_league_id:
        data['league_entries'] = get_league_entries(draft_league_id)
        data['league_ownership'] = get_league_player_ownership(draft_league_id)

    # Rotowire projections (expensive scrape, used by multiple pages)
    try:
        rotowire_url = config.ROTOWIRE_URL
        if rotowire_url:
            data['rotowire_projections'] = get_rotowire_player_projections(rotowire_url)
    except Exception:
        pass  # Rotowire URL discovery may fail, that's ok

    # Warm the transfer-news cache in the background. One request per player
    # makes this the slowest thing the Draft Helper does, and it depends on
    # nothing the user does — so start it at launch and let it finish while they
    # navigate, rather than making them wait on a button. Daemon thread, writes
    # only to the SQLite cache, and any failure is silent by design.
    # Gated on a configured Draft league: resolving the board costs a ~1.3s
    # season-rankings scrape, and only the Draft Helper consumes this. A
    # Classic-only user should not pay for it at launch.
    try:
        from scripts.common.scraping import start_transfer_news_prefetch
        from scripts.common.utils import get_rotowire_season_rankings

        season_url = getattr(config, 'ROTOWIRE_SEASON_RANKINGS_URL', None)
        if season_url and draft_league_id:
            board = get_rotowire_season_rankings(season_url, limit=400)
            if board is not None and not board.empty:
                top = board.head(TRANSFER_NEWS_PREFETCH_DEPTH)
                start_transfer_news_prefetch(
                    [(str(r['Player']), str(r['Team'])) for _, r in top.iterrows()],
                    label='startup',
                )
    except Exception:
        pass  # Prefetch is an optimisation; never let it break startup

    return data

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    # Preload data at startup for faster page navigation
    preload_app_data()

    # Sidebar: logo + title at the top
    logo_path = "static/fpl_logo1.jpeg"
    if os.path.exists(logo_path):
        st.sidebar.image(logo_path, use_column_width=True)
    st.sidebar.title("FPL Manager")
    apply_custom_styles()

    st.sidebar.divider()

    # A pending nav request (e.g. a "Go to League Setup" quick-link button
    # elsewhere) is applied here, before the radios are instantiated. This
    # must pre-seed the widgets' own session_state keys (legal before
    # creation) rather than trying to override them afterward — Streamlit
    # forbids mutating a widget's session_state once it's been instantiated
    # in the same run, and passing index= alone wouldn't override a key's
    # already-persisted value from a prior run anyway.
    pending_section = st.session_state.pop("_pending_nav_section", None)
    pending_page = st.session_state.pop("_pending_nav_page", None)
    if pending_section and pending_section in SECTIONS:
        st.session_state["nav_section"] = pending_section
    if pending_page:
        st.session_state["nav_page"] = pending_page

    # Section selector
    section = st.sidebar.radio(
        "Section",
        list(SECTIONS.keys()),
        label_visibility="collapsed",
        key="nav_section",
    )

    st.sidebar.divider()

    # Page selector for the active section
    pages = SECTIONS[section]
    page = st.sidebar.radio(
        "Page",
        list(pages.keys()),
        label_visibility="collapsed",
        key="nav_page",
    )
    st.sidebar.divider()
    _render_new_app_notice(section, page)

    # Route to the selected page. The boundary keeps one page's failure from
    # replacing the whole app with a raw traceback, and makes sure the error is
    # both visible to the reader and logged with a stack trace.
    with page_error_boundary(page.strip()):
        pages[page]()


if __name__ == "__main__":
    main()
