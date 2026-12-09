"""
FPL Draft Season Wrapped — end-of-season summary page.

Structured as a 7-part narrative:
  1. Season Overview  (hero + journey chart + rank chart + stat cards)
  2. Your Squad       (Captain's Armband MVP + Season Best XI)
  3. Your Decisions   (formation stats + lineup management)
  4. Transfer Window  (best/worst moves + league-wide transfer leaders)
  5. Draft Retrospective (pick grades, steals/busts, retention)
  6. Looking Back     (cross-season Draft history if configured)
  7. League Awards    (5 superlatives across all teams)
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

import config
from scripts.common import charts
from scripts.common.bench_analysis import (
    compute_draft_bench_data,
    compute_draft_league_bench_data,
    render_bench_analysis,
)
from scripts.common.display_names import display_of
from scripts.common.fpl_classic_api import get_classic_bootstrap_static
from scripts.common.fpl_draft_api import (
    _get_draft_entry_full_picks_for_gw,
    _get_draft_gw_live_points,
    get_current_gameweek,
    get_draft_league_details,
    get_draft_team_players_with_points,
    get_fpl_player_mapping,
    get_league_teams,
    get_team_composition_for_gameweek,
    get_team_id_by_name,
    get_waiver_transactions_up_to_gameweek,
    is_season_complete,
    pull_fpl_player_stats,
)
from scripts.common.luck_analysis import (
    calculate_all_play_standings,
    extract_draft_gw_scores,
)
from scripts.common.league_config import load_settings
from scripts.common.player_matching import canonical_normalize
from scripts.common.team_analysis_helpers import (
    get_team_mvp,
    render_season_best_11,
    render_team_mvp,
)
from scripts.draft.home import build_draft_history_df, season_label_from_league_data
from scripts.common.wrapped_archive import (
    list_archived_team_wrapped_seasons,
    list_archived_teams_for_season,
    load_archived_team_season,
    save_archived_team_season,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_PURPLE = "#7B2FBE"
_PURPLE_FADED = "rgba(103,58,183,0.4)"
_GOLD = "#FFD700"
_RED = "#FF4B4B"
_GREEN = "#00ff87"

# One of nine page-local copies of this dict, in five variants. This one was
# byte-identical to League Wrapped's, so the alias is a provable no-op --
# scripts/common/charts.py carries the rationale and the two that diverged.
_DARK_CHART_LAYOUT = charts.DARK_LAYOUT_BARE

# The compute half lives in wrapped_service (shared with the API).
from scripts.draft import wrapped_service  # noqa: E402
from scripts.draft.wrapped_service import (  # noqa: E402,F401
    _compute_draft_analysis, _compute_formation_stats, _compute_league_superlatives,
    _compute_mvp_summary, _compute_transfer_stats, _load_draft_season_history, _team_history_to_list,
)

def _chart_title(text: str) -> dict:
    return dict(text=text, font=dict(size=20, color="#ffffff"), x=0.5, xanchor="center")


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _stat_card(label: str, value: str, accent: str = _PURPLE, sub: str = "") -> str:
    # Always render sub line (invisible placeholder when empty) so all cards share the same height.
    sub_content = sub if sub else "&nbsp;"
    sub_color = "#888" if sub else "transparent"
    return (
        f'<div style="border:1px solid #333;border-radius:10px;padding:14px 16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;color:#e0e0e0;">'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
        f'<div style="color:{accent};font-size:22px;font-weight:700;">{value}</div>'
        f'<div style="color:{sub_color};font-size:11px;margin-top:4px;">{sub_content}</div>'
        f'</div>'
    )


def _award_card(icon: str, title: str, team: str, detail: str, accent: str = _PURPLE) -> str:
    return (
        f'<div style="border:1px solid {accent};border-radius:10px;padding:16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;color:#e0e0e0;height:100%;">'
        f'<div style="font-size:2em;margin-bottom:8px;">{icon}</div>'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:6px;">{title}</div>'
        f'<div style="color:{accent};font-size:16px;font-weight:700;margin-bottom:4px;">{team}</div>'
        f'<div style="color:#888;font-size:12px;">{detail}</div>'
        f'</div>'
    )


def _render_mvp_summary(mvp: Optional[Dict]) -> None:
    """Render Captain's Armband MVP card from a resolved summary dict —
    shared by the live path (via _compute_mvp_summary) and the archived
    path (reading the same shape straight from storage)."""
    if not mvp:
        st.info("No MVP data available.")
        return

    pos = mvp.get("position", "")

    def _stat(val, label, color):
        return (
            f'<div style="text-align:center;padding:8px 10px;">'
            f'<div style="color:{color};font-size:1.5em;font-weight:bold;">{val}</div>'
            f'<div style="color:#888;font-size:0.8em;">{label}</div></div>'
        )

    stats = (
        _stat(mvp.get("starts", 0), "Starts*", "#9b59b6")
        + _stat(mvp.get("goals", 0), "Goals", "#e74c3c")
        + _stat(mvp.get("assists", 0), "Assists", "#3498db")
        + _stat(mvp.get("clean_sheets", 0), "Clean Sheets", "#2ecc71")
        + _stat(mvp.get("bonus", 0), "Bonus Pts", "#f39c12")
    )
    if pos == "G":
        stats += _stat(mvp.get("saves", 0), "Saves", "#1abc9c")

    html = (
        f'<div style="border:2px solid #ffd700;border-radius:12px;padding:20px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;">'
        f'<div style="font-size:2em;margin-bottom:6px;">👑</div>'
        f'<div style="color:#ffd700;font-size:1.4em;font-weight:bold;">{mvp["player"]}</div>'
        f'<div style="color:#aaa;font-size:0.95em;margin-bottom:14px;">{mvp["team"]} • {pos}</div>'
        f'<div style="display:flex;justify-content:space-around;flex-wrap:wrap;">{stats}</div>'
        f'<div style="color:#4ecca3;font-size:1.6em;font-weight:bold;margin-top:12px;">'
        f'{mvp["total_points"]} pts</div>'
        f'<div style="color:#666;font-size:0.75em;margin-top:6px;font-style:italic;">'
        f'*Starts = games with 60+ minutes</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def _section_header(icon: str, title: str, subtitle: str = ""):
    sub_html = f'<p style="color:#9ca3af;margin-top:4px;font-size:14px;">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<h2 style="color:{_PURPLE};border-bottom:2px solid {_PURPLE};padding-bottom:8px;">'
        f'{icon} {title}</h2>{sub_html}',
        unsafe_allow_html=True,
    )


def _inject_print_styles():
    """Inject CSS that makes window.print() produce a clean dark-themed PDF."""
    st.markdown(
        """
<style>
@media print {
    /* Hide Streamlit chrome */
    [data-testid="stSidebar"],
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stBottom"],
    [data-testid="stMainMenu"],
    .stDeployButton,
    footer,
    .no-print {
        display: none !important;
    }
    /* Preserve dark background colors exactly */
    * {
        -webkit-print-color-adjust: exact !important;
        print-color-adjust: exact !important;
        color-adjust: exact !important;
    }
    /* A4 page with comfortable margins */
    @page { size: A4; margin: 1.5cm 1cm; }
    /* Remove Streamlit container padding */
    [data-testid="stMainBlockContainer"],
    [data-testid="block-container"] {
        padding: 0 !important;
        max-width: 100% !important;
    }
    /* Page break after each section divider */
    hr { page-break-after: always; border: none; }
}
</style>
""",
        unsafe_allow_html=True,
    )


def _render_export_button():
    """Render a 'Save as PDF' button that triggers the browser print dialog."""
    st.markdown(
        """
<div class="no-print" style="display:flex;justify-content:flex-end;margin-bottom:8px;">
  <a href="javascript:window.print()"
     style="display:inline-block;padding:8px 18px;
            background:linear-gradient(135deg,#7B2FBE,#9d4de0);
            color:#ffffff;font-size:14px;font-weight:600;
            border-radius:8px;text-decoration:none;
            border:1px solid #9d4de0;cursor:pointer;">
    📄 Save as PDF
  </a>
</div>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data: Formation stats
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Data: Transfer stats
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Data: Draft analysis
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Data: Draft season history
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Data: League superlatives
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Render: sections shared between the live and archived-season paths
#
# Each takes only already-computed data (no API calls) so the exact same
# function renders both the live view and an archived snapshot loaded from
# scripts/common/wrapped_archive.py — see show_season_wrapped_page().
# ---------------------------------------------------------------------------

def _render_formation_stats(formation_counts: Dict[str, int], max_gw: int) -> None:
    if not formation_counts:
        st.info("Formation data not available.")
        return

    top_formation = next(iter(formation_counts))
    top_count = formation_counts[top_formation]

    num_rows = len(formation_counts)
    row_h = 44  # approx px per data row
    card_h = max(180, num_rows * row_h + 56)  # header row + padding
    col_feat, col_tbl = st.columns([2, 3])
    with col_feat:
        top_html = (
            f'<div style="border:2px solid {_PURPLE};border-radius:12px;padding:32px 24px;'
            f'background:linear-gradient(135deg,#1a1a2e 0%,#2d1b69 100%);text-align:center;'
            f'min-height:{card_h}px;display:flex;flex-direction:column;justify-content:center;">'
            f'<div style="color:#e0e0e0;font-size:12px;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">Most Used Formation</div>'
            f'<div style="color:#c87bff;font-size:3.2em;font-weight:800;margin:12px 0;letter-spacing:4px;">{top_formation}</div>'
            f'<div style="color:#ffffff;font-size:15px;font-weight:600;">{top_count} GWs</div>'
            f'<div style="color:#e0e0e0;font-size:12px;margin-top:4px;">out of {max_gw} played</div>'
            f'</div>'
        )
        st.markdown(top_html, unsafe_allow_html=True)
    with col_tbl:
        rows_html = ""
        for k, v in formation_counts.items():
            pct = v / max_gw * 100
            bar_w = int(pct)
            is_top = k == top_formation
            row_bg = "rgba(123,47,190,0.25)" if is_top else "#1e1e35"
            badge_color = _PURPLE if is_top else "#4a4a6a"
            rows_html += (
                f'<tr style="border-bottom:1px solid #2a2a4a;background:{row_bg};">'
                f'<td style="padding:11px 14px;color:#ffffff;'
                f'font-weight:{"700" if is_top else "500"};font-size:17px;">{k}</td>'
                f'<td style="padding:11px 14px;color:#ffffff;text-align:center;font-size:14px;">{v}</td>'
                f'<td style="padding:11px 14px;">'
                f'<div style="display:flex;align-items:center;gap:8px;">'
                f'<div style="background:{badge_color};border-radius:4px;height:8px;width:{bar_w}%;min-width:4px;"></div>'
                f'<span style="color:#e0e0e0;font-size:13px;white-space:nowrap;">{pct:.0f}%</span>'
                f'</div></td></tr>'
            )
        tbl_html = (
            f'<div style="border:1px solid #2a2a4a;border-radius:10px;overflow:hidden;background:#1a1a2e;">'
            f'<table style="width:100%;border-collapse:collapse;background:#1a1a2e;">'
            f'<thead><tr style="background:rgba(123,47,190,0.4);">'
            f'<th style="padding:12px 14px;color:#ffffff;text-align:left;font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.5px;">Formation</th>'
            f'<th style="padding:12px 14px;color:#ffffff;text-align:center;font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.5px;">GWs</th>'
            f'<th style="padding:12px 14px;color:#ffffff;text-align:left;font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.5px;">Share</th>'
            f'</tr></thead><tbody>{rows_html}</tbody></table></div>'
        )
        st.markdown(tbl_html, unsafe_allow_html=True)


def _render_transfer_window_section(
    transfers: List[Dict], most_in: Dict[str, int], most_out: Dict[str, int]
) -> None:
    if transfers:
        best_tx = max(transfers, key=lambda x: x["net"])
        worst_out_5gw = max(transfers, key=lambda x: x["pts_out_5gw"])

        col_b, col_w = st.columns(2)
        with col_b:
            st.markdown(
                _stat_card(
                    "Best Transfer In",
                    best_tx["player_in"],
                    _GREEN,
                    f"+{best_tx['pts_in']} pts rest of season (net {best_tx['net']:+d})",
                ),
                unsafe_allow_html=True,
            )
        with col_w:
            st.markdown(
                _stat_card(
                    "Worst Transfer Out (5-GW)",
                    worst_out_5gw["player_out"],
                    _RED,
                    f"{worst_out_5gw['pts_out_5gw']} pts in 5 GWs after you dropped them",
                ),
                unsafe_allow_html=True,
            )

        st.markdown(
            '<p style="color:#9ca3af;font-size:12px;font-style:italic;margin-top:8px;">'
            "Best In = highest net (Pts In minus Pts Out, rest of season). "
            "Worst Out = most pts scored in the 5 GWs immediately after being dropped "
            "— capped at 5 GWs to make early-season drops comparable to late-season ones.</p>",
            unsafe_allow_html=True,
        )

        # Full transfer table
        with st.expander("All Transfers This Season", expanded=False):
            df_tx = pd.DataFrame(transfers)[
                ["gw", "player_in", "player_out", "pts_in_5gw", "pts_out_5gw", "net_5gw", "pts_in", "pts_out", "net"]
            ].rename(columns={
                "gw": "GW", "player_in": "Player In", "player_out": "Player Out",
                "pts_in_5gw": "In (5 GW)", "pts_out_5gw": "Out (5 GW)", "net_5gw": "Net (5 GW)",
                "pts_in": "In (Season)", "pts_out": "Out (Season)", "net": "Net (Season)",
            })
            st.dataframe(df_tx, hide_index=True, use_container_width=True,
                         height=38 + len(df_tx) * 35)
    else:
        st.info("No transfers made this season.")

    # League-wide most transferred
    if most_in or most_out:
        col_mi, col_mo = st.columns(2)
        with col_mi:
            st.markdown("##### 📈 Most Transferred In (League)")
            top_in = sorted(most_in.items(), key=lambda x: -x[1])[:5]
            if top_in:
                rows_in = "".join(
                    f'<tr style="border-bottom:1px solid #2a2a4a;background:#1e1e35;">'
                    f'<td style="padding:10px 14px;color:#ffffff;font-size:14px;">{i+1}. {name}</td>'
                    f'<td style="padding:10px 14px;text-align:right;">'
                    f'<span style="background:{_GREEN};color:#000;border-radius:12px;padding:3px 12px;font-size:13px;font-weight:700;">{cnt}</span>'
                    f'</td></tr>'
                    for i, (name, cnt) in enumerate(top_in)
                )
                st.markdown(
                    f'<div style="border:1px solid #2a2a4a;border-radius:10px;overflow:hidden;background:#1a1a2e;">'
                    f'<table style="width:100%;border-collapse:collapse;background:#1a1a2e;">'
                    f'<thead><tr style="background:rgba(0,255,135,0.2);">'
                    f'<th style="padding:10px 14px;color:#ffffff;text-align:left;font-size:13px;font-weight:700;text-transform:uppercase;">Player</th>'
                    f'<th style="padding:10px 14px;color:#ffffff;text-align:right;font-size:13px;font-weight:700;text-transform:uppercase;">Times In</th>'
                    f'</tr></thead><tbody>{rows_in}</tbody></table></div>',
                    unsafe_allow_html=True,
                )
        with col_mo:
            st.markdown("##### 📉 Most Transferred Out (League)")
            top_out = sorted(most_out.items(), key=lambda x: -x[1])[:5]
            if top_out:
                rows_out = "".join(
                    f'<tr style="border-bottom:1px solid #2a2a4a;background:#1e1e35;">'
                    f'<td style="padding:10px 14px;color:#ffffff;font-size:14px;">{i+1}. {name}</td>'
                    f'<td style="padding:10px 14px;text-align:right;">'
                    f'<span style="background:{_RED};color:#fff;border-radius:12px;padding:3px 12px;font-size:13px;font-weight:700;">{cnt}</span>'
                    f'</td></tr>'
                    for i, (name, cnt) in enumerate(top_out)
                )
                st.markdown(
                    f'<div style="border:1px solid #2a2a4a;border-radius:10px;overflow:hidden;background:#1a1a2e;">'
                    f'<table style="width:100%;border-collapse:collapse;background:#1a1a2e;">'
                    f'<thead><tr style="background:rgba(255,75,75,0.2);">'
                    f'<th style="padding:10px 14px;color:#ffffff;text-align:left;font-size:13px;font-weight:700;text-transform:uppercase;">Player</th>'
                    f'<th style="padding:10px 14px;color:#ffffff;text-align:right;font-size:13px;font-weight:700;text-transform:uppercase;">Times Out</th>'
                    f'</tr></thead><tbody>{rows_out}</tbody></table></div>',
                    unsafe_allow_html=True,
                )


def _render_draft_retrospective(draft_data: Optional[Dict]) -> None:
    if not draft_data or not draft_data.get("my_picks"):
        st.info("Draft analysis data not available.")
        return

    picks = draft_data["my_picks"]
    retention = draft_data["retention_count"]
    total_orig = draft_data["retention_total"]

    avg_delta = sum(p["delta"] for p in picks) / len(picks)
    steals = sorted([p for p in picks if "Steal" in p["grade"] or "Value" in p["grade"]],
                    key=lambda x: -x["delta"])[:3]
    busts = sorted([p for p in picks if "Bust" in p["grade"] or "Miss" in p["grade"]],
                   key=lambda x: x["delta"])[:3]

    col_r, col_d = st.columns(2)
    with col_r:
        st.markdown(
            _stat_card("Retention Rate", f"{retention}/{total_orig}", _PURPLE,
                       "Original draft picks still on roster"),
            unsafe_allow_html=True,
        )
    with col_d:
        sign = "+" if avg_delta >= 0 else ""
        color = _GREEN if avg_delta >= 0 else _RED
        st.markdown(
            _stat_card("Avg Pick Delta", f"{sign}{avg_delta:.1f} pts", color,
                       "vs. league avg for that draft round"),
            unsafe_allow_html=True,
        )

    st.markdown("")
    if steals:
        st.markdown("##### 🔥 Your Steals")
        steal_cols = st.columns(min(3, len(steals)))
        for i, p in enumerate(steals):
            with steal_cols[i]:
                st.markdown(
                    _stat_card(f"Rd {p['round']} Pick {p['pick']}", p["player"],
                               _GREEN, f"{p['pts']} pts (+{p['delta']:.0f} vs avg)"),
                    unsafe_allow_html=True,
                )
    if busts:
        st.markdown("##### 💀 Your Busts")
        bust_cols = st.columns(min(3, len(busts)))
        for i, p in enumerate(busts):
            with bust_cols[i]:
                st.markdown(
                    _stat_card(f"Rd {p['round']} Pick {p['pick']}", p["player"],
                               _RED, f"{p['pts']} pts ({p['delta']:.0f} vs avg)"),
                    unsafe_allow_html=True,
                )

    with st.expander("Full Draft Board", expanded=False):
        df_picks = pd.DataFrame(picks)[
            ["round", "pick", "overall_pick", "player", "pts", "avg_round_pts", "delta", "grade"]
        ].rename(columns={
            "round": "Round", "pick": "Pick in Round", "overall_pick": "Overall Pick",
            "player": "Player", "pts": "Season Pts", "avg_round_pts": "Avg for Round",
            "delta": "Delta", "grade": "Grade",
        })
        st.dataframe(df_picks, hide_index=True, use_container_width=True,
                     height=38 + len(df_picks) * 35)


def _render_team_league_awards(superlatives: Optional[Dict]) -> None:
    if not superlatives:
        st.info("League superlatives could not be computed.")
        return

    col1, col2, col3 = st.columns(3)
    col4, col5 = st.columns(2)

    with col1:
        st.markdown(
            _award_card("🔁", "Most Active Manager",
                        superlatives["most_active"]["team"],
                        f"{superlatives['most_active']['value']} transfers", _PURPLE),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            _award_card("🎯", "Best Lineup Manager",
                        superlatives["best_mgr"]["team"],
                        superlatives["best_mgr"]["value"], _GREEN),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            _award_card("🧠", "Best Drafter",
                        superlatives["best_drafter"]["team"],
                        superlatives["best_drafter"]["value"], _GOLD),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            _award_card("🍀", "Luckiest Manager",
                        superlatives["luckiest"]["team"],
                        superlatives["luckiest"]["value"], "#4ade80"),
            unsafe_allow_html=True,
        )
    with col5:
        st.markdown(
            _award_card("😢", "Most Unlucky Manager",
                        superlatives["unluckiest"]["team"],
                        superlatives["unluckiest"]["value"], _RED),
            unsafe_allow_html=True,
        )


def _render_season_overview(season_label: str, overview: Dict) -> None:
    """Hero banner + Season Journey/League Position charts + stat cards —
    shared by the live path and the archived path, both of which pass the
    exact same overview dict shape (built by _build_overview_dict live, or
    loaded straight from the archive)."""
    team = overview.get("team", "?")
    num_teams = overview.get("num_teams", 0)
    final_rank = overview.get("final_rank", "?")
    total_pts = overview.get("total_pts", 0)
    avg_pts = overview.get("avg_pts", 0)
    wdl = overview.get("wdl", "?")
    seasons_played = overview.get("seasons_played", 1)

    hero_html = (
        f'<div style="background:linear-gradient(135deg,#1a1a2e 0%,#2d1b69 50%,#16213e 100%);'
        f'border:2px solid {_PURPLE};border-radius:14px;padding:30px;text-align:center;color:#e0e0e0;margin-bottom:20px;">'
        f'<div style="font-size:2.5em;font-weight:800;color:#ffffff;margin-bottom:6px;">{team}</div>'
        f'<div style="color:#9ca3af;font-size:14px;letter-spacing:1px;text-transform:uppercase;margin-bottom:20px;">'
        f'{season_label} FPL Draft Season</div>'
        f'<div style="display:flex;justify-content:center;gap:40px;flex-wrap:wrap;">'
        f'<div><div style="color:{_GOLD};font-size:2em;font-weight:700;">{final_rank}<span style="color:#888;font-size:0.6em;">/{num_teams}</span></div>'
        f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;">Final Rank</div></div>'
        f'<div><div style="color:{_GREEN};font-size:2em;font-weight:700;">{total_pts:,}</div>'
        f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;">Total Points</div></div>'
        f'<div><div style="color:{_PURPLE};font-size:2em;font-weight:700;">{avg_pts}</div>'
        f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;">Avg Pts/GW</div></div>'
        f'<div><div style="color:#04f5ff;font-size:2em;font-weight:700;">{seasons_played}</div>'
        f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;">Draft Seasons</div></div>'
        f'<div><div style="color:#e0e0e0;font-size:1.6em;font-weight:600;">{wdl}</div>'
        f'<div style="color:#9ca3af;font-size:12px;text-transform:uppercase;">Record</div></div>'
        f'</div></div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    team_history = overview.get("team_history") or []
    if team_history:
        gws = [h["gw"] for h in team_history]
        pts_list = [h["gw_points"] for h in team_history]
        avg_gw = sum(pts_list) / len(pts_list) if pts_list else 0
        best_gw_idx = pts_list.index(max(pts_list))
        worst_gw_idx = pts_list.index(min(pts_list))

        bar_colors = []
        for i, pt in enumerate(pts_list):
            if i == best_gw_idx:
                bar_colors.append(_GOLD)
            elif i == worst_gw_idx:
                bar_colors.append(_RED)
            elif pt < avg_gw:
                bar_colors.append(_PURPLE_FADED)
            else:
                bar_colors.append(_PURPLE)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=gws,
            y=pts_list,
            marker_color=bar_colors,
            hovertemplate="GW %{x}: %{y} pts<extra></extra>",
        ))
        fig.add_hline(
            y=avg_gw,
            line_dash="dash",
            line_color="rgba(255,255,255,0.6)",
            annotation_text=f"Avg: {avg_gw:.1f}",
            annotation_position="right",
            annotation_font_color="#ffffff",
        )
        fig.update_layout(
            **_DARK_CHART_LAYOUT,
            title=_chart_title("Your Season Journey"),
            height=350,
            margin=dict(t=50, b=40, l=50, r=60),
            showlegend=False,
        )
        fig.update_xaxes(title="Gameweek", dtick=2)
        fig.update_yaxes(title="Points")
        st.plotly_chart(fig, use_container_width=True, theme=None)

        # League position chart — color-coded by rank (gold=1st, pink=high, purple=low)
        rank_list = [h["league_position"] for h in team_history]
        worst_rank_val = max(rank_list) if rank_list else num_teams
        best_rank_val = min(rank_list) if rank_list else 1

        def _rank_color(r):
            if r == 1:
                return _GOLD
            # Interpolate: rank=2 → bright pink, rank=worst → faded purple
            span = max(worst_rank_val - 2, 1)
            t = min(max((r - 2) / span, 0), 1)  # 0 at rank 2, 1 at worst rank
            # pink (#FF69B4) → purple (#7B2FBE)
            pr = int(255 + t * (123 - 255))
            pg = int(105 + t * (47 - 105))
            pb = int(180 + t * (190 - 180))
            return f"rgb({pr},{pg},{pb})"

        marker_colors = [_rank_color(r) for r in rank_list]
        marker_sizes = [12 if r == 1 else 7 for r in rank_list]
        marker_symbols = ["star" if r == 1 else "circle" for r in rank_list]

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=gws,
            y=rank_list,
            mode="lines+markers",
            line=dict(color="rgba(123,47,190,0.5)", width=2),
            marker=dict(size=marker_sizes, color=marker_colors, symbol=marker_symbols,
                        line=dict(width=1, color="rgba(255,255,255,0.3)")),
            hovertemplate="GW %{x}: Rank #%{y}<extra></extra>",
        ))
        fig2.update_layout(
            **_DARK_CHART_LAYOUT,
            title=_chart_title("Your League Position Over the Season"),
            height=300,
            margin=dict(t=50, b=40, l=50, r=30),
            showlegend=False,
        )
        fig2.update_xaxes(title="Gameweek", dtick=2)
        fig2.update_yaxes(title="League Position", autorange="reversed", dtick=1)
        st.plotly_chart(fig2, use_container_width=True, theme=None)
        # Legend explaining the colour coding
        has_first = any(r == 1 for r in rank_list)
        legend_parts = [
            f'<span style="color:{_GOLD};font-weight:700;">★</span> <span style="color:#ccc;">1st place</span>',
            f'<span style="color:#FF69B4;font-weight:700;">●</span> <span style="color:#ccc;">Top half</span>',
            f'<span style="color:{_PURPLE};font-weight:700;">●</span> <span style="color:#ccc;">Bottom half</span>',
        ] if has_first else [
            f'<span style="color:#FF69B4;font-weight:700;">●</span> <span style="color:#ccc;">Top half</span>',
            f'<span style="color:{_PURPLE};font-weight:700;">●</span> <span style="color:#ccc;">Bottom half</span>',
        ]
        st.markdown(
            '<div style="font-size:12px;text-align:center;margin-top:-8px;margin-bottom:8px;">'
            + " &nbsp;·&nbsp; ".join(legend_parts) + "</div>",
            unsafe_allow_html=True,
        )

    best_gw = overview.get("best_gw")
    worst_gw = overview.get("worst_gw")
    best_rank = overview.get("best_rank", 0)
    worst_rank = overview.get("worst_rank", 0)
    total_transfers = overview.get("total_transfers", 0)
    perfect_gws = overview.get("perfect_gws", 0)
    pts_lost_total = overview.get("pts_lost_total", 0)
    worst_lineup_gw = overview.get("worst_lineup_gw")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        label = f"GW{best_gw['gw']}: {best_gw['points']} pts" if best_gw else "—"
        st.markdown(_stat_card("Best GW", label, _GOLD), unsafe_allow_html=True)
    with col2:
        label = f"GW{worst_gw['gw']}: {worst_gw['points']} pts" if worst_gw else "—"
        st.markdown(_stat_card("Worst GW", label, _RED), unsafe_allow_html=True)
    with col3:
        st.markdown(_stat_card("Best League Rank", f"#{best_rank}", _GREEN), unsafe_allow_html=True)
    with col4:
        st.markdown(_stat_card("Worst League Rank", f"#{worst_rank}", "#9ca3af"), unsafe_allow_html=True)

    st.markdown("")
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        st.markdown(_stat_card("Total Transfers", str(total_transfers), _PURPLE), unsafe_allow_html=True)
    with col6:
        st.markdown(_stat_card("Perfect GWs", str(perfect_gws), _GREEN, "Optimal lineup set"), unsafe_allow_html=True)
    with col7:
        st.markdown(_stat_card("Points Lost to Bench", str(pts_lost_total), _RED), unsafe_allow_html=True)
    with col8:
        wlgw_label = f"GW{worst_lineup_gw['gw']}: {worst_lineup_gw['points_lost']} pts" if worst_lineup_gw else "—"
        st.markdown(_stat_card("Worst Lineup GW", wlgw_label, _RED), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def _render_archived_season_wrapped(season: str, data: Dict) -> None:
    """Render a fully-archived past season's Season Wrapped for one team —
    no live API calls, everything reads from the stored archive."""
    team = data.get("team", "?")
    st.write(f"Your complete {season} FPL Draft season in review. *(archived)*")
    st.divider()

    _section_header("📊", "The Season Overview", "How did the season play out?")
    _render_season_overview(season, data.get("overview", {}))
    st.divider()

    _section_header("⚽", "Your Squad", "The players that defined your season")
    team_players = data.get("team_players", [])
    if team_players:
        col_mvp, col_xi = st.columns([5, 6])
        with col_mvp:
            st.markdown("#### 🏆 Captain's Armband")
            _render_mvp_summary(data.get("mvp_summary"))
        with col_xi:
            render_season_best_11(team_players)
    else:
        st.info("No player data available for this team.")
    st.divider()

    _section_header("🧠", "Your Decisions", "How well did you manage the team each week?")
    st.markdown("#### 📐 Most Used Formation")
    _render_formation_stats(data.get("formation_counts", {}), data.get("max_gw", 38))
    st.markdown("#### 📋 Lineup Management")
    bench_data = data.get("bench_data")
    if bench_data:
        render_bench_analysis(bench_data, is_classic=False)
    else:
        st.info("Lineup data not available.")
    st.divider()

    _section_header("🔄", "Transfer Window", "How did your waiver wire moves shape the season?")
    _render_transfer_window_section(
        data.get("transfers", []), data.get("most_in", {}), data.get("most_out", {})
    )
    st.divider()

    _section_header("🧬", "Draft Retrospective", "How did your pre-season draft hold up?")
    _render_draft_retrospective(data.get("draft_data"))
    st.divider()

    _section_header("📅", "Looking Back", "How does this season compare to previous years?")
    st.info(
        "Looking Back (cross-season comparison against your other saved seasons) "
        "is only available on **Current Season** — switch back above to see it."
    )
    st.divider()

    _section_header("🏆", "League Awards", "Who stood out across the whole league this season?")
    _render_team_league_awards(data.get("superlatives"))


def show_season_wrapped_page():
    st.title("Season Wrapped 🎬")
    _inject_print_styles()
    _render_export_button()

    # Season selector — season-first, mirroring League Wrapped: pick the
    # season, then pick from whichever teams have archived data for it (or
    # the live league's current teams, for "Current Season"). This works
    # regardless of whether the live season has concluded, since selecting
    # a past archived season doesn't depend on the current season's state.
    archived_seasons = list_archived_team_wrapped_seasons()
    season_choice = "Current Season"
    if archived_seasons:
        options = archived_seasons + ["Current Season"]
        season_choice = st.selectbox(
            "Season", options=options, index=len(options) - 1,
            key="season_wrapped_season_select",
        )

    if season_choice != "Current Season":
        archived_teams = list_archived_teams_for_season(season_choice)
        if not archived_teams:
            st.error(f"Could not load archived teams for {season_choice}.")
            return
        preferred_team = load_settings().get("draft", {}).get("team_name")
        try:
            default_idx = archived_teams.index(preferred_team)
        except ValueError:
            default_idx = 0
        selected_team = st.selectbox(
            "View Season Wrapped for:", archived_teams, index=default_idx,
            key=f"season_wrapped_team_select_{season_choice}",
        )
        archived_data = load_archived_team_season(season_choice, selected_team)
        if not archived_data:
            st.error(f"Could not load archived data for {selected_team} in {season_choice}.")
            return
        _render_archived_season_wrapped(season_choice, archived_data)
        return

    # Season Wrapped, like League Wrapped, is an end-of-season recap rather
    # than a live progress tracker — it stays hidden until the season has
    # actually concluded (not just "some gameweeks played").
    if not is_season_complete():
        st.info(
            "🏁 **Season Wrapped isn't available yet.** This is an end-of-season "
            "recap, so it unlocks once the season has fully concluded. Check back "
            "after the final gameweek!"
        )
        return

    # Team selector
    try:
        team_dict = get_league_teams(config.FPL_DRAFT_LEAGUE_ID)  # {entry_id: team_name}
    except Exception:
        st.error("Could not load league teams. Check your FPL_DRAFT_LEAGUE_ID config.")
        return

    if not team_dict:
        st.warning("No teams found in your Draft league.")
        return

    team_list = list(team_dict.values())
    default_team = team_dict.get(config.FPL_DRAFT_TEAM_ID, team_list[0])
    try:
        default_idx = team_list.index(default_team)
    except ValueError:
        default_idx = 0

    selected_team = st.selectbox("View Season Wrapped for:", team_list, index=default_idx)

    st.write(f"Your complete {config.display_pl_season_label()} FPL Draft season in review.")

    with st.spinner("Building your Season Wrapped..."):
        live = wrapped_service.assemble_team_live(selected_team, config.FPL_DRAFT_LEAGUE_ID, team_dict)
    if live is None:
        st.info("No gameweek data available yet.")
        return
    data = live["payload"]
    overview, max_gw, team_players = data["overview"], data["max_gw"], data["team_players"]
    mvp_summary, formation_counts, bench_data = data["mvp_summary"], data["formation_counts"], data["bench_data"]
    transfers, most_in, most_out = data["transfers"], data["most_in"], data["most_out"]
    draft_data, superlatives = data["draft_data"], data["superlatives"]

    st.divider()

    # =========================================================================
    # PART 1: THE SEASON OVERVIEW
    # =========================================================================
    _section_header("📊", "The Season Overview", "How did the season play out?")
    _render_season_overview(config.display_pl_season_label(), overview)

    st.divider()

    # =========================================================================
    # PART 2: YOUR SQUAD
    # =========================================================================
    _section_header("⚽", "Your Squad", "The players that defined your season")

    if team_players:
        col_mvp, col_xi = st.columns([5, 6])
        with col_mvp:
            st.markdown("#### 🏆 Captain's Armband")
            _render_mvp_summary(mvp_summary)
        with col_xi:
            render_season_best_11(team_players)
    else:
        st.info("No player data available for this team yet.")

    st.divider()

    # =========================================================================
    # PART 3: YOUR DECISIONS
    # =========================================================================
    _section_header("🧠", "Your Decisions", "How well did you manage the team each week?")

    st.markdown("#### 📐 Most Used Formation")
    _render_formation_stats(formation_counts, max_gw)

    # Lineup management
    st.markdown("#### 📋 Lineup Management")
    if bench_data:
        render_bench_analysis(bench_data, is_classic=False)
    else:
        st.info("Lineup data not available.")

    st.divider()

    # =========================================================================
    # PART 4: YOUR TRANSFER WINDOW
    # =========================================================================
    _section_header("🔄", "Transfer Window", "How did your waiver wire moves shape the season?")
    _render_transfer_window_section(transfers, most_in, most_out)

    st.divider()

    # =========================================================================
    # PART 5: DRAFT RETROSPECTIVE
    # =========================================================================
    _section_header("🧬", "Draft Retrospective", "How did your pre-season draft hold up?")
    _render_draft_retrospective(draft_data)

    st.divider()

    # =========================================================================
    # PART 6: LOOKING BACK
    # =========================================================================
    _section_header("📅", "Looking Back", "How does this season compare to previous years?")

    if not config.get_draft_league_history_records():
        st.info(
            "Add your past seasons on the **🆔 League Setup** page "
            "(FPL App Home → League Setup → Draft League History) to see cross-season history here — "
            "look up a still-live league, or enter final stats manually for a season that's already rolled over."
        )
    else:
        try:
            season_history = _load_draft_season_history(selected_team, config.FPL_DRAFT_LEAGUE_ID)
            if season_history:
                df_hist = pd.DataFrame(season_history).rename(columns={
                    "season": "Season", "total_points": "Total Points",
                    "rank": "Final Rank", "wins": "W", "draws": "D", "losses": "L",
                })
                df_hist["Record"] = df_hist["W"].astype(str) + "W-" + df_hist["D"].astype(str) + "D-" + df_hist["L"].astype(str) + "L"
                df_hist = df_hist[["Season", "Final Rank", "Total Points", "Record"]]
                st.dataframe(df_hist, hide_index=True, use_container_width=False,
                             height=38 + len(df_hist) * 35)

                # Rank progression chart if multiple seasons
                if len(season_history) > 1:
                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Scatter(
                        x=[h["season"] for h in season_history],
                        y=[h["rank"] for h in season_history],
                        mode="lines+markers+text",
                        text=[f"#{h['rank']}" for h in season_history],
                        textposition="top center",
                        line=dict(color=_PURPLE, width=3),
                        marker=dict(size=8, color=_PURPLE),
                    ))
                    fig_hist.update_layout(
                        **_DARK_CHART_LAYOUT,
                        title=_chart_title("League Rank by Season"),
                        height=300,
                        showlegend=False,
                    )
                    fig_hist.update_yaxes(autorange="reversed", title="Final Rank", dtick=1)
                    st.plotly_chart(fig_hist, use_container_width=True, theme=None)
            else:
                st.info("No historical data found for this team name in the configured seasons.")
        except Exception as e:
            st.info(f"Historical data could not be loaded: {e}")

    st.divider()

    # =========================================================================
    # PART 7: LEAGUE AWARDS
    # =========================================================================
    _section_header("🏆", "League Awards", "Who stood out across the whole league this season?")
    _render_team_league_awards(superlatives)

    st.divider()

    # =========================================================================
    # APPENDIX: Metric Definitions
    # =========================================================================
    with st.expander("📖 How are these metrics calculated?", expanded=False):
        st.markdown("""
**Season Journey** — Your FPL points each gameweek. Gold bar = best GW, red = worst. Dashed line = your season average.

**League Position** — Your H2H league rank after each gameweek. Gold star = you were in 1st place that week.

**Perfect GWs** — Gameweeks where your actual starting XI was also the optimal lineup (zero points lost to incorrect bench ordering).

**Points Lost to Bench** — Total points scored by bench players who would have improved your score if fielded. Does not include bench-boost or free-hit gameweeks.

**Captain's Armband** — Your highest-scoring player across the season. Stats shown: Starts (games with 60+ minutes), Goals, Assists, Clean Sheets, Bonus Points, and Saves (GKs only).

**Season Best XI** — The optimal 11-man starting lineup from your squad based on total season points scored, using a valid formation (1 GK, 3–5 DEF, 3–5 MID, 1–3 FWD).

**Most Used Formation** — The DEF-MID-FWD formation you used most often across all 38 gameweeks, based on your actual weekly picks.

**Lineup Management / Bench Analysis** — Compares your actual weekly score vs the optimal score you could have achieved with perfect lineup selection. Selection % = actual ÷ optimal.

**Transfer Window** — Best Transfer In = the acquisition with the highest net points swing (pts in minus pts out, rest of season). Worst Transfer Out = the player who scored the most FPL points in the 5 gameweeks immediately after you dropped them (capped at 5 GWs so early-season drops are comparable to late-season ones).

**Draft Analysis** — Grades each of your 15 draft picks relative to the league average for that round. A "Steal 🔥" means you picked a player who outscored the average player taken in that round by 30+ points.

**Retention Rate** — How many of your original 15 draft picks are still on your roster at the end of the season.

**Cross-Season Draft History** — Pulls final standings from each past season saved on the League Setup page's Draft League History section: either looked up live from that season's league (while its ID is still reachable) or entered manually (for a season whose league ID has already been reissued). Ranks and points are the final end-of-season values.

**Most Active Manager** — Total approved waiver transactions made during the season.

**Best Lineup Manager** — Highest Bench Mgmt Score (composite of Selection % and Bench Strength). Bench Strength reflects the quality of available bench players, so teams with weak or inactive rosters cannot game this metric through 100% selection on players who all scored 0.

**Luckiest / Most Unlucky Manager** — Based on All-Play Record: every team is simulated against every other team each week. A team's "Fair Rank" is where they'd finish if everyone played everyone each GW. Luck +/- = Actual Rank minus Fair Rank. A team that finishes 3rd but would have ranked 1st in all-play had a lucky schedule.
""")

