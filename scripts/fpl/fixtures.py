"""Gameweek Fixtures: the difficulty grid, every club's fixtures over a
window, and the schedule day by day. The logic is in
``scripts/fpl/fixtures_service.py``, which the React app reads too."""

import pandas as pd
import streamlit as st

import config
from scripts.fpl import fixtures_service as svc
from scripts.common.styled_tables import render_styled_table
from scripts.common.utils import get_current_gameweek, get_fixture_difficulty_grid, style_fixture_difficulty

# ---------- tiny CSS to reduce whitespace & hide indexes in styled tables ----------
_COMPACT_CSS = """
<style>
/* tighten vertical gaps */
h2, h3, h4 { margin: 0.4rem 0 0.6rem 0; }
section.main > div { padding-top: 0.4rem; }
.block-container { padding-top: 0.8rem; }
/* styled-table: hide row index & top-left blank cell */
table thead th.blank, table th.row_heading { display:none !important; }
/* smaller table font for dense look */
table { font-size: 0.95rem; }
</style>
"""


def _render_schedule(blocks) -> None:
    """Bold gameweek, a card per day, two days per row."""
    if not blocks:
        st.info("No fixtures to show for the selected range.")
        return
    for block in blocks:
        st.markdown(
            f'<div style="font-size:1.4rem;font-weight:800;color:#00ff87;margin:0.6rem 0 0.5rem;'
            f'padding:8px 14px;background:linear-gradient(135deg,#37003c,#5a0060);'
            f'border-radius:8px;display:inline-block;">Gameweek {block["gw"]}</div>',
            unsafe_allow_html=True,
        )
        days = block["days"]
        for i in range(0, len(days), 2):
            c1, c2 = st.columns(2)
            for idx, day in enumerate(days[i:i + 2]):
                col = c1 if idx == 0 else c2
                card = (
                    f'<div style="border:1px solid #333;border-radius:8px;padding:12px 14px;'
                    f'background:#1a1a2e;margin-bottom:8px;">'
                    f'<div style="font-size:0.95rem;font-weight:700;color:#e0e0e0;'
                    f'margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid #333;">{day["header"]}</div>'
                )
                for m in day["matches"]:
                    if m["score"] is not None:
                        score = f'<span style="color:#00ff87;font-weight:800;">{m["score"]}</span>'
                        middle = f'<b>{m["home"]}</b> {score} <b>{m["away"]}</b>'
                    else:
                        middle = (f'<b>{m["home"]}</b> <span style="color:#9ca3af;">vs</span> '
                                  f'<b>{m["away"]}</b>')
                    card += (
                        f'<div style="font-size:0.92rem;padding:4px 0;color:#e0e0e0;display:flex;'
                        f'align-items:center;justify-content:space-between;">'
                        f'<span>{middle}</span>'
                        f'<span style="color:#9ca3af;font-size:0.82rem;">{m["time"]}</span></div>'
                    )
                card += '</div>'
                col.markdown(card, unsafe_allow_html=True)
        st.markdown("---")


def show_club_fixtures_section():
    st.markdown(_COMPACT_CSS, unsafe_allow_html=True)

    col1, col2 = st.columns([6, 1])
    with col1:
        st.header("📅 Club Fixtures & Difficulty (FDR)")
    with col2:
        if st.button("🔄 Refresh", help="Refresh gameweek data", key="fpl_fixtures_refresh"):
            config.refresh_gameweek()
            st.rerun()

    try:
        current_gw = get_current_gameweek()
    except Exception:
        current_gw = None
    current_gw = current_gw or 1

    with st.expander("Fixture Difficulty Grid (overview)", expanded=True):
        fdr_remaining = max(1, 38 - current_gw + 1)
        fdr_max = min(12, fdr_remaining)
        fdr_default = min(6, fdr_max)
        weeks = st.slider("Horizon (GWs)", 1, fdr_max, fdr_default, 1, key="fdr_horizon")
        disp, diffs, avg = get_fixture_difficulty_grid(weeks=weeks)
        st.markdown(style_fixture_difficulty(disp, diffs), unsafe_allow_html=True)
        st.caption(
            "Rows = Team; cells = that team's own fixtures (H/A) colored by FPL difficulty (1 easy → 5 hard). Sorted by average difficulty over the horizon.")

    f1, f2, f3 = st.columns([1, 1, 1])
    with f1:
        start_gw = st.number_input("Start Gameweek", min_value=1, max_value=38, value=int(current_gw), step=1)
    with f2:
        max_weeks = min(10, max(1, 38 - int(start_gw) + 1))
        default_weeks = min(5, max_weeks)
        weeks = st.slider("How many weeks?", min_value=1, max_value=max_weeks, value=default_weeks, step=1)
    with f3:
        teams_df, _, _ = svc.teams_reference()
        all_clubs = sorted(teams_df["Team"].tolist())
        team_filter = st.multiselect("Filter clubs (optional)", options=all_clubs, default=[])

    end_gw = min(start_gw + weeks - 1, 38)
    fixtures_raw = svc.fetch_fixtures_range(start_gw, end_gw)
    club_long = svc.club_fixtures_long(fixtures_raw)

    st.markdown("### ⏰ Next Deadlines")
    nxt = svc.next_deadlines()
    if not nxt:
        st.info("Could not read FPL's published deadlines.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"GW{nxt['gameweek']} Deadline", nxt["deadline"])
        c2.metric("Draft Waivers", nxt["waivers"] or "—")
        c3.metric("Draft Trades (approval)", nxt["trades"] or "—")
        c4.metric("First Kickoff", nxt["kickoff"] or "—")
        st.caption("Published by FPL for each gameweek. Test the Discord reminders on the "
                   "**Alert Settings** page.")

    st.subheader("All Clubs — Sorted Fixture List")
    render_styled_table(
        svc.match_table(fixtures_raw, team_filter),
        col_formats={"Home FDR": "{:.0f}", "Away FDR": "{:.0f}"},
        negative_color_cols=["Home FDR", "Away FDR"],
    )

    left, right = st.columns([1.75, 1])
    with left:
        st.subheader("🔎 Team Fixture Table")
        clubs = svc.clubs_available(club_long)
        if clubs:
            # The first club, not a random one: a random default changed the
            # table on every rerun, a filter tick included.
            team_pick = st.selectbox("Select a team", options=clubs, index=0)
            render_styled_table(
                svc.team_table(club_long, team_pick),
                col_formats={"FDR": "{:.1f}"},
                negative_color_cols=["FDR"],
            )
        else:
            st.info("No team fixtures in the selected window.")

    with right:
        st.subheader("Average Upcoming FDR")
        render_styled_table(
            svc.fdr_summary(club_long, team_filter),
            col_formats={"Avg_FDR": "{:.1f}"},
            negative_color_cols=["Avg_FDR"],
        )

    st.subheader("🗓️ Fixtures (Text View)")
    _render_schedule(svc.schedule(fixtures_raw, team_filter))
