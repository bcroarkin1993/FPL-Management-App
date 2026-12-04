"""Player Statistics: the advanced stats table, leader charts and set-piece
takers. The logic is in ``scripts/fpl/player_stats_service.py``, which the
React app reads too."""

import pandas as pd
import plotly.express as px
import streamlit as st

from scripts.common.styled_tables import render_styled_table
from scripts.common.text_helpers import team_color_map
from scripts.fpl import player_stats_service as svc
# Re-exported for callers and tests that import them from the page.
from scripts.fpl.player_stats_service import (  # noqa: F401
    COLUMN_PRESETS,
    PRESET_DESCRIPTIONS,
    STAT_COLUMNS,
    _ordinal,
    build_stats_display,
    calculate_per_90,
    get_team_fdr_avg,
    prepare_advanced_stats_df,
)

# Dark theme layout for Plotly charts
_DARK_LAYOUT = dict(
    paper_bgcolor="#1a1a2e",
    plot_bgcolor="#1a1a2e",
    font=dict(color="#ffffff", size=14),
    title=dict(font=dict(size=20, color="#ffffff"), x=0.5, xanchor="center"),
    xaxis=dict(gridcolor="#444", zerolinecolor="#444", tickfont=dict(color="#ffffff", size=12)),
    yaxis=dict(gridcolor="#444", zerolinecolor="#444", tickfont=dict(color="#ffffff", size=12)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#ffffff", size=12)),
)



def display_advanced_stats_table(player_df: pd.DataFrame):
    """The advanced statistics table with filters and column selection."""
    st.subheader("Advanced Statistics Table")
    col1, col2, col3 = st.columns([2, 1, 2])
    with col1:
        preset_options = ["Custom"] + list(COLUMN_PRESETS.keys())
        selected_preset = st.selectbox("Column Preset", preset_options, index=1)
        if selected_preset in PRESET_DESCRIPTIONS:
            st.caption(PRESET_DESCRIPTIONS[selected_preset])
    with col2:
        min_minutes = st.number_input("Min Minutes", min_value=0, max_value=3000, value=90, step=90)
    with col3:
        available_positions = player_df['position_abbrv'].unique().tolist()
        position_filter = st.multiselect("Position Filter", options=available_positions,
                                         default=available_positions, key="adv_position_filter")

    available_teams = sorted(player_df['team_name'].unique().tolist())
    with st.expander("Filter by Team", expanded=False):
        team_filter = st.multiselect("Select Teams", options=available_teams, default=available_teams,
                                     key="adv_team_filter", label_visibility="collapsed")

    default_columns = (COLUMN_PRESETS[selected_preset] if selected_preset != "Custom"
                       else COLUMN_PRESETS["Essential"])
    selected_columns = st.multiselect("Select Columns", options=list(STAT_COLUMNS.keys()),
                                      default=default_columns, format_func=lambda x: STAT_COLUMNS[x][0],
                                      key="adv_columns")
    if not selected_columns:
        st.warning("Please select at least one column to display.")
        return

    sortable_cols = svc.sortable_columns(selected_columns)
    built = svc.stats_table(player_df, selected_columns, min_minutes, position_filter, team_filter,
                            None, False)
    if built is None:
        st.info("No players match the current filters.")
        return
    sort_col1, sort_col2 = st.columns([2, 1])
    with sort_col1:
        default_sort = "Pts" if "Pts" in sortable_cols else sortable_cols[0] if sortable_cols else None
        sort_by = (st.selectbox("Sort by", sortable_cols, index=sortable_cols.index(default_sort),
                                key="adv_sort_col") if default_sort else None)
    with sort_col2:
        sort_order = st.selectbox("Order", ["Descending", "Ascending"], key="adv_sort_order")

    display_df, col_formats, positive_cols, negative_cols = built
    display_df = svc.sort_table(display_df, sort_by, sort_order == "Ascending")
    render_styled_table(display_df, col_formats=col_formats, positive_color_cols=positive_cols,
                        negative_color_cols=negative_cols, max_height=600)


def _leader_chart(frame, stat, label, title):
    fig = px.bar(
        frame, y='player', x=stat, color='team_name',
        color_discrete_map=team_color_map(frame['team_name']), text=stat, title=title,
        labels={'player': 'Player', stat: label, 'team_name': 'Team'}, orientation='h',
    )
    fig.update_traces(
        texttemplate='%{x}', textposition='outside', textfont=dict(color="#ffffff"), cliponaxis=False,
        hovertemplate='<b>Player</b> = %{y}<br>' + '<b>Team</b> = %{customdata[0]}<br>' +
                      f'<b>{label}</b> = %{{x}}<extra></extra>',
        customdata=frame[['team_name']].values, showlegend=False,
    )
    fig.update_layout(**_DARK_LAYOUT, margin=dict(r=40))
    fig.update_yaxes(categoryorder='total ascending')
    st.plotly_chart(fig, use_container_width=True)


def display_top_goal_scorers(player_statistics, position_filter, top_n=10):
    _leader_chart(svc.leaders(player_statistics, "goals_scored", position_filter, top_n),
                  "goals_scored", "Goals", "🏆 Top Goal Scorers")


def display_top_assisters(player_statistics, position_filter, top_n=10):
    _leader_chart(svc.leaders(player_statistics, "assists", position_filter, top_n),
                  "assists", "Assists", "🎯 Top Assist Providers")


def display_top_clean_sheets(player_statistics, clean_sheets_filter, top_n=10):
    _leader_chart(svc.leaders(player_statistics, "clean_sheets", clean_sheets_filter, top_n),
                  "clean_sheets", "Clean Sheets", "🧤 Clean Sheet Leaders")


def display_expected_vs_actual_goals(player_statistics, position_filter, team_filter, top_n):
    """

    Parameters:
    - player_statistics: DataFrame containing player statistics.
    - position_filter (str, optional): Filter based on player position.
    - team_filter (str, optional): Filter based on team.
    - top_n (int, optional): Number of top players to display. Default is 10.
    """
    filtered_data = svc.xgi_scatter(player_statistics, position_filter, team_filter, top_n)

    # Create hover text with bold labels
    filtered_data["hover_text"] = (
        "<b>Player:</b> " + filtered_data["player"] +
        "<br><b>Position:</b> " + filtered_data["position_abbrv"] +
        "<br><b>Team Name:</b> " + filtered_data["team_name"] +
        "<br><b>Expected Goal Involvements:</b> " + filtered_data["expected_goal_involvements"].astype(str) +
        "<br><b>Actual Goal Involvement:</b> " + filtered_data["actual_goal_involvements"].astype(str) +
        "<br><b>Total Points:</b> " + filtered_data["total_points"].astype(str)
    )

    # Create scatter plot
    fig = px.scatter(
        filtered_data,
        x="expected_goal_involvements",
        y="actual_goal_involvements",
        color="position_abbrv",
        hover_data={"hover_text": True},  # Use formatted hover text
        size="total_points",
        title="Expected vs. Actual Goal Involvements",
        labels={
            "expected_goal_involvements": "Expected Goal Involvements (xGI)",
            "actual_goal_involvements": "Actual Goal Involvements (Goals + Assists)",
        },
    )

    # Remove other labels and only display hover_text
    fig.update_traces(hovertemplate="%{customdata[0]}", marker=dict(opacity=0.8))

    # Update x-axis to ensure ascending order and consistent intervals
    fig.update_layout(**_DARK_LAYOUT)
    fig.update_layout(
        xaxis_title="Expected Goal Involvements (xGI)",
        yaxis_title="Actual Goal Involvements (Goals + Assists)",
        legend_title="Position",
    )
    # **The ticks were hardcoded at dtick=5 on single-digit data.** Live at GW10
    # the top ten players by xGI span 4.61 to 7.41, so the axis drew ticks at
    # 0, 5 and 10 -- one of them inside the data -- and the chart could not be
    # read. Plotly's own tick selection is fine here; the range is what needed
    # fixing, not the labelling.
    #
    # Both axes are given the **same** range, because the thing this chart is
    # for is the distance from the diagonal: a player at (6, 3) is
    # underperforming by three goal involvements, and that is only legible if
    # one unit is the same length on both axes.
    _vals = pd.concat([
        pd.to_numeric(filtered_data["expected_goal_involvements"], errors="coerce"),
        pd.to_numeric(filtered_data["actual_goal_involvements"], errors="coerce"),
    ]).dropna()
    _hi = float(_vals.max()) if not _vals.empty else 1.0
    _hi = max(1.0, _hi) * 1.12
    fig.update_xaxes(range=[0, _hi], showgrid=True, zeroline=True,
                     ticks="outside", nticks=8)
    fig.update_yaxes(range=[0, _hi], showgrid=True, zeroline=True,
                     ticks="outside", nticks=8, scaleanchor="x", scaleratio=1)

    # The break-even line. Expected-versus-actual is a chart about over- and
    # under-performance, and without the diagonal a reader has to do the
    # subtraction by eye on two differently-scaled axes. Above it is
    # outperforming xGI, below it is due a correction.
    fig.add_shape(type="line", x0=0, y0=0, x1=_hi, y1=_hi,
                  line=dict(color="#6b7280", width=1, dash="dash"), layer="below")
    fig.add_annotation(x=_hi * 0.97, y=_hi * 0.97, text="xGI = actual",
                       showarrow=False, xanchor="right", yanchor="bottom",
                       font=dict(color="#9aa0a6", size=10))

    # Display chart in Streamlit
    st.plotly_chart(fig, use_container_width=True)

def display_boxplot_point_distribution(player_statistics, position_filter, team_filter):
    """

    Parameters:
    - player_statistics: DataFrame containing player statistics.
    - position_filter (str, optional): Filter based on player position.
    - team_filter (str, optional): Filter based on team.
    """
    filtered_data = svc.points_by_position(player_statistics, position_filter, team_filter)

    # Create the box plot
    fig = px.box(
        filtered_data,
        x='position_abbrv',
        y='total_points',
        color='position_abbrv',  # Different colors for each position
        title="Distribution of Total Points by Position",
        labels={'position_abbrv': 'Position', 'total_points': 'Total Points'},
        hover_data=['player', 'team_name']
    )

    # Update layout with dark theme
    fig.update_layout(
        xaxis_title="Player Position",
        yaxis_title="Total Points",
        boxmode="group",
        **_DARK_LAYOUT,
    )

    # Display chart in Streamlit
    st.plotly_chart(fig, use_container_width=True)

def _build_team_set_piece_grid(player_df: pd.DataFrame) -> str:
    """HTML grid of each club's primary *available* taker per duty
    (`svc.set_piece_grid`)."""
    rows_html = ""
    for row in svc.set_piece_grid(player_df):
        cells = f'<td style="font-weight:700;white-space:nowrap;">{row["team"]}</td>'
        for label in svc.SET_PIECE_COLS.values():
            top = row["duties"][label]
            if top is None:
                cells += '<td style="color:#888;">—</td>'
                continue
            pts = top["pts"] if top["pts"] is not None else "—"
            flag = ' <span style="color:#e67e22;" title="Doubtful">&#9888;</span>' if top["doubtful"] else ""
            promo_tag = (
                f' <span style="color:#f1c40f;font-size:0.8em;" '
                f'title="Normally {_ordinal(top["order"])}; promoted due to unavailability">'
                f'(was {_ordinal(top["order"])})</span>'
            ) if top["order"] > 1 else ""
            cells += (f'<td>{top["name"]}{flag} <span style="color:#aaa;font-size:0.85em;">'
                      f'({top["pos"]}, {pts} pts)</span>{promo_tag}</td>')
        rows_html += f"<tr>{cells}</tr>"
    return (
        '<div style="overflow-x:auto;">'
        '<table style="width:100%;border-collapse:collapse;background:#16213e;color:#e0e0e0;'
        'font-size:0.92em;border-radius:8px;overflow:hidden;">'
        '<thead>'
        '<tr style="background:#1a1a2e;border-bottom:2px solid #00ff87;">'
        '<th style="padding:10px 14px;text-align:left;color:#00ff87;">Team</th>'
        '<th style="padding:10px 14px;text-align:left;color:#00ff87;">Penalties</th>'
        '<th style="padding:10px 14px;text-align:left;color:#00ff87;">Corners</th>'
        '<th style="padding:10px 14px;text-align:left;color:#00ff87;">Free Kicks</th>'
        '</tr>'
        '</thead>'
        '<tbody>' + rows_html + '</tbody>'
        '</table>'
        '</div>'
        '<style>'
        'div table tbody tr:nth-child(even) { background: #1a1a2e; }'
        'div table tbody tr:hover { background: #2a2a4e; }'
        'div table td, div table th { padding: 8px 14px; }'
        'div table tbody tr { border-bottom: 1px solid #333; }'
        '</style>'
    )


def display_set_piece_takers(player_df: pd.DataFrame):
    """Set-piece takers, grouped by team, with filters and sorting."""
    st.subheader("Set Piece Takers")
    st.caption("Players assigned penalty, corner, or free kick duties in FPL. Order indicates priority (1st = primary taker).")
    df = svc.set_piece_frame(player_df)
    if df.empty:
        st.info("No set piece taker data available.")
        return
    st.markdown("#### Team Overview — Primary Takers")
    st.markdown(_build_team_set_piece_grid(df), unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### All Set Piece Takers")
    col1, col2 = st.columns(2)
    with col1:
        available_teams = sorted(df["team_name_abbrv"].dropna().unique().tolist())
        team_filter = st.multiselect("Filter by Team", options=available_teams, default=available_teams,
                                     key="sp_team_filter")
    with col2:
        available_positions = df["position_abbrv"].dropna().unique().tolist()
        position_filter = st.multiselect("Filter by Position", options=available_positions,
                                         default=available_positions, key="sp_position_filter")
    if df[df["team_name_abbrv"].isin(team_filter) & df["position_abbrv"].isin(position_filter)].empty:
        st.info("No players match the current filters.")
        return
    sort_col1, sort_col2 = st.columns([2, 1])
    with sort_col1:
        sort_by = st.selectbox("Sort by", svc.SET_PIECE_SORTABLE, index=0, key="sp_sort_col")
    with sort_col2:
        sort_order = st.selectbox("Order", ["Descending", "Ascending"], key="sp_sort_order")
    render_styled_table(
        svc.set_piece_table(df, team_filter, position_filter, sort_by, sort_order == "Ascending"),
        col_formats={"Pts": "{:,.0f}", "Form": "{:.1f}", "Goals": "{:,.0f}", "Assists": "{:,.0f}",
                     "xG": "{:.2f}", "Price": "£{:.1f}m", "Pen Miss": "{:,.0f}"},
        positive_color_cols=["Pts", "Form", "Goals", "Assists", "xG"],
        negative_color_cols=["Pen Miss"],
        max_height=600,
    )


def show_player_stats_page():
    # Page Title and Description with Emojis and Image
    st.title("📊 FPL Player Statistics Dashboard ⚽")
    st.markdown("""
    #### Track key performance metrics for Fantasy Premier League players!
    Use the filters to explore **top goal scorers, assist providers, clean sheet leaders, and advanced stats.**
    """)

    fpl_player_statistics = svc.player_frame()

    # Create tabs for different views
    tab_advanced, tab_charts, tab_set_pieces = st.tabs(["Advanced Stats Table", "Visual Charts", "Set Piece Takers"])

    # Tab 1: Advanced Stats Table (main view)
    with tab_advanced:
        if not fpl_player_statistics.empty:
            display_advanced_stats_table(fpl_player_statistics)
        else:
            st.error("No data available at the URL provided.")

    # Tab 2: Visual Charts
    with tab_charts:
        # Filters Section
        st.subheader("🔍 Filters")

        col_filter_1, col_filter_2, col_filter_3 = st.columns(3)

        # Number of players to display
        top_n = col_filter_1.slider("Select Number of Players", min_value=5, max_value=20, value=10)

        # Position filter (For Goals & Assists)
        available_positions = fpl_player_statistics['position_abbrv'].unique().tolist()
        position_filter = col_filter_2.multiselect(
            "Filter by Position", options=available_positions, default=available_positions,
            placeholder="Select Positions"
        )

        # Clean sheets filter (GK + DEF only)
        clean_sheets_filter = col_filter_3.multiselect(
            "Filter Clean Sheets by Position", options=svc.CLEAN_SHEET_POSITIONS,
            default=svc.CLEAN_SHEET_POSITIONS,
            placeholder="Select GK or DEF"
        )

        # Team filter for Expected vs Actual Goal Involvement (Dropdown stays collapsed until clicked)
        team_options = sorted(fpl_player_statistics['team_name'].unique().tolist())
        team_filter = st.multiselect(
            "Filter by Team (For Expected Goals Chart)", options=team_options, default=team_options,
            placeholder="Select Teams"
        )

        # Create Streamlit visuals
        if not fpl_player_statistics.empty:

            ### --- Layout of Visuals ---
            # Top row: Goal Scorers, Assist Leaders, Clean Sheets
            col1, col2, col3 = st.columns(3)
            with col1:
                display_top_goal_scorers(fpl_player_statistics, position_filter, top_n)
            with col2:
                display_top_assisters(fpl_player_statistics, position_filter, top_n)
            with col3:
                display_top_clean_sheets(fpl_player_statistics, clean_sheets_filter, top_n)

            # Bottom row: Expected vs. Actual Goals and Box Plot
            col4, col5 = st.columns(2)
            with col4:
                display_expected_vs_actual_goals(fpl_player_statistics, position_filter, team_filter, top_n)
            with col5:
                display_boxplot_point_distribution(fpl_player_statistics, position_filter, team_filter)

        else:
            st.error("No data available at the URL provided.")

    # Tab 3: Set Piece Takers
    with tab_set_pieces:
        if not fpl_player_statistics.empty:
            display_set_piece_takers(fpl_player_statistics)
        else:
            st.error("No data available at the URL provided.")
