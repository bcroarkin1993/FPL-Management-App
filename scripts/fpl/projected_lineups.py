"""Projected Lineups: every matchup's projected XI, and one match's pitch,
squad cards and the Premier League's predicted XI. The logic is in
``scripts/fpl/lineups_service.py``, which the React app reads too."""

import plotly.graph_objects as go
import requests  # noqa: F401  (tests patch requests.get on this module)
import streamlit as st

import config
from scripts.common.error_helpers import get_logger
from scripts.common.text_helpers import compact_html
from scripts.fpl import lineups_service as svc
# Re-exported for callers and tests that import them from the page.
from scripts.fpl.lineups_service import (  # noqa: F401
    EMPTY_PLAYER_INDEX,
    PlayerIndex,
    _GROUP_COLOR,
    _POS_GROUP,
    _POS_ORDER,
    _attach_engine_start_pct,
    build_player_index,
    get_availability_color,
    get_classic_bootstrap_static,
    get_form_color,
    get_fpl_availability_df,
    get_pl_predicted_lineups,
    start_likelihood_pct,
)
# The scraper itself lives in a Streamlit-free module, because the projection
# engine reads these XIs too -- see scripts/common/rotowire_lineups.py. These
# are re-exported, not reimplemented: a second copy of a lineup parser is the
# twin-drift failure this codebase has paid for repeatedly. Note that patching
# `extract_players` or `_gameweek_fixture_pairs` on *this* module no longer
# affects `scrape_lineups`, which resolves them in its own namespace.
from scripts.common.rotowire_lineups import (
    LINEUP_COLUMNS,
    LineupScrape,
    ROTOWIRE_TACTICAL_TO_POSITION,
    _expand_abbreviated_initial,
    _gameweek_fixture_pairs,
    _matchup_is_in_gameweek,
    _POS_LETTERS,
    extract_players,
    resolve_lineup_name,
    scrape_lineups,
    scrape_matchups,
    scrape_rotowire_lineups,
)


_logger = get_logger("fpl_app.projected_lineups")


def plot_soccer_field(player_df, team_name, player_index=None):
    """The pitch: each player at his tactical slot, the marker in the club's
    colour, opacity and border by start likelihood (`svc.field_players`)."""
    primary_color = svc.team_colours(team_name)["primary"]
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, y0=-0.3, x1=10, y1=5.2, line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=0, y0=2.5, x1=10, y1=2.5, line=dict(color="white", dash="dash"))
    for p in svc.field_players(player_df, team_name, player_index):
        fig.add_trace(go.Scatter(
            x=[p["x"]], y=[p["y"]], mode='markers+text',
            marker=dict(size=22, color=primary_color, opacity=p["opacity"],
                        line=dict(color=p["border"], width=3)),
            text=p["name"], textposition="top center", textfont=dict(color="#FFFFFF", size=14),
            hovertemplate=p["hover"] + "<extra></extra>", showlegend=False,
        ))
    fig.update_layout(
        width=500, height=600,
        xaxis=dict(range=[0, 10], visible=False),
        yaxis=dict(range=[-0.5, 5.5], visible=False),
        plot_bgcolor="#228B22", paper_bgcolor="#1a1a2e", showlegend=False,
        margin=dict(l=5, r=5, t=5, b=5),
    )
    return fig


def render_player_cards_html(player_df, player_index):
    """All the squad-detail cards as one HTML block (`svc.card_rows`)."""
    status_colors = {'Out': '#e74c3c', 'Doubtful': '#e67e22', 'Questionable': '#f1c40f',
                     'Likely': '#2ecc71', 'Available': '#27ae60'}
    cards = []
    for c in svc.card_rows(player_df, player_index):
        form = c["form"]
        status_color = status_colors.get(c["status"], '#27ae60')
        form_color = get_form_color(form) if form > 0 else '#888'
        status_badge = ''
        if c["status"] != 'Available':
            status_badge = f'<span style="background:{status_color};color:#fff;padding:2px 6px;border-radius:3px;font-size:0.75em;margin-left:8px;">{c["status"]}</span>'
        news_line = ''
        if c["news"]:
            news_short = (c["news"][:50] + '...') if len(c["news"]) > 50 else c["news"]
            news_line = f'<div style="color:#aaa;font-size:0.8em;margin-top:2px;font-style:italic;">{news_short}</div>'
        if c["resolved"]:
            stats_html = f'<span style="color:{form_color};font-weight:600;">Form: {form:.1f}</span><span style="color:#2ecc71;margin-left:15px;">Pts: {c["points"]}</span><span style="color:#fff;margin-left:15px;">G:{c["goals"]} A:{c["assists"]}</span>'
        else:
            stats_html = '<span style="color:#999;">Stats unavailable</span>'
        cards.append(f'<div style="display:flex;align-items:center;padding:12px 14px;margin-bottom:8px;background:#2c3e50;border-radius:8px;border-left:4px solid {form_color};box-shadow:0 2px 4px rgba(0,0,0,0.2);"><div style="min-width:40px;text-align:center;background:#34495e;padding:6px 10px;border-radius:4px;margin-right:12px;"><span style="color:#fff;font-weight:bold;">{c["position"]}</span></div><div style="flex:1;"><div style="color:#fff;font-weight:bold;font-size:1.05em;">{c["name"]}{status_badge}</div><div style="margin-top:6px;font-size:0.9em;">{stats_html}</div>{news_line}</div></div>')
    return ''.join(cards)


def _build_lineup_card_html(home_team, away_team, home_players, away_players, player_index=None):
    """Both sides' XIs, one player per line (`svc.overview_side`)."""

    def _render_side(players_df):
        if players_df.empty:
            return '<div style="color:#999;font-size:0.85em;">Lineup not available</div>'
        lines = []
        current_group = None
        for r in svc.overview_side(players_df, player_index):
            grp = r['Group']
            pos = r['Position']
            color = _GROUP_COLOR.get(grp, '#ccc')
            if grp != current_group:
                if current_group is not None:
                    lines.append('<div style="height:4px;"></div>')
                current_group = grp
            group_badge = f'<span style="display:inline-block;background:{color};color:#fff;font-size:0.68em;font-weight:700;padding:1px 4px;border-radius:3px;min-width:28px;text-align:center;">{grp}</span>'
            pos_badge = f'<span style="display:inline-block;color:{color};font-size:0.78em;font-weight:600;min-width:26px;text-align:center;">{pos}</span>'
            lines.append(
                f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:2px;">'
                f'{group_badge}{pos_badge}'
                f'<span style="color:#ddd;font-size:0.88em;">{r["Player"]}</span>'
                f'</div>'
            )
        return "".join(lines)

    home_html = _render_side(home_players)
    away_html = _render_side(away_players)
    return f"""
    <div style="background:#1e2a3a;border-radius:10px;padding:14px 16px;margin-bottom:12px;border:1px solid #2c3e50;">
        <div style="text-align:center;font-weight:700;font-size:1.05em;color:#fff;margin-bottom:10px;">
            {home_team} <span style="color:#888;font-size:0.9em;">vs</span> {away_team}
        </div>
        <div style="display:flex;gap:16px;">
            <div style="flex:1;border-right:1px solid #2c3e50;padding-right:12px;">
                <div style="color:#aaa;font-size:0.75em;font-weight:600;margin-bottom:5px;text-transform:uppercase;">{home_team}</div>
                {home_html}
            </div>
            <div style="flex:1;padding-left:4px;">
                <div style="color:#aaa;font-size:0.75em;font-weight:600;margin-bottom:5px;text-transform:uppercase;">{away_team}</div>
                {away_html}
            </div>
        </div>
    </div>
    """


def _render_pl_section(home_team, away_team):
    """The PL's own predicted XI graphics and team news (`svc.pl_section`)."""
    section = svc.pl_section(home_team, away_team)
    if section is None:
        return
    if "caption" in section:
        st.caption(section["caption"])
        return
    st.markdown("---")
    header = "##### Premier League — official predicted XI"
    if section["url"]:
        header += "  ·  [article](%s)" % section["url"]
    st.markdown(header)
    if section["updated"]:
        st.caption("Updated %s" % section["updated"])
    graphic_cols = st.columns(2)
    for column, g in zip(graphic_cols, section["graphics"]):
        with column:
            if g["image"]:
                # use_column_width, not use_container_width: st.image only
                # gained the latter in Streamlit 1.40 and this app pins 1.38.
                st.image(g["image"], use_column_width=True, caption=g["team"])
            else:
                st.caption("%s — no graphic published" % g["team"])
    if section["news"]:
        with st.expander("Premier League team news", expanded=False):
            for n in section["news"]:
                st.markdown("**%s** — %s" % (n["team"], n["text"]))


def show_projected_lineups():
    st.title(f"Projected Lineups — GW {config.CURRENT_GAMEWEEK}")
    st.write("View projected starting lineups with player form and availability status.")

    lineups_df, matchups = svc.page_lineups()

    if not matchups:
        st.warning("No matchups available. Rotowire may not have published lineups yet.")
        return

    # One index for the page: the overview and the drill-down both name
    # players by it.
    with st.spinner("Loading player data..."):
        player_index = build_player_index()

    # -- Overview cards: all matchups at a glance --
    if not lineups_df.empty:
        with st.expander("Lineup Overview (all matches)", expanded=True):
            cols = st.columns(2)
            for i, (home_team, away_team, idx) in enumerate(matchups):
                home_df = lineups_df[(lineups_df['Team'] == home_team) & (lineups_df['MatchupIndex'] == idx)]
                away_df = lineups_df[(lineups_df['Team'] == away_team) & (lineups_df['MatchupIndex'] == idx)]
                card_html = _build_lineup_card_html(home_team, away_team, home_df, away_df, player_index)
                cols[i % 2].markdown(compact_html(card_html), unsafe_allow_html=True)

    # -- Drill-down: full soccer field + squad detail cards --
    st.markdown("---")
    st.markdown("##### Match Drill-Down")
    # Create a drop-down to choose the matchup to view
    selected_matchup = st.selectbox(
        "Select a Matchup",
        matchups,
        format_func=lambda x: f"{x[0]} vs {x[1]}"
    )

    if selected_matchup:
        home_team, away_team, matchup_index = selected_matchup

        # Filter by BOTH team name AND matchup index to fix duplicate team bug
        home_team_df = lineups_df[
            (lineups_df['Team'] == home_team) &
            (lineups_df['MatchupIndex'] == matchup_index)
        ]
        away_team_df = lineups_df[
            (lineups_df['Team'] == away_team) &
            (lineups_df['MatchupIndex'] == matchup_index)
        ]

        # Add legend for start likelihood colors (shown as border color on field)
        st.markdown("""
        <div style="display:flex;gap:15px;margin-bottom:15px;flex-wrap:wrap;">
            <span style="font-size:0.85em;color:#888;">Start Likelihood:</span>
            <span style="font-size:0.85em;"><span style="color:#27ae60;">●</span> 90%+</span>
            <span style="font-size:0.85em;"><span style="color:#2ecc71;">●</span> 70-89%</span>
            <span style="font-size:0.85em;"><span style="color:#f1c40f;">●</span> 50-69%</span>
            <span style="font-size:0.85em;"><span style="color:#e67e22;">●</span> 25-49%</span>
            <span style="font-size:0.85em;"><span style="color:#e74c3c;">●</span> &lt;25%</span>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader(f"{home_team}")
            home_fig = plot_soccer_field(home_team_df, home_team, player_index)
            st.plotly_chart(home_fig, use_container_width=True, key=f"home_{matchup_index}")

            # Enhanced player list
            st.markdown("##### Squad Details")
            if not home_team_df.empty:
                cards_html = render_player_cards_html(home_team_df, player_index)
                st.markdown(cards_html, unsafe_allow_html=True)
            else:
                st.info("No lineup data available for this team.")

        with col2:
            st.subheader(f"{away_team}")
            away_fig = plot_soccer_field(away_team_df, away_team, player_index)
            st.plotly_chart(away_fig, use_container_width=True, key=f"away_{matchup_index}")

            # Enhanced player list
            st.markdown("##### Squad Details")
            if not away_team_df.empty:
                cards_html = render_player_cards_html(away_team_df, player_index)
                st.markdown(cards_html, unsafe_allow_html=True)
            else:
                st.info("No lineup data available for this team.")

        _render_pl_section(home_team, away_team)


