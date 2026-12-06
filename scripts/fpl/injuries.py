"""The injury table: filters plus one styled table. The logic and the
availability frame are in ``scripts/fpl/availability_service.py``, which the
React app and the My Week services read too."""

import streamlit as st

from scripts.common.styled_tables import render_styled_table
from scripts.fpl import availability_service as svc
# Re-exported for callers and tests that import them from here.
from scripts.fpl.availability_service import (  # noqa: F401
    _POS_LETTER,
    _attach_pl_injuries,
    _bucket_from_playpct,
    _fallback_pct_from_status,
    attach_display_names,
    get_classic_bootstrap_static,
    get_fpl_availability_df,
)


def _render_pl_disagreements(df):
    """Players the PL reports carrying a knock that FPL rates available."""
    flagged = svc.pl_disagreements(df)
    if flagged is None:
        return
    with st.expander(
        "⚠️ Premier League reports a knock, FPL rates them available (%d)" % len(flagged),
        expanded=False,
    ):
        st.caption(
            "premierleague.com's injury desk and FPL's bootstrap update "
            "independently, so a player can appear on one and not the other. "
            "This is a watchlist, not a correction — the PL table can lag FPL "
            "just as easily as lead it."
        )
        render_styled_table(flagged, max_height=340)


def render_injuries_tab(key_prefix: str = "inj"):
    """The availability table: filters plus one styled table. ``key_prefix``
    namespaces the widget keys for a second set on the same page."""
    df = get_fpl_availability_df()
    if df.empty:
        st.warning("No data from FPL. Try again in a bit.")
        return
    df = _attach_pl_injuries(attach_display_names(df))
    _render_pl_disagreements(df)

    c1, c2, c3 = st.columns(3)
    teams = sorted(df["Team"].dropna().unique().tolist())
    poss = ["G", "D", "M", "F"]
    team_sel = c1.multiselect("Teams", teams, default=None, key="%s_teams" % key_prefix)
    pos_sel = c2.multiselect("Positions", poss, default=poss, key="%s_pos" % key_prefix)
    min_play = c3.slider("Min Play %", 0, 100, 0, 5, key="%s_minplay" % key_prefix)
    show_all = st.checkbox("Show fit players too", value=False, key="%s_all" % key_prefix,
                           help="By default the table lists players who are not fully "
                                "available or carry news.")

    render_styled_table(
        svc.injuries_table(df, team_sel, pos_sel, min_play, flagged_only=not show_all),
        positive_color_cols=["PlayPct", "Importance"],
        max_height=500,
    )


def show_injuries_page():
    st.header("\U0001FA79 Player Availability (Official FPL)")
    render_injuries_tab()
