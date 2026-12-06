# scripts/fpl/price_changes.py
"""Price Changes page — who moves tonight, your squad's exposure, and why.

**FPL publishes its own price-change prediction and this page ignored it.** The
bootstrap carries five fields nothing in the app read:

===============================  ===========================================
``price_change_percent``         progress to the next change, 100 = threshold
``price_change_projections``     FPL's forward view, per day offset, with a
                                 1-5 ``likelihood``
``price_change_hourly_rate``     net transfers an hour, so a change has an ETA
``price_change_locked_until``    a player may change only once a day
``price_change_calibrating``     the model is still warming up
===============================  ===========================================

All five are populated for all 670 players live. That matters because the
alternative was to model price pressure from net transfers over ownership --
inventing a precision we could not validate -- when the thing a manager wants
("does Gabriel rise tonight?") is published outright. Measured on 2026-11-06:
Gabriel sat at 105.5% with no change yet, Wissa at -139.5%.

Two states have to be rendered rather than averaged away, because both make a
bare percentage misleading:

* **Locked.** A player changes at most once a day, so one who has already moved
  sits above 100% and is *not* about to move again. 39 of 670 were in that state
  live, and 20 carried an explicit ``locked_until``.
* **Calibrating.** FPL says when its own figure is not yet trustworthy, and a
  progress bar that does not say so is a confident claim the source disclaims.
"""

import pandas as pd  # noqa: F401
import plotly.graph_objects as go
import streamlit as st

from scripts.common.styled_tables import render_styled_table
from scripts.fpl import price_changes_service as svc
# Re-exported for callers and tests that import them from this module; the
# logic lives in the service, which the API reads too.
from scripts.fpl.price_changes_service import (  # noqa: F401
    change_state as _change_state,
    format_change as _format_change,
    format_momentum as _format_momentum,
    format_price as _format_price,
    get_classic_bootstrap_static,
    my_squad_codes as _my_squad_codes,
    price_frame as _build_price_data,
    progress_width as _progress_width,
)
from scripts.common.price_signals import POS_LETTER as _POS_LETTER  # noqa: F401


# ------------------------------------------------------------------
# CSS for price cards
# ------------------------------------------------------------------
def _price_card_css() -> str:
    return """
    <style>
    .price-cards-container { display: flex; flex-direction: column; gap: 4px; }
    .price-row {
        display: flex; align-items: center; gap: 8px;
        padding: 6px 10px; border-radius: 8px;
        color: #e0e0e0; font-size: 0.88rem;
    }
    .price-row-rise { background: #16213e; border-left: 3px solid #00ff87; }
    .price-row-fall { background: #16213e; border-left: 3px solid #ff4757; }
    .price-row-name { font-weight: 700; flex: 1; color: #e0e0e0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .price-row-meta { color: #9ca3af; font-size: 0.78rem; min-width: 48px; }
    .price-row-price { font-weight: 600; color: #e0e0e0; min-width: 58px; text-align: right; }
    .price-row-change {
        font-weight: 800; font-size: 0.8rem;
        padding: 2px 8px; border-radius: 10px; min-width: 60px; text-align: center;
    }
    .change-rise { background: rgba(0,255,135,0.2); color: #00ff87; }
    .change-fall { background: rgba(255,71,87,0.2); color: #ff4757; }
    /* Watchlist rows: a progress track plus the published figure. */
    .pc-track { flex: 1; height: 7px; border-radius: 4px; background: #0f1628; overflow: hidden; min-width: 70px; }
    .pc-fill { height: 100%; border-radius: 4px; }
    .pc-fill-rise { background: linear-gradient(90deg,#0b6b45,#00ff87); }
    .pc-fill-fall { background: linear-gradient(90deg,#7a1f28,#ff4757); }
    .pc-pct { font-weight: 800; font-size: 0.78rem; min-width: 56px; text-align: right; }
    .pc-mom { color: #9ca3af; font-size: 0.72rem; min-width: 64px; text-align: right; }
    .pc-flag { font-size: 0.68rem; padding: 1px 6px; border-radius: 8px;
               background: rgba(224,163,62,0.18); color: #e0a33e; font-weight: 700; }
    .pc-summary { display: flex; gap: 10px; margin-bottom: 10px; }
    .pc-stat { flex: 1; text-align: center; padding: 14px 10px; border-radius: 10px;
               background: linear-gradient(135deg,#1a1a2e 0%,#16213e 100%); border: 1px solid #333; }
    .pc-stat-val { font-size: 1.7em; font-weight: 800; }
    .pc-stat-lbl { color: #888; font-size: 0.8em; margin-top: 3px; }
    .no-changes-msg {
        text-align: center; padding: 20px; color: #9ca3af;
        background: #1a1a2e; border-radius: 8px; border: 1px solid #333;
    }
    </style>
    """


# ------------------------------------------------------------------
# Rendering
# ------------------------------------------------------------------
def _watchlist_html(rows: pd.DataFrame) -> str:
    """Rows of ``name | team/pos | price | progress bar | % | momentum``."""
    html = '<div class="price-cards-container">'
    for r in svc.watch_rows(rows):
        flag = ('<span class="pc-flag" title="%s">%s</span>' % (r["flag"]["title"], r["flag"]["text"])
                if r["flag"] else "")
        rising = r["rising"]
        html += (
            '<div class="price-row %s">'
            '<span class="price-row-name">%s</span>'
            '<span class="price-row-meta">%s &middot; %s</span>'
            '<span class="price-row-price">%s</span>'
            '<span class="pc-track"><span class="pc-fill %s" style="width:%.0f%%;"></span></span>'
            '<span class="pc-pct %s">%s</span>'
            '<span class="pc-mom">%s</span>%s'
            '</div>' % (
                "price-row-rise" if rising else "price-row-fall",
                r["name"], r["team"], r["pos"], r["price"],
                "pc-fill-rise" if rising else "pc-fill-fall", r["width"],
                "change-rise" if rising else "change-fall", r["pct_text"],
                r["momentum"], flag,
            )
        )
    return html + "</div>"


def _stats_html(stats) -> str:
    return ('<div class="pc-summary">' + "".join(
        '<div class="pc-stat"><div class="pc-stat-val" style="color:%s;">%s</div>'
        '<div class="pc-stat-lbl">%s</div></div>' % (c, v, l) for v, l, c in stats) + "</div>")


def _render_my_exposure(df: pd.DataFrame, squad_codes: set):
    """What tonight's changes do to *your* squad."""
    view = svc.exposure(df, squad_codes)
    if view is None:
        return
    st.subheader("Your Squad Tonight")
    st.markdown(_stats_html([(view["rising"], "of yours rising", "#00ff87"),
                             (view["falling"], "of yours falling", "#ff4757"),
                             (view["tracked"], "squad players tracked", "#e0e0e0")]),
                unsafe_allow_html=True)
    if view["near"].empty:
        st.markdown('<div class="no-changes-msg">FPL is not publishing '
                    'price-change progress for your squad.</div>', unsafe_allow_html=True)
    else:
        st.markdown(_watchlist_html(view["near"]), unsafe_allow_html=True)
    st.caption(
        "Your six closest to a change, nearest first — **not** only those past "
        "the threshold, which is what the two counts above mean. A **fall** takes "
        "0.1m off your squad value; a rise on a player you already own is free. "
        "Selling prices are not shown because FPL publishes them only to an "
        "authenticated request — see League Setup."
    )


def _render_value_tracker():
    """Squad value and money in the bank, per gameweek."""
    view = svc.value_history()
    if view is None:
        return
    hist, delta = view["history"], view["delta"]
    st.subheader("Your Team Value")
    st.markdown(_stats_html([
        ("£%.1fm" % view["value"], "squad value", "#e0e0e0"),
        ("£%.1fm" % view["bank"], "in the bank", "#e0e0e0"),
        ("%s£%.1fm" % ("+" if delta >= 0 else "", delta), "since GW%d" % view["first_gw"],
         "#00ff87" if delta >= 0 else "#ff4757")]), unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["event"], y=hist["Squad value"], name="Squad value",
        mode="lines+markers", line=dict(color="#00ff87", width=2),
        hovertemplate="GW%{x}<br>Squad value £%{y:.1f}m<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=hist["event"], y=hist["In the bank"], name="In the bank",
        mode="lines+markers", line=dict(color="#6CABDD", width=2, dash="dot"),
        hovertemplate="GW%{x}<br>Bank £%{y:.1f}m<extra></extra>"))
    fig.update_layout(
        height=260, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font=dict(color="#e0e0e0"), legend=dict(orientation="h", y=1.15, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(title="Gameweek", dtick=1, showgrid=False)
    fig.update_yaxes(title="£m", showgrid=True, gridcolor="#222")
    st.plotly_chart(fig, use_container_width=True)


def _render_watchlist(df: pd.DataFrame):
    """Who FPL's own model has closest to a change."""
    st.subheader("Closest to a Change")
    show_n = st.slider("How many to show", 5, 25, 10, key="pc_watch_n")
    view = svc.watchlist(df, show_n)
    if view is None:
        st.markdown('<div class="no-changes-msg">FPL is not publishing '
                    'price-change progress right now.</div>', unsafe_allow_html=True)
        return
    col1, col2 = st.columns(2)
    for col, key, title, empty in ((col1, "risers", "Heading for a rise", "Nobody rising."),
                                   (col2, "fallers", "Heading for a fall", "Nobody falling.")):
        with col:
            st.markdown("**%s**" % title)
            st.markdown(_watchlist_html(view[key]) if not view[key].empty
                        else '<div class="no-changes-msg">%s</div>' % empty,
                        unsafe_allow_html=True)
    st.caption(svc.watchlist_note(view["locked"], view["calibrating"]))


def _change_rows_html(rows: pd.DataFrame, rise: bool) -> str:
    html = '<div class="price-cards-container">'
    for _, row in rows.iterrows():
        html += (
            f'<div class="price-row price-row-{"rise" if rise else "fall"}">'
            f'<span class="price-row-name">{svc.display_of(row)}</span>'
            f'<span class="price-row-meta">{row["Team"]} · {row["Pos"]}</span>'
            f'<span class="price-row-price">{_format_price(row["now_cost"])}</span>'
            f'<span class="price-row-change change-{"rise" if rise else "fall"}">{_format_change(row["cost_change_event"])}</span>'
            f'</div>'
        )
    return html + "</div>"


def _render_gw_price_changes(df: pd.DataFrame):
    st.subheader("This Gameweek's Price Changes")
    st.markdown(_price_card_css(), unsafe_allow_html=True)
    view = svc.gw_changes(df)
    col1, col2 = st.columns(2)
    for col, key, title, rise in ((col1, "risers", "Risers", True), (col2, "fallers", "Fallers", False)):
        with col:
            st.markdown("**%s**" % title)
            if view[key].empty:
                st.markdown('<div class="no-changes-msg">No %s this gameweek yet</div>' % key,
                            unsafe_allow_html=True)
            else:
                st.markdown(_change_rows_html(view[key], rise), unsafe_allow_html=True)


def _render_season_movers(df: pd.DataFrame):
    st.subheader("Season Price Movers")
    view = svc.season_movers(df)
    col1, col2 = st.columns(2)
    for col, key, title, empty in ((col1, "risers", "Biggest Risers", "No season risers yet."),
                                   (col2, "fallers", "Biggest Fallers", "No season fallers yet.")):
        with col:
            if view[key].empty:
                st.info(empty)
            else:
                render_styled_table(view[key], title=title)


def _render_transfer_activity(df: pd.DataFrame):
    st.subheader("Transfer Activity (Price Pressure)")
    st.caption("Players with the highest net transfers are most likely to see price changes.")
    view = svc.transfer_activity(df)
    col1, col2 = st.columns(2)
    for col, key, title in ((col1, "in", "Most Transferred In"), (col2, "out", "Most Transferred Out")):
        with col:
            if view[key].empty:
                st.info("No transfer data available.")
            else:
                render_styled_table(view[key], title=title)


def show_price_changes_page():
    st.header("💰 Price Changes")
    df = _build_price_data()
    if df.empty:
        st.warning("Could not load player data. Try again in a bit.")
        return
    st.markdown(_price_card_css(), unsafe_allow_html=True)

    # **Ordered by what a manager can still act on.** Everything below the
    # watchlist reports changes that have already happened.
    _render_my_exposure(df, _my_squad_codes())
    _render_value_tracker()
    st.divider()
    _render_watchlist(df)
    st.divider()
    _render_gw_price_changes(df)
    st.divider()
    _render_season_movers(df)
    st.divider()
    _render_transfer_activity(df)
