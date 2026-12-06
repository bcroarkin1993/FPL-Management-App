"""Availability: transfer news, market odds and injuries on one page.

These are the same question asked in the two halves of the calendar — *will this
player be on the pitch to score me points* — and which half you are in decides
which answer matters.  While a window is open a squad can lose a player outright;
once every window has shut, the only thing that can take him away is his body.

So the tabs reorder themselves: Tracker leads while any window is open, Injuries
leads when none is.  The banner says which, because nothing in the app used to.
``transfer_exposure`` quietly returns 0 once the calendar is spent, and a page
with the transfer feature switched off looked exactly like a page where nobody
was at risk.

Note the two windows do not close together.  On 2026-09-04 the English window has
been shut for three days and the Saudi one runs for another five weeks — the gap
that let Ollie Watkins be sold out of a squad five gameweeks into a season whose
window had "closed".
"""

import pandas as pd  # noqa: F401
import streamlit as st

from scripts.common.styled_tables import render_styled_table
from scripts.fpl import availability_service as svc
# Re-exported for callers and tests that patch them on this module.
from scripts.fpl.availability_service import (  # noqa: F401
    _age_text,
    _parse_published,
    _tier_label,
    get_fpl_availability_df,
    get_player_odds_ladder,
    get_transfer_news,
    get_transfer_odds_index,
    transfer_news_cache_status,
)
from scripts.fpl.injuries import render_injuries_tab
from scripts.common.error_helpers import get_logger

_logger = get_logger("fpl_app.availability")
_SECONDS_PER_PLAYER = svc.SECONDS_PER_PLAYER
_TIER_LABELS = svc.TIER_LABELS


@st.cache_data(ttl=600)
def _load_pool():
    return svc.load_pool()


def _render_window_banner():
    """State of every window, and how long is left. Returns True if any is open."""
    view = svc.window_view()
    bg, border = ("#052e16", "#00ff87") if view["open"] else ("#2a1215", "#ff6b6b")
    parts = ["%s %s" % ("🟢" if kind == "open" else "🔴", text) for kind, text in view["parts"]]
    st.markdown(
        '<div style="background:%s;border-left:4px solid %s;padding:12px 16px;'
        'border-radius:4px;margin-bottom:16px;color:#e0e0e0;">'
        '<strong style="color:#ffffff;">%s</strong>'
        '<br><small style="opacity:0.85;">%s</small></div>'
        % (bg, border, view["headline"], " &nbsp;·&nbsp; ".join(parts)),
        unsafe_allow_html=True,
    )
    return view["open"]


def render_headlines_tab(news_df):
    """Reverse-chronological feed of everything the news scan has cached."""
    st.caption(
        "Every transfer headline in the cache, newest first. Tiers come from the "
        "same classifier that drives the risk score, so what you read here is "
        "what the model read."
    )
    feed = svc.headline_feed(news_df)
    if feed is None:
        st.info("No headlines cached yet. Use **Scan transfer news** on the Tracker tab.")
        return
    if feed.empty:
        st.info("Nothing in the cache carries a transfer signal right now.")
        return
    c1, c2, c3 = st.columns([1, 1, 2])
    tiers = [t[1] for t in _TIER_LABELS]
    tier_sel = c1.multiselect("Tier", tiers, default=tiers, key="hl_tier")
    clubs = sorted(c for c in feed["Club"].unique() if c)
    club_sel = c2.multiselect("Club", clubs, default=None, key="hl_club")
    query = c3.text_input("Search headlines", key="hl_q").strip().lower()
    feed = svc.filter_feed(feed, tier_sel, club_sel, query)
    st.caption("%d headlines" % len(feed))
    for _, item in feed.head(120).iterrows():
        colour = item["Colour"]
        link = item["Headline"]
        if item["URL"]:
            link = '<a href="%s" target="_blank" style="color:#e0e0e0;text-decoration:none;">%s</a>' % (
                item["URL"], item["Headline"])
        st.markdown(
            '<div style="background:#1a1a2e;border-left:3px solid %s;padding:8px 12px;'
            'margin-bottom:6px;border-radius:4px;color:#e0e0e0;">'
            '<span style="background:%s;color:#0b0b16;font-weight:700;font-size:11px;'
            'padding:1px 6px;border-radius:3px;">%s</span> '
            '<strong style="color:#ffffff;">%s</strong> '
            '<span style="color:#9aa0b4;">%s</span><br>%s'
            '<br><small style="color:#9aa0b4;">%s · %s</small></div>'
            % (colour, colour, item["Tier"], item["Player"], item["Club"],
               link, item["Source"], item["Age"]),
            unsafe_allow_html=True,
        )


def _render_ladder(player, slug):
    """Destination ladder for one player, fetched only when asked for: an
    expander's body runs whether or not it is open, so the network is
    touched only behind a button."""
    if not slug:
        st.caption("No market published for this player.")
        return
    view = svc.ladder_view(player, slug)
    if view is None:
        if st.button("Load destination odds", key="ladder_%s" % slug):
            with st.spinner("Fetching destination odds…"):
                get_player_odds_ladder(player, slug=slug)
            st.rerun()
        return
    st.caption(
        "%s Quote is **%s** (%d days old) · book overround %.0f%% · "
        "shares are *given that he moves*, not odds of moving."
        % (view["icon"], view["band"], view["age_days"], view["overround"])
    )
    for entry in view["groups"]:
        bar = "█" * max(1, int(round(entry["Probability"] * 20)))
        st.markdown(
            '<div style="color:#e0e0e0;font-family:monospace;">'
            '%-22s <span style="color:#00ff87;">%s</span> %.0f%%</div>'
            % (entry["Destination"][:22], bar, 100 * entry["Probability"]),
            unsafe_allow_html=True,
        )
        for member in entry.get("Members", []):
            st.markdown(
                '<div style="color:#9aa0b4;font-family:monospace;padding-left:22px;">'
                '└ %s — %s (%.0f%% raw)</div>'
                % (member["Destination"], member["Fractional"] or "—", 100 * member["Implied"]),
                unsafe_allow_html=True,
            )


def render_tracker_tab(pool, odds_index, pl_teams):
    """The board: who might leave, how likely, and where to."""
    pairs = svc.scan_pairs(pool, odds_index)
    cached_n, missing_n = transfer_news_cache_status(pairs)
    c1, c2 = st.columns([1, 3])
    scan = c1.button("🔍 Scan transfer news", key="trk_scan")
    c2.caption(
        "%d of %d players cached. A scan fetches the missing %d (~%ds)."
        % (cached_n, len(pairs), missing_n, max(1, int(missing_n * _SECONDS_PER_PLAYER)))
    )
    if scan and pairs:
        bar = st.progress(0.0, text="Fetching transfer news…")

        def _on_progress(done, total, player):
            bar.progress(min(1.0, done / float(total or 1)),
                         text="Fetching transfer news… %s (%d/%d)" % (player, done, total))

        news_df = get_transfer_news(tuple(pairs), force_refresh=True, progress=_on_progress)
        bar.empty()
    else:
        news_df = get_transfer_news(tuple(pairs), cached_only=True)
    st.session_state["availability_news_df"] = news_df

    view = svc.board_view(pool, news_df, odds_index, pl_teams)
    if view["table"] is None:
        if view["reason"] == "empty" and missing_n:
            st.info("Nothing cached yet — press **Scan transfer news** to fill the board.")
        else:
            st.success("No transfer activity found for any player right now.")
        return
    render_styled_table(view["table"], positive_color_cols=["Leaves PL %", "Importance"], max_height=520)
    st.caption(
        "**Leaves PL %** is the chance he leaves the Premier League this window: "
        "the news model blended with the bookmakers, their price discounted by how "
        "old the quote is. **Bookmaker %** is that price before the discount. "
        "**Sources** counts outlets reporting a bid or more. A move FPL has "
        "confirmed overrides both."
    )
    if not view["evidence"]:
        st.caption("Nothing unresolved to explain — every move on the board is "
                   "already confirmed in the FPL data.")
        return
    st.markdown("#### Evidence")
    st.caption("Players still in play. Confirmed departures are settled and sit "
               "in the table above.")
    for ev in view["evidence"]:
        label = "%s · %s — %d%%" % (ev["display"], ev["team"], round(100 * ev["risk"]))
        with st.expander(label, expanded=False):
            st.markdown("**%s**" % ev["note"])
            if ev["market"]:
                st.caption(ev["market"])
            _render_ladder(ev["player"], ev["slug"])


def show_availability_page():
    st.title("🚦 Availability")
    st.caption("Transfer news, market odds and injuries — everything that decides "
               "whether a player is yours to pick next week.")
    window_open = _render_window_banner()
    pool, pl_teams = _load_pool()
    odds_index = get_transfer_odds_index()
    headlines = "📰 Headlines"
    tracker = "📈 Tracker"
    injuries = "🏥 Injuries"
    # Whichever question the calendar makes urgent goes first.
    order = ([tracker, headlines, injuries] if window_open
             else [injuries, tracker, headlines])
    tabs = dict(zip(order, st.tabs(order)))
    with tabs[tracker]:
        render_tracker_tab(pool, odds_index, pl_teams)
    with tabs[headlines]:
        render_headlines_tab(st.session_state.get("availability_news_df"))
    with tabs[injuries]:
        render_injuries_tab(key_prefix="avail_inj")
