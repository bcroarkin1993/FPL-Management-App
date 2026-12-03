"""The Draft Helper page: Rotowire's season Top 400 as a live draft board.

Everything it shows is computed by ``scripts/draft/draft_helper_service.py``,
which the React app reads too. What stays here is Streamlit's half: the
widgets, and the Taken / Mine sets in session state.
"""

import time

import pandas as pd
import streamlit as st

from scripts.common.error_helpers import get_logger
from scripts.common.scraping import start_club_news_prefetch, start_transfer_news_prefetch
from scripts.common.styled_tables import render_styled_table
from scripts.draft import draft_helper_service as svc
# Re-exported: the board's tests read these from the page.
from scripts.draft.draft_helper_service import (  # noqa: F401
    DEFAULT_SCAN_DEPTH as _DEFAULT_SCAN_DEPTH,
    SECONDS_PER_PLAYER as _SECONDS_PER_PLAYER,
    attach_draft_rank as _attach_draft_rank,
    fpl_draft_board as _fpl_draft_board,
    merge_risk as _merge_risk,
    player_key as _player_key,
)

_logger = get_logger("fpl_app.draft.draft_helper")

#: Where the last risk result is parked between reruns, so a cached read that
#: comes back empty (filtering, searching) cannot blank the board mid-draft.
_RISK_STATE_KEY = "draft_transfer_risk"


def _ensure_session():
    if "draft_taken_keys" not in st.session_state:
        st.session_state.draft_taken_keys = set()
    if "draft_mine_keys" not in st.session_state:
        st.session_state.draft_mine_keys = set()


def _banner(text: str) -> None:
    st.markdown(
        '<div style="background:linear-gradient(135deg,#37003c,#5a0060);padding:10px 16px;'
        'border-radius:8px;margin:0.5rem 0;color:#00ff87;font-weight:700;font-size:1.1rem;">'
        + text + '</div>',
        unsafe_allow_html=True,
    )


def _apply_transfer_risk(rankings: pd.DataFrame):
    """Discount season projections by the risk a player leaves the Premier League
    (and by incoming signings at his club and position) -- `svc.assess_risk`.

    The board previously ranked purely on projected output, which is how Ollie
    Watkins came to be a top-32 pick weeks before moving to Al-Hilal.
    """
    _banner('\U0001F6A8 Transfer Risk')
    c1, c2, c3 = st.columns([1.1, 1, 1.4])
    with c1:
        adjust = st.checkbox(
            "Adjust for transfer risk", value=True,
            help="Discount each player's season projection by how likely he is to "
                 "leave the Premier League, and how much of the season that would cost.",
        )
        adjust_minutes = st.checkbox(
            "Adjust for incoming signings", value=True,
            help="Discount players whose club is signing someone in their position. "
                 "Capped at 25%, so it separates similar players rather than "
                 "overriding quality.",
        )
    with c2:
        depth = int(st.number_input(
            "Scan depth", min_value=25, max_value=400, value=_DEFAULT_SCAN_DEPTH, step=25,
            help="How far down the board to check for transfer news.",
        ))

    pool = rankings.head(depth)
    pairs = svc.scan_pairs(rankings, depth)
    cached_n, missing_n = svc.news_cache(pairs)
    with c3:
        scan = st.button("\U0001F50D Scan transfer news", type="secondary")
        st.caption(svc.scan_caption(cached_n, len(pairs), missing_n))

    # Start warming the cache the moment the page opens, so the work is usually
    # already done by the time anyone presses the button.
    if missing_n and not scan:
        start_transfer_news_prefetch(pairs, label="draft_helper_%d" % depth)
    availability, pl_teams = _load_reference_data()
    if svc.clubs_missing(pl_teams) and not scan:
        start_club_news_prefetch(pl_teams, label="draft_helper_clubs")

    on_progress, progress = None, None
    if scan:
        progress = st.progress(0.0, text="Checking transfer news...")
        started = time.time()

        def on_progress(done, total, _player):
            frac = done / float(total) if total else 1.0
            if done:
                remaining = (time.time() - started) / done * (total - done)
                text = ("Checking transfer news... %d/%d \u00b7 about %ds left"
                        % (done, total, max(1, round(remaining))))
            else:
                text = "Checking transfer news... 0/%d" % total
            progress.progress(min(1.0, frac), text=text)

    risk = svc.assess_risk(pool, availability, pl_teams, scan=scan,
                           prior=st.session_state.get(_RISK_STATE_KEY),
                           progress=on_progress)
    if progress is not None:
        progress.empty()
    if risk["news_error"]:
        st.warning("Transfer news unavailable (%s). Rankings shown undiscounted."
                   % risk["news_error"])
    st.session_state[_RISK_STATE_KEY] = risk
    _render_arrivals(risk["arrivals"])

    result = svc.apply_risk(rankings, risk, adjust=adjust,
                            adjust_minutes=adjust_minutes, missing_n=missing_n)
    kind, text = result["message"]
    getattr(st, kind)(text)
    return result["board"], result["has_risk"]


def _render_arrivals(arrivals) -> None:
    """The signings the model believes are happening (`svc.arrivals_table`).

    Shown whether or not the discount is switched on: knowing a club has just
    bought a striker is useful in its own right, and it is the only way to see
    *why* an incumbent slipped down the board.
    """
    show = svc.arrivals_table(arrivals)
    if show is None:
        return
    with st.expander("\U0001F6EC Incoming signings (%d)" % len(show), expanded=False):
        st.caption(svc.ARRIVALS_CAPTION)
        render_styled_table(show, max_height=400)


def _load_reference_data():
    return svc.load_reference_data()


def show_draft_helper_page():
    """
    Draft Helper — Season-long Top 400 board with in-place selection.

    - Loads rankings via get_rotowire_player_projections(config.ROTOWIRE_SEASON_RANKINGS_URL, limit=400)
    - Lets you mark players as Taken (any team) and Mine (your picks)
    - Persists selections with st.session_state
    - Filters to show only available (default) or all, with search and position filter
    """
    # Dark theme CSS for Draft Helper
    st.markdown("""
    <style>
    /* Draft Helper dark theme */
    .draft-title {
        background: linear-gradient(135deg, #37003c, #5a0060);
        padding: 16px 20px; border-radius: 10px; margin-bottom: 0.5rem;
    }
    .draft-title h2 { color: #00ff87; margin: 0; font-size: 1.5rem; }
    .draft-title p { color: rgba(255,255,255,0.8); margin: 4px 0 0 0; font-size: 0.9rem; }
    .draft-summary {
        background: #1a1a2e; border: 1px solid #333; border-radius: 8px;
        padding: 12px 16px; color: #e0e0e0; margin-top: 0.5rem;
    }
    .draft-summary .num { color: #00ff87; font-weight: 700; }
    </style>
    <div class="draft-title">
        <h2>🧠 Draft Helper — Season Rankings</h2>
        <p>Mark draftees as <strong>Taken</strong> or <strong>Mine</strong> to keep your live board clean during the draft.</p>
    </div>
    """, unsafe_allow_html=True)

    _ensure_session()
    try:
        rankings = svc.load_rankings()
    except LookupError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Failed to load season rankings: {e}")
        return

    # Discount the board by transfer risk before anything is ranked or displayed.
    rankings, has_risk = _apply_transfer_risk(rankings)

    # FPL's own board beside ours, its delta against the order on screen.
    rankings = svc.with_fpl_rank(rankings)
    rankings = svc.mark(rankings, st.session_state.draft_taken_keys,
                        st.session_state.draft_mine_keys)

    # --- Controls ---
    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
    with c1:
        search = st.text_input("Search player", "")
    with c2:
        pos_options = sorted([p for p in rankings["Position"].dropna().unique().tolist() if p != ""])
        pos_filter = st.multiselect("Filter positions", pos_options, default=[])
    with c3:
        show_only_available = st.checkbox("Show only available", value=True)
    with c4:
        if st.button("Reset Board", type="secondary"):
            st.session_state.draft_taken_keys = set()
            st.session_state.draft_mine_keys = set()
            st.rerun()

    df = svc.filter_board(rankings, search, pos_filter, show_only_available)
    df, display_cols = svc.board_view(df, has_risk)

    _banner('📋 Rankings')
    st.caption("Tip: Uncheck **Show only available** if you need to mark players as taken.")

    edited = st.data_editor(
        df[display_cols],
        key="draft_editor",
        hide_index=True,
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", help="Overall Rank", disabled=True),
            "Player": st.column_config.TextColumn("Player", disabled=True),
            "Team": st.column_config.TextColumn("Team", disabled=True),
            "Position": st.column_config.TextColumn("Position", disabled=True),
            "Points": st.column_config.NumberColumn(
                "Points", help="Rotowire projected season points, undiscounted", disabled=True),
            "RW Rank": st.column_config.NumberColumn(
                "RW Rank", help="Rotowire's original overall rank", disabled=True),
            "FPL Rank": st.column_config.NumberColumn(
                "FPL Rank",
                help="FPL's own draft_rank — the order absent managers' picks are "
                     "auto-made in when they have set no watchlist. Blank means FPL "
                     "has not ranked him, not that he is unranked by us.",
                disabled=True),
            "Δ": st.column_config.NumberColumn(
                "Δ", format="%+d",
                help="FPL Rank minus this board's rank. Positive means we rate him "
                     "higher than FPL does, so he may last longer in the draft than "
                     "his value suggests. Note FPL's rank leans on last season's "
                     "points, so it systematically buries promoted-club players — "
                     "measured 2026-09-24, the five largest positive deltas were all "
                     "Coventry and Ipswich defenders. Read a big gap as a difference "
                     "in method before reading it as an edge.",
                disabled=True),
            "Adj Points": st.column_config.NumberColumn(
                "Adj Points", help="Season points after the transfer-risk discount", disabled=True),
            "Risk": st.column_config.NumberColumn(
                "Risk", format="%d%%",
                help="Chance he leaves the Premier League, weighted by destination",
                disabled=True),
            "Transfer Note": st.column_config.TextColumn(
                "Transfer Note", help="Destination and how many outlets report it", disabled=True),
            "PP/90": st.column_config.NumberColumn("PP/90", disabled=True),
            "Pos Rank": st.column_config.NumberColumn("Pos Rank", disabled=True),
            "Taken": st.column_config.CheckboxColumn("Taken"),
            "Mine": st.column_config.CheckboxColumn("Mine"),
        },
    )

    # Save changes (only touches rows currently visible/edited)
    save_col, mine_col = st.columns([1, 2])
    with save_col:
        if st.button("💾 Save Changes", type="primary"):
            # Map edited rows back to session-state sets using their keys
            # Rebuild keys for the edited subset (since edited has no 'key' col)
            edited_keys = (
                edited[["Player", "Team", "Position"]]
                .assign(key=lambda x: x.apply(_player_key, axis=1))
                .merge(
                    edited[["Taken", "Mine"]],
                    left_index=True, right_index=True
                )
            )
            # Update session sets
            for _, row in edited_keys.iterrows():
                k = row["key"]
                if bool(row["Taken"]):
                    st.session_state.draft_taken_keys.add(k)
                else:
                    st.session_state.draft_taken_keys.discard(k)

                if bool(row["Mine"]):
                    st.session_state.draft_mine_keys.add(k)
                else:
                    st.session_state.draft_mine_keys.discard(k)

            st.success("Board updated.")
            st.rerun()

    with mine_col:
        with st.expander("📋 My Picks (selected as Mine)"):
            mine_df = svc.my_picks(rankings, st.session_state.draft_mine_keys)
            render_styled_table(mine_df)

    counts = svc.summary(rankings, st.session_state.draft_taken_keys)
    total_players, taken, available = counts["total"], counts["taken"], counts["available"]
    st.markdown(
        f'<div class="draft-summary">'
        f'<span class="num">{available}</span> Available &nbsp;&bull;&nbsp; '
        f'<span class="num">{taken}</span> Taken &nbsp;&bull;&nbsp; '
        f'<span class="num">{total_players}</span> Total'
        f'</div>',
        unsafe_allow_html=True,
    )
