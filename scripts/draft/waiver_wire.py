# waiver_wire.py
import os
import re
import requests
import numpy as np
import pandas as pd
import streamlit as st
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime

import config
from openai import OpenAI
from scripts.common.injury_helpers import (
    ABSENCE_FROM_NEWS,
    OUT_OF_SQUAD_STATUSES,
    absence_estimate,
    estimate_games_to_miss,
)
from scripts.common.projection_engine import DEPUTY_MAX_START_RATE
from scripts.common.error_helpers import get_logger

_logger = get_logger("fpl_app.draft.waiver_wire")

from scripts.common.utils import (
    get_current_gameweek,
    merge_fpl_players_and_projections,
    get_league_player_ownership,
    get_league_entries,
    get_fpl_player_mapping,
    get_rotowire_player_projections,
    pull_fpl_player_stats,
    normalize_fpl_players_to_rotowire_schema,
    normalize_rotowire_players,
    _bootstrap_teams_df,
    _norm_text,
    TEAM_FULL_TO_SHORT
)
from scripts.common.fpl_draft_api import (
    get_league_element_states,
    get_draft_transaction_window,
    get_league_waiver_order,
    ELEMENT_STATE_LOCKED,
    ELEMENT_STATE_AVAILABLE,
    ELEMENT_STATE_OWNED,
    TRANSACTION_MODE_FREE_AGENCY,
)
from scripts.common.claim_value import (
    HORIZON_GWS,
    MIN_FLOOR_POOL,
    LANE_HOLD,
    LANE_RENT,
    recommended_lane,
    release_cost as _release_cost,
    rental_gain,
    waiver_floors,
)
from scripts.common.waiver_priority import (
    BAND_CONTESTED,
    BAND_LIKELY,
    BAND_LONG_SHOT,
    claim_outlook,
    expected_gone_before,
    expected_taken_at_position,
    managers_ahead,
    my_waiver_pick,
    rank_claim_plan,
)
from scripts.common.display_names import (
    attach_display_names,
    display_of,
    display_series,
)
from scripts.common.player_matching import canonical_normalize
from scripts.common.text_helpers import (compact_html, format_deadline_stamp,
                                         format_time_until)
from scripts.common.styled_tables import render_styled_table
from scripts.common.transfer_sanity import (horizon_column, horizon_points,
                                             sanity_check_suggestion)
from scripts.common.analytics import (
    gameweek_deadlines,
    compute_player_scores,
    compute_dynamic_alpha,
    compute_healthy_form,
    compute_positional_depth,
    compute_transfer_urgency,
    blend_multi_gw_projections,
    positional_rank,
    dampen_form_by_starts,
    merge_season_projections,
    merge_ffp_single_gw_data,
    enrich_reference_with_projections,
    numeric_col,
    attach_reference_ids,
)
from scripts.common.scraping import get_ffp_feed, get_rotowire_season_rankings, render_ffp_status

# ---------------------------
# SUGGESTION VIEW
# ---------------------------


# ---------------------------------------------------------------
# The claim engine lives in `waiver_core`; this module renders it.
# Re-exported here because `trade_analyzer` and `classic/transfers`
# import several of these by name, and the tests patch others.
# ---------------------------------------------------------------
from scripts.common.return_watch import (
    BAND_CLEARED,
    BAND_IMMINENT,
    BAND_WATCH,
    RUNG_PRESEASON,
    RUNG_PRIOR,
    RUNG_THIS,
    claim_phrase,
    return_phrase,
    role_phrase,
)
from scripts.draft import waiver_service as svc
from scripts.draft.waiver_core import (
    BOARD_NO_PROJECTIONS,
    WaiverDataUnavailable,
    best_claim,
    build_waiver_board,
    search_board,
    POSITION_CODE_TO_LABEL,
    POSITION_LABEL_TO_CODE,
    RENTAL_MIN_GAIN,
    _HORIZON_GWS,
    _IDENTITY_COLS,
    _POS_NUM_TO_LETTER,
    _POS_WORD_TO_LETTER,
    _add_fdr_and_form,
    _add_injury_data,
    _align_roster_player_names_to_projections,
    _attach_display_names,
    _attach_minutes_dependency,
    _availability_multiplier,
    _available_from_projections,
    _avg_fdr_by_short_name,
    _avg_fdr_for_team,
    _build_floor_context,
    _build_rationale,
    _build_suggestion,
    _build_waiver_context,
    _claim_points_rate,
    _codes_in_state,
    _compute_keep_score,
    _compute_transfer_suggestions,
    _compute_waiver_score,
    _display_names,
    _display_of,
    _element_history_df,
    _enforce_rw_schema_fpl,
    _enforce_rw_schema_proj,
    _ensure_team_col,
    _estimate_games_to_miss,
    _fetch_all_transactions,
    _flatten_owned_names,
    _format_availability,
    _load_bootstrap,
    _load_future_fixtures,
    _locked_rotowire_names,
    _min_max_norm,
    _names_for_codes,
    _next_waiver_deadline,
    _prepare_proj_for_merge,
    _roster_injury_factor,
    _sanity_check_suggestion,
    _series_to_short_team,
    _team_id_by_short,
    _teams_map_short,
    _to_position_letter,
    _waiver_claim_stats,
    return_watch,
)



def _filter_by_position(df, labels):
    """Rows at the selected positions. Empty selection means empty board.

    Frames on this page carry either the short codes analytics groups on
    (``G/D/M/F``) or the long ones the Draft API publishes (``GK/DEF/MID/FWD``),
    depending on which merge produced them, so both are accepted. Matching only
    one silently drops every row -- the same mismatch that once had every team
    in the Power Rankings scoring exactly 50.
    """
    if df is None or df.empty or "Position" not in df.columns:
        return df
    wanted = {POSITION_LABEL_TO_CODE[l] for l in (labels or []) if l in POSITION_LABEL_TO_CODE}
    if not wanted:
        return df.iloc[0:0]
    if len(wanted) == len(POSITION_LABEL_TO_CODE):
        return df
    pos = df["Position"].astype(str).str.upper().str.strip()
    pos = pos.map(lambda p: POSITION_LABEL_TO_CODE.get(p, p))
    return df[pos.isin(wanted)]

# "Best per position" is the compact view the page shipped with: the single
# strongest move at each position. The rest scan the whole roster against the
# whole available pool.
#
# **It is no longer the default, because it hides moves worth making.** It tries
# only the 2 weakest roster players against the 5 best available at each
# position and then emits *one* move per position, so a second good move at a
# position someone has already claimed simply disappears -- and disappears
# silently, since a player who was never evaluated produces no debug row and so
# reads exactly like one that was evaluated and rejected. Measured on the live
# GW9 pool it showed 2 moves where the full scan found 5, dropping ones worth
# +0.92, +0.79 and +0.17 points per gameweek.
#
# The default is "Top 10": the full roster against the full pool, ordered by
# expected points gained, capped so the list stays readable. The cap is a
# display limit, not a search limit -- `total_found` reports what the scan
# actually found, so a truncated list says so.
SUGGESTION_VIEW_BEST_PER_POS = "Best per position"
SUGGESTION_VIEW_DEFAULT = "Top 10"
SUGGESTION_VIEW_OPTIONS = [
    SUGGESTION_VIEW_BEST_PER_POS,
    "Top 5",
    SUGGESTION_VIEW_DEFAULT,
    "All improvements",
]
SUGGESTION_VIEW_LIMITS = {"Top 5": 5, "Top 10": 10}

# How long you intend to hold the player you claim. **This is the control the
# page never had, and its absence was the bug.** `Transfer Score` is
# `alpha * 1GW + (1 - alpha) * ROS`, which is a fixed, hidden choice of horizon
# applied to every move -- and therefore optimal for neither of the two
# transactions a manager actually makes.
#
# Measured live at GW10, ranking the same available midfielders on points over
# an explicit horizon: 1GW gives Madueke, Estevao, Guimaraes; 6GW gives Ayari,
# Bobb, Madueke. `Transfer Score` behaved like the 6GW end, which is why the
# highest-projected available player in the game was suggested nowhere.
HOLD_RENT = "Just this week"
HOLD_BOTH = "Both"
HOLD_KEEP = "Rest of season"
HOLD_OPTIONS = [HOLD_BOTH, HOLD_RENT, HOLD_KEEP]
HOLD_DEFAULT = HOLD_BOTH


# ---------------------------
# FPL API READS
# ---------------------------








# ---------------------------
# HARDENING HELPERS
# ---------------------------






# ---------------------------
# FEATURE ENGINEERING
# ---------------------------






# ---------------------------
# OWNERSHIP / AVAILABLES
# ---------------------------













# ---------------------------
# DRAFT CAPITAL (OPTIONAL)
# ---------------------------


# ---------------------------
# SCORING
# ---------------------------




# ---------------------------
# INJURY HELPERS
# ---------------------------









# ---------------------------
# INJURY DATA PIPELINE
# ---------------------------



# ---------------------------
# TRANSFER SUGGESTIONS
# ---------------------------















def _render_depth_card(depth_map: Dict):
    """Render a compact horizontal positional depth summary."""
    pos_labels = {'G': 'GK', 'D': 'DEF', 'M': 'MID', 'F': 'FWD'}
    level_colors = {'Critical': '#dc3545', 'Low': '#ff9800', 'Adequate': '#4ecca3'}

    items_html = []
    for pos_code in ['G', 'D', 'M', 'F']:
        depth = depth_map.get(pos_code)
        if depth is None or depth.total == 0:
            continue
        label = pos_labels.get(pos_code, pos_code)
        color = level_colors.get(depth.depth_level, '#888')
        # Three-state dots, uniform color from depth level
        # Use inline CSS circles for consistent sizing
        dot_full = (f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                    f'background:{color};margin:0 1px;vertical-align:middle;"></span>')
        dot_half = (f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                    f'background:linear-gradient(90deg,{color} 50%,transparent 50%);'
                    f'border:1.5px solid {color};box-sizing:border-box;'
                    f'margin:0 1px;vertical-align:middle;"></span>')
        dot_empty = (f'<span style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                     f'border:1.5px solid {color};box-sizing:border-box;'
                     f'margin:0 1px;vertical-align:middle;"></span>')
        dots_html = (dot_full * depth.healthy) + (dot_half * depth.doubtful) + (dot_empty * depth.injured)
        # Count doubtful as 0.5
        effective = depth.healthy + depth.doubtful * 0.5
        count_str = f"{effective:g}/{depth.total}"
        level_text = depth.depth_level if depth.depth_level != "Adequate" else ""
        level_span = (
            f'<span style="color:{color};font-weight:bold;font-size:0.8em;margin-left:4px;">'
            f'{level_text}</span>' if level_text else ""
        )
        items_html.append(
            f'<div style="display:flex;align-items:center;gap:6px;">'
            f'<span style="font-weight:bold;color:#e0e0e0;">{label}</span>'
            f'<span style="color:#aaa;font-size:0.85em;">{count_str}</span>'
            f'<span style="display:inline-flex;align-items:center;">{dots_html}</span>'
            f'{level_span}'
            f'</div>'
        )

    if items_html:
        card = (
            '<div style="border:1px solid #444;border-radius:8px;padding:10px 16px;margin-bottom:10px;'
            'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);color:#e0e0e0;'
            'display:flex;align-items:center;gap:24px;flex-wrap:wrap;">'
            '<span style="font-weight:bold;font-size:0.9em;color:#aaa;">Squad Depth</span>'
            + ''.join(items_html)
            + '</div>'
        )
        st.markdown(card, unsafe_allow_html=True)


#: How a claim's reachability reads on a card. The wording is deliberately about
#: the *queue*, not about the player: "Long shot" is a statement that managers
#: ahead of you want this position, never that the player is bad.
_OUTLOOK_STYLE = {
    BAND_LIKELY: ("Likely yours", "#1a472a", "#4ecca3"),
    BAND_CONTESTED: ("Contested", "#4a3a12", "#f0c040"),
    BAND_LONG_SHOT: ("Long shot", "#4a1f1f", "#ff8080"),
}


def _outlook_pill(band: str) -> str:
    """Badge for a claim's reachability, or "" when the outlook is unknown.

    An unknown outlook renders nothing rather than a neutral badge: the waiver
    order or the power rankings being unavailable is not a finding about this
    player, and a grey "Unknown" pill on every card is noise.
    """
    style = _OUTLOOK_STYLE.get(band)
    if not style:
        return ""
    label, bg, fg = style
    return (f'<span style="background:{bg};color:{fg};padding:3px 10px;border-radius:12px;'
            f'font-size:0.8em;font-weight:bold;margin-left:8px;">{label}</span>')


def _bold(text: str) -> str:
    """The service's **bold** as HTML, for the cards drawn as markup."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def _render_waiver_queue(order: List[Dict], my_entry_id, stats: Optional[Dict] = None,
                         free_agency: bool = False):
    """The league's waiver order, with this manager's slot marked
    (`svc.queue_summary`). Which *teams* pick ahead of you is what makes a
    contested target predictable."""
    q = svc.queue_summary(order, my_entry_id, stats, free_agency)
    if not q:
        return
    with st.expander(q["title"], expanded=False):
        rows = []
        for row in q["rows"]:
            colour = "#4ecca3" if row["mine"] else "#e0e0e0"
            marker = " &larr; you" if row["mine"] else ""
            rows.append(f'<div style="padding:4px 10px;color:{colour};">'
                        f'<b>{row["pick"]}.</b> {row["team"]}{marker}</div>')
        st.markdown(compact_html(
            '<div style="background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            'border:1px solid #333;border-radius:10px;padding:10px;color:#e0e0e0;">'
            + "".join(rows) + '</div>'
        ), unsafe_allow_html=True)
        st.caption(q["caption"])
        if q["stats_line"]:
            st.caption(q["stats_line"])


def _render_claim_plan(suggestions: List[Dict], free_agency: bool = False,
                       lane: str = LANE_HOLD, lane_label: str = ""):
    """The priority-ordered list of claims to submit, one per lane
    (`svc.claim_plan`). A long shot at the top is free: only a success costs
    your slot."""
    plan = svc.claim_plan(suggestions, lane, free_agency, lane_label)
    if not plan:
        return
    with st.expander(plan["title"], expanded=False):
        st.caption(plan["caption"])
        rows = []
        for row in plan["rows"]:
            tag = f' <span style="color:#888;">({row["outlook"]})</span>' if row["outlook"] else ""
            rows.append(
                f'<div style="padding:5px 10px;color:#e0e0e0;">'
                f'<b>{row["priority"]}.</b> Drop {row["drop"]} '
                f'&rarr; claim <b>{row["add"]}</b> ({row["add_team"]}){tag}</div>'
            )
        st.markdown(compact_html(
            '<div style="background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            'border:1px solid #333;border-radius:10px;padding:10px;">'
            + "".join(rows) + '</div>'
        ), unsafe_allow_html=True)


#: Band -> (label, background, text colour). Ordered by how much the manager
#: has to infer, not by how good the player is.
_RETURN_BAND_STYLE = {
    BAND_CLEARED: ("Cleared to play", "#1a472a", "#4ecca3"),
    BAND_IMMINENT: ("Return date set", "#4a3a12", "#f0c040"),
    BAND_WATCH: ("No return date", "#2a2a3e", "#9aa0b4"),
}

_RETURN_RUNG_LABEL = {
    RUNG_THIS: "this season",
    RUNG_PRIOR: "last full season",
    RUNG_PRESEASON: "Rotowire preseason",
}


def _render_returning_section(board, limit=None):
    """Claimable players returning from a spell out, ranked by pedigree.

    This section exists because the rest of the page **cannot see these
    players**. The available pool is built from Rotowire's weekly table, and a
    man who has not played is not in it -- so a returning elite asset is not
    ranked low here, he is absent. Measured live: William Saliba read 0 points,
    0 starts and `ep_next` 0.0 while FPL had already cleared him to play, and a
    rival spent waiver priority 1 on him.

    Two rendering rules are deliberate:

    * **Ranked, not thresholded.** An absolute top-decile bar empties the board
      -- the percentile is against established starters, where a top-decile
      defender is worth 6.97 points a start, so a returning player's realistic
      ceiling is ~0.78.
    * **Never sorted against the Hold or Rent lanes.** Those carry points per
      gameweek; this carries a percentile. Two numbers that look alike and are
      not comparable is the cross-currency mistake `rank_claim_plan` already
      records.
    """
    data = svc.returning_cards(board, limit=limit)
    frame = data["frame"]

    st.subheader("Returning from injury")
    st.caption(
        "Players who are **not playing now** but were productive regulars in "
        "their last full season -- and who you could still claim. Nothing else "
        "on this page can see them: the board above is built from Rotowire's "
        "weekly projections, and a player who has not featured is not in it. "
        "Ordered by **when you have to claim**, not by when he returns \u2014 the "
        "better a player is, the earlier the rest of the league takes him."
    )
    for note in data["notes"]:
        (st.warning if note["kind"] == "warning" else st.caption)(note["text"])

    if not data["cards"]:
        # An empty board is the ordinary state and the notes say why. Rendering
        # nothing would read as "nobody" when it may mean "could not check".
        if not data["notes"]:
            st.info("No claimable player is returning from a spell out with the "
                    "pedigree to be worth a claim.")
        return frame

    urgency_colours = {"overdue": "#ff8080", "now": "#f0c040", "later": "#4ecca3"}
    html_cards = []
    for c in data["cards"]:
        _label, bg, fg = _RETURN_BAND_STYLE.get(c["band"], ("", "#2a2a3e", "#9aa0b4"))
        # One joined string: an empty fragment on a line of its own would end
        # the HTML block and print the closing tag as text.
        detail = " &middot; ".join(_bold(b) for b in c["detail"])
        html_cards.append(
            '<div style="padding:8px 12px;border-bottom:1px solid #2a2a3e;">'
            '<div style="display:flex;justify-content:space-between;'
            'align-items:center;gap:10px;">'
            '<div style="color:#e0e0e0;">'
            '<b>%s</b> <span style="color:#9aa0b4;">%s &middot; %s</span>'
            '</div>'
            '<div style="display:flex;align-items:center;gap:8px;">'
            '<span style="background:%s;color:%s;padding:2px 8px;'
            'border-radius:10px;font-size:0.78em;white-space:nowrap;">%s</span>'
            '<span style="color:#9aa0b4;font-size:0.82em;white-space:nowrap;">'
            'top %d%%</span>'
            '<span style="color:%s;font-weight:600;white-space:nowrap;">%s</span>'
            '</div></div>'
            '<div style="color:#9aa0b4;font-size:0.85em;margin-top:3px;">%s</div>'
            '</div>' % (c["player"], c["team"], c["position"], bg, fg, c["band_label"],
                        c["top_pct"], urgency_colours[c["urgency_tone"]], c["urgency"],
                        detail))
    st.markdown(compact_html(
        '<div style="background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
        'border:1px solid #333;border-radius:10px;overflow:hidden;">'
        + "".join(html_cards) + '</div>'
    ), unsafe_allow_html=True)

    with st.expander("How this is worked out", expanded=False):
        # Built by concatenation rather than %-formatting: this text is full of
        # literal percent signs, and one unescaped `%` in a `%`-formatted
        # string is a crash at render time rather than a typo.
        gate = "%.0f%%" % (100 * config.RETURN_WATCH_MIN_ROLE)
        st.markdown(
            "**Pedigree is a rate; whether he gets his place back is a "
            "separate test.**\n\n"
            "- *How good he is* \u2014 FPL points per start, taken from the "
            "most recent season that actually describes him: this season where "
            "he has started enough for the number to mean something, otherwise "
            "his last full season, otherwise Rotowire's preseason rate. Shown "
            "as a percentile against **established starters** at his position, "
            "so \u201ctop 20%\u201d means the top 20% of players who actually "
            "play.\n"
            "- *Whether he walks back in* \u2014 the share of that season he "
            "started, which must clear " + gate + ". It is a gate rather than a "
            "multiplier: a player injured in GW3 has started few of this "
            "season's gameweeks, and folding that in would read him as a fringe "
            "player when the absence itself is the reason.\n"
            "- **Where this season has already answered it, this season wins.** "
            "A player who is *fit* and still not starting is not a returning "
            "asset, however good he was last year \u2014 so once he has a full "
            "match's minutes or three appearances, his current start share is "
            "the one that counts. Only a player who is currently out, or who "
            "has barely featured at all, keeps his old role.\n"
            "- *Cleared to play* means FPL rates him fully available while he "
            "still has not featured \u2014 the strongest signal here, and the "
            "one no projection source has caught up with yet.\n\n"
            "Players who have left the league are excluded, which matters more "
            "than it sounds: `status` is the same letter for a loan, a transfer "
            "and an injury, so it is read off the news text."
        )
    return frame


def _render_transfer_suggestions(
    suggestions: List[Dict],
    current_gw: int = 0,
    total_found: Optional[int] = None,
    free_agency: bool = False,
    waiver_gw: Optional[int] = None,
):
    """Render suggestion cards using styled HTML.

    The subheader and view controls are rendered by the caller (they have to
    exist before the suggestions are computed), so this draws cards only.

    Args:
        total_found: how many moves the search turned up before the view limit
            was applied — surfaced so a truncated list says so.
        free_agency: whether adds process immediately. These cards carry no
            reachability badge in that window (see `_build_waiver_context`), so
            the caption has to say why they are all simply available — and name
            the one exception, which is that a player dropped this week is locked
            until the next waiver round and cannot be picked up as a free agent.
        waiver_gw: the gameweek whose waiver round a locked player enters.
    """
    if not suggestions:
        st.info("No beneficial transfers found. Your roster looks strong at all positions.")
        return

    st.caption(svc.suggestions_note(suggestions, total_found, free_agency, waiver_gw))
    pos_labels = svc.POS_LABELS
    mgw_label = svc.mgw_label(current_gw)

    # **Two lanes, drawn as two sections.** They answer different questions and
    # their gain figures are different quantities -- the hold lane's is points
    # per gameweek, the rental lane's is total points over the window -- so a
    # single merged list would be the cross-position percentile mistake one level
    # up: two numbers that look alike and are not comparable.
    _lanes = svc.lanes(suggestions)
    _hold, _rent = _lanes[LANE_HOLD], _lanes[LANE_RENT]

    for _lane_items, _lane in ((_hold, LANE_HOLD), (_rent, LANE_RENT)):
        if not _lane_items:
            continue
        if _hold and _rent:
            if _lane == LANE_HOLD:
                st.markdown("##### 📌 Hold — rest-of-season upgrades")
                st.caption(
                    "Ranked on durable value, so a player with a thin season "
                    "behind him ranks low here even when he is this week's best "
                    "play. That is what the rental lane below is for.")
            else:
                st.markdown("##### ⚡ Rent — just this week")
                st.caption(
                    "Ranked on **this gameweek's** projection, and charged only "
                    "for the player you release: the one you claim goes back on "
                    "the wire next week, so his own future never enters. "
                    "**Release cost** is what dropping your player actually costs "
                    "once the wire's replacement is counted — at or near zero "
                    "means someone of his standard is claimable at that position, "
                    "so the rental is close to free. The two lanes can want the "
                    "same roster slot, so treat them as alternatives rather than "
                    "a combined plan.")
        _render_suggestion_cards(_lane_items, pos_labels, mgw_label)


def _render_suggestion_cards(suggestions, pos_labels, mgw_label):
    """The cards for one lane. Split out of `_render_transfer_suggestions` so the
    two lanes can carry their own heading and caption without duplicating 120
    lines of card HTML."""
    for sug in suggestions:
        c = svc.suggestion_card(sug, mgw_label)
        urgency_html = ""
        if c["urgency"] == "URGENT":
            urgency_html = ('<span style="background:#dc3545;color:#fff;padding:3px 10px;border-radius:12px;'
                            'font-size:0.8em;font-weight:bold;margin-left:8px;">URGENT</span>')
        elif c["urgency"] == "LOW DEPTH":
            urgency_html = ('<span style="background:#ff9800;color:#fff;padding:3px 10px;border-radius:12px;'
                            'font-size:0.8em;font-weight:bold;margin-left:8px;">LOW DEPTH</span>')
        # An unknown outlook renders "" -- hence `compact_html` below: an empty
        # fragment on a line of its own dumps the closing </div> as text.
        outlook_html = _outlook_pill(c["outlook"]["band"]) if c["outlook"] else ""
        outlook_note = (f'<div style="color:#888;font-size:0.78em;margin-top:4px;">'
                        f'{c["outlook_reason"]}</div>' if c["outlook_reason"] else "")
        no_proj = '<span style="color:#e67e22;">No proj</span>'
        d, a_ = c["drop"], c["add"]
        drop_proj_str = f"{d['proj']:.1f} pts" if d["proj"] is not None else no_proj
        add_proj_str = f"{a_['proj']:.1f} pts" if a_["proj"] is not None else no_proj
        blocker_html = ""
        if c["blocker"]:
            tone = "#8ab4f8" if c["blocker"]["firm"] else "#e0a33e"
            blocker_html = (f'<div style="color:{tone};font-size:0.78em;margin-top:4px;">'
                            f'{c["blocker"]["text"]}</div>')
        thin_html = (f'<div style="color:#e0a33e;font-size:0.78em;margin-top:4px;">'
                     f'&#9888; {c["thin"]}</div>' if c["thin"] else "")
        release_html = (f'<div style="color:#8ab4f8;font-size:0.78em;margin-top:4px;">'
                        f'{c["release"]["text"]}</div>' if c["release"] else "")
        drop_mgw_str = f" &bull; {mgw_label}: {d['mgw']:.1f}" if d["mgw"] else ""
        add_mgw_str = f" &bull; {mgw_label}: {a_['mgw']:.1f}" if a_["mgw"] else ""

        card_html = f"""
        <div style="border: 1px solid #444; border-radius: 10px; padding: 16px; margin-bottom: 12px;
                    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);">
            <div style="display: flex; justify-content: space-between; margin-bottom: 10px;">
                <div>
                    <span style="background: #0f3460; color: #e0e0e0; padding: 3px 12px; border-radius: 12px;
                                 font-size: 0.85em; font-weight: bold;">{c['position']}</span>{urgency_html}{outlook_html}
                </div>
                <span title="{c['badge_title']}" style="background: #1a472a; color: #4ecca3; padding: 3px 12px;
                             border-radius: 12px; font-size: 0.85em; font-weight: bold;">{c['badge']}</span>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="flex: 1;">
                    <div style="color: #e74c3c; font-weight: bold; font-size: 0.8em; margin-bottom: 2px;">DROP</div>
                    <div style="color: #e0e0e0; font-weight: bold;">{d['player']} ({d['team']})</div>
                    <div style="color: #999; font-size: 0.85em;">
                        Keep: {d['value']} &bull; GW: {drop_proj_str}{drop_mgw_str} &bull;
                        Season: {d['season_pts']} pts &bull; {d['injury']}
                    </div>
                </div>
                <div style="color: #888; font-size: 1.5em; padding: 0 16px;">&rarr;</div>
                <div style="flex: 1; text-align: right;">
                    <div style="color: #4ecca3; font-weight: bold; font-size: 0.8em; margin-bottom: 2px;">ADD</div>
                    <div style="color: #e0e0e0; font-weight: bold;">{a_['player']} ({a_['team']})</div>
                    <div style="color: #999; font-size: 0.85em;">
                        Score: {a_['value']} &bull; GW: {add_proj_str}{add_mgw_str} &bull;
                        Season: {a_['season_pts']} pts &bull; Form: {a_['form']} &bull; {a_['injury']}
                    </div>
                </div>
            </div>
            <div style="color: #aaa; font-size: 0.82em; font-style: italic; border-top: 1px solid #333;
                        padding-top: 6px;">{c['rationale']}</div>{blocker_html}{thin_html}{release_html}{outlook_note}
        </div>
        """
        st.markdown(compact_html(card_html), unsafe_allow_html=True)


# ---------------------------
# SCORING
# ---------------------------



def _render_transfer_debug(debug_rows: List[Dict]):
    """Render a collapsed Transfer Analysis expander showing why each position did/didn't fire."""
    dbg = svc.debug_summary(debug_rows)
    if not dbg:
        return
    with st.expander("Transfer Analysis", expanded=False):
        st.caption(
            "Shows how each position was evaluated. "
            "Gap = best available adj. score − worst roster adj. score. "
            "Adj. score = raw score × injury multiplier. "
            "🚫 = passed score threshold but vetoed by sanity check (ADD worse on raw metrics)."
        )
        if dbg["locked_excluded"]:
            st.caption(
                f"🔒 {dbg['locked_excluded']} locked player(s) were excluded from consideration — "
                "they were recently dropped or added and only become claimable at the "
                "next waiver deadline."
            )
        if dbg["unavailable_excluded"]:
            st.caption(
                f"🚑 {dbg['unavailable_excluded']} player(s) were excluded as unable to play — "
                "injured, suspended or unavailable, so they cannot be scored "
                "against anyone this gameweek."
            )
        st.caption(
            "A player missing from the lists below was **never evaluated**, "
            "which is not the same as rejected. The *Best per position* view "
            "tries only your 2 weakest players at each position against the 5 "
            "best available and shows one move per position; every other view "
            "searches the whole roster against the whole pool."
        )
        for sec in dbg["sections"]:
            if sec["skipped"] is not None:
                st.markdown(f"**{sec['label']}** — skipped ({sec['skipped']})")
            elif not sec["lines"]:
                st.markdown(f"**{sec['label']}** — no comparisons evaluated")
            else:
                st.markdown(f"**{sec['label']}**\n" + "\n\n".join(sec["lines"]))


# ---------------------------
# AZURE OPENAI (OPTIONAL)
# ---------------------------


# ---------------------------
# TRANSFER ACTIVITY
# ---------------------------





def _build_transfer_activity_summary(transactions_df, team_names, player_map=None):
    """Moved to `svc.activity_summary`; kept for callers that read it here."""
    return svc.activity_summary(transactions_df, team_names)


_build_transfer_history_table = svc.activity_history


def _render_transfer_activity_chart(summary_df: pd.DataFrame):
    """Render a stacked bar chart of transfer activity by team."""
    import plotly.graph_objects as go

    if summary_df.empty:
        st.info("No transfer activity data available.")
        return

    fig = go.Figure()

    # Add Free Transfers bar
    fig.add_trace(go.Bar(
        name='Free Transfers',
        x=summary_df['Team'],
        y=summary_df['Free Transfers'],
        marker_color='#4ecca3',
        text=summary_df['Free Transfers'],
        textposition='inside',
    ))

    # Add Accepted Waivers bar
    fig.add_trace(go.Bar(
        name='Accepted Waivers',
        x=summary_df['Team'],
        y=summary_df['Accepted Waivers'],
        marker_color='#0f3460',
        text=summary_df['Accepted Waivers'],
        textposition='inside',
    ))

    fig.update_layout(
        barmode='stack',
        title='Transfer Activity by Team',
        xaxis_title='Team',
        yaxis_title='Number of Transfers',
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1
        ),
        height=400,
        margin=dict(t=80, b=80),
    )

    # Rotate x-axis labels if many teams
    if len(summary_df) > 6:
        fig.update_xaxes(tickangle=45)

    st.plotly_chart(fig, use_container_width=True)


# ---------------------------
# TRANSACTION WINDOW BANNER
# ---------------------------



def _render_transaction_window(window: Dict[str, Any], locked_count: int,
                               waiver_order: Optional[List[Dict]] = None,
                               my_entry_id=None):
    """Render the current waiver / free-agency state as a compact card row.

    Free agency and waivers are different windows with different rules: during free
    agency an available player can be taken immediately, whereas locked players are
    only claimable once the next waiver round processes. Which window is open
    decides whether a suggestion is actionable today, so it belongs on the page.
    """
    cards = svc.window_cards(window, locked_count, waiver_order, my_entry_id)
    if not cards:
        return
    colours = {"green": "#4ecca3", "blue": "#3498db", "orange": "#ff9800", "purple": "#9b7fd4"}

    def _card(c) -> str:
        return (
            '<div style="flex:1;text-align:center;padding:14px 12px;color:#e0e0e0;'
            'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
            'border:1px solid #333;border-radius:10px;margin:0 6px;">'
            f'<div style="font-size:1.3em;margin-bottom:4px;color:#e0e0e0;">{c["icon"]}</div>'
            f'<div style="color:{colours[c["tone"]]};font-size:1.05em;font-weight:bold;">{c["value"]}</div>'
            f'<div style="color:#e0e0e0;font-size:0.85em;margin-top:4px;">{c["label"]}</div>'
            f'<div style="color:#888;font-size:0.75em;margin-top:2px;">{c["note"]}</div>'
            '</div>'
        )

    st.markdown('<div style="display:flex;margin-bottom:1rem;">'
                + "".join(_card(c) for c in cards) + '</div>',
                unsafe_allow_html=True)


# ---------------------------
# PAGE
# ---------------------------

def show_waiver_wire_page():
    st.header("🔁 Waiver Wire Assistant")
    st.caption("Blends weekly projections, recent form, fixture difficulty, and injury status to suggest transfers.")

    # Placeholder for the transaction banner and suggestion cards (filled later)
    window_container = st.container()
    suggestion_container = st.container()

    # --- League state, read once (see `svc.page_context`) ---
    ctx = svc.page_context(config.FPL_DRAFT_LEAGUE_ID)
    if ctx["ownership_error"]:
        st.error(f"Unable to load league ownership: {ctx['ownership_error']}")
    ownership = ctx["ownership"]
    transaction_window, waiver_order = ctx["window"], ctx["order"]
    locked_count, my_entry_id = ctx["locked_count"], ctx["my_entry_id"]
    _free_agency, _waiver_gw = ctx["free_agency"], ctx["waiver_gw"]

    with window_container:
        _render_transaction_window(transaction_window, locked_count,
                                   waiver_order, my_entry_id)
        _render_waiver_queue(waiver_order, my_entry_id, ctx["claim_stats"],
                             free_agency=_free_agency)

    # Suggestion view controls. They render inside the suggestion container at the
    # top of the page, but have to be *created* here — before the search runs —
    # because they are what the search is parameterised on.
    with suggestion_container:
        st.subheader("Transfer Suggestions")
        _ctl_view, _ctl_hold, _ctl_pos = st.columns([1, 1, 2])
        with _ctl_hold:
            sugg_hold = st.selectbox(
                "Hold for",
                options=HOLD_OPTIONS,
                index=HOLD_OPTIONS.index(HOLD_DEFAULT),
                help="A waiver claim is two different decisions and they rank "
                     "players differently. 'Rest of season' is the durable "
                     "upgrade. 'Just this week' is a rental: it ranks on this "
                     "gameweek's projection and charges you only for the player "
                     "you release, since the one you claim goes back on the wire "
                     "next week. A rental is cheap when the player you drop is "
                     "one the wire can replace.",
            )
        with _ctl_view:
            sugg_view = st.selectbox(
                "Show",
                options=SUGGESTION_VIEW_OPTIONS,
                index=SUGGESTION_VIEW_OPTIONS.index(SUGGESTION_VIEW_DEFAULT),
                help="These views search your whole roster against the entire "
                     "available pool, ordered by expected points gained. No "
                     "player is added or dropped twice, so the list is a set of "
                     "moves you can all make. 'Best per position' is the "
                     "narrow view: it tries only your 2 weakest players at each "
                     "position against the 5 best available and shows one move "
                     "per position, so it does hide moves worth making.",
            )
        with _ctl_pos:
            sugg_pos_labels = st.multiselect(
                "Suggest for positions",
                options=list(POSITION_LABEL_TO_CODE.keys()),
                default=list(POSITION_LABEL_TO_CODE.keys()),
                help="Limit suggestions to the positions you actually want to change.",
            )
    sugg_positions = [
        POSITION_LABEL_TO_CODE[lbl] for lbl in (sugg_pos_labels or [])
        if lbl in POSITION_LABEL_TO_CODE
    ]
    sugg_lanes = {
        HOLD_RENT: (LANE_RENT,),
        HOLD_KEEP: (LANE_HOLD,),
    }.get(sugg_hold, (LANE_HOLD, LANE_RENT))

    team_options = [(o["id"], o["label"]) for o in svc.team_options(ownership)]
    default_idx = svc.default_team_index(svc.team_options(ownership))

    if team_options:
        choice_label = st.selectbox(
            "Your Team",
            options=[label for _, label in team_options],
            index=default_idx
        )
        my_team_id = next(tid for tid, label in team_options if label == choice_label)
        my_team = ownership.get(my_team_id, {})
    else:
        st.info("No teams found in league ownership data.")
        my_team = {}
        my_team_id = None

    # Controls
    with st.expander("Filters", expanded=False):
        colA, colB, colC = st.columns(3)
        # Distinct from the "Suggest for positions" control by the suggestion cards:
        # this one filters the available-players table further down the page.
        pos_filter = colA.multiselect("Positions (available players table)",
                                      ["G", "D", "M", "F"], default=["G", "D", "M", "F"])
        lookahead = int(colB.number_input("Upcoming GWs to average FDR", min_value=1, max_value=8, value=config.UPCOMING_WEEKS_DEFAULT))
        form_weeks = int(colC.number_input("Form lookback GWs", min_value=1, max_value=5, value=config.FORM_LOOKBACK_WEEKS))

        hide_locked = st.checkbox(
            "Hide locked players",
            value=False,
            help="Locked players were recently dropped or added and cannot be picked up "
                 "until the next waiver deadline. They are never suggested as transfers, "
                 "but are shown by default so you can plan your waiver claims.",
        )

        st.caption("Scores use positional percentiles (0-1) against the full FPL pool. "
                   "A score of 0.85 = top 15% at this position. Weights auto-adjust by gameweek.")

    # Quick visibility
    _n_owned = svc.owned_name_count(ownership)
    st.caption(f"Ownership snapshot: {_n_owned} owned player names found.")
    if _n_owned == 0:
        st.info(
            "No owned players detected. If the season hasn't started or the API returns no element owners, this is expected.")

    # Projections & FPL stats
    # ---------------------------------------------------------------
    # THE BOARD
    # ---------------------------------------------------------------
    # The scored pools, the reference pool and the claim contexts, assembled
    # once by `waiver_core` and cached on primitives. The search controls above
    # are deliberately *not* part of that cache key: changing a position filter
    # re-searches this board rather than rebuilding it, which is what makes a
    # widget interaction cheap. The Draft My Week strip reads the same board,
    # so the two surfaces cannot disagree about the best claim.
    board = build_waiver_board(
        config.FPL_DRAFT_LEAGUE_ID, my_team_id,
        entry_id=my_entry_id, lookahead=lookahead, form_weeks=form_weeks,
    )

    # The engine reports; the page renders. `st.stop()` belongs here and
    # nowhere else -- it ends *this* script run, and a library that can call it
    # can end a page it has never heard of.
    for _severity, _message in board.notes:
        {"error": st.error, "info": st.info}.get(_severity, st.warning)(_message)

    if board.status == BOARD_NO_PROJECTIONS:
        st.stop()
    if not board.ok:
        # A real fault, as opposed to "nothing published yet": show what the
        # engine was looking at. Diagnostics for whoever debugs this.
        try:
            st.caption("**Projections columns:** " + ", ".join(list(board.projections.columns)))
            st.dataframe(board.projections.head(5), use_container_width=True)
            owned_names = _flatten_owned_names(board.ownership)
            st.caption(f"**Sample owned (FPL) names (first 10 of {len(owned_names)}):** {owned_names[:10]}")
        except Exception:
            pass
        st.stop()

    current_gw = board.current_gw
    # Copied because the page mutates these below (it recomputes scores on a
    # position-filtered view), and the board may be shared with another caller
    # inside this rerun.
    avail_all = board.available.copy()
    my_roster = board.roster.copy()
    fpl_stats = board.reference
    depth_map = board.depth_map

    render_ffp_status(board.ffp, current_gw)

    suggestions, debug_rows, total_found = search_board(
        board,
        positions=sugg_positions,
        lanes=sugg_lanes,
        compact=(sugg_view == SUGGESTION_VIEW_BEST_PER_POS),
        limit=SUGGESTION_VIEW_LIMITS.get(sugg_view),
    )

    # --- RENDER: Suggestion cards at top ---
    with suggestion_container:
        if not sugg_positions:
            st.info("Select at least one position above to see transfer suggestions.")
        else:
            _render_transfer_suggestions(
                suggestions, current_gw=current_gw, total_found=total_found,
                free_agency=_free_agency, waiver_gw=_waiver_gw,
            )
            _render_claim_plan(suggestions, free_agency=_free_agency,
                               lane=LANE_HOLD, lane_label="rest of season")
            _render_claim_plan(suggestions, free_agency=_free_agency,
                               lane=LANE_RENT, lane_label="just this week")
        _render_transfer_debug(debug_rows)

    st.markdown("---")

    # ---------------------------
    # RETURNING FROM INJURY
    # ---------------------------
    # Below the suggestions rather than above: those are moves to make now,
    # this is a player to get in before the rest of the league notices. It is
    # guarded on its own because it reads a second data source (prior-season
    # history) -- a failure there must cost this section, not the page.
    try:
        _render_returning_section(board)
    except Exception:
        _logger.warning("Returning-from-injury section failed", exc_info=True)
        st.caption("The returning-player watch could not be built this time.")

    st.markdown("---")

    # ---------------------------
    # MY ROSTER SECTION (with depth card)
    # ---------------------------
    roster_show = svc.roster_table(board)
    if roster_show is not None:
        st.subheader(f"Your Squad — {my_team.get('team_name', '(unknown)')}")
        if depth_map:
            _render_depth_card(depth_map)
        render_styled_table(
            roster_show,
            col_formats=svc.ROSTER_FORMATS,
            positive_color_cols=["1GW", "ROS", "Keep Score"],
        )

    else:
        st.subheader(f"Your Squad — {my_team.get('team_name', '(unknown)')}")
        st.info("No roster data available for this team.")

    st.markdown("---")

    # ---------------------------
    # AVAILABLE PLAYERS SECTION
    # ---------------------------
    # Waiver Score for available players (apply position filter for display)
    _display_avail = svc.available_table(board, pos_filter, hide_locked, _waiver_gw)

    st.subheader("Available Players (ranked)")
    _avail_pos_labels = st.multiselect(
        "Positions",
        options=list(POSITION_LABEL_TO_CODE.keys()),
        default=list(POSITION_LABEL_TO_CODE.keys()),
        key="waiver_avail_positions",
        help="Narrow the board to the positions you are actually shopping for. "
             "Ranking is unaffected — these are the same scores, filtered.",
    )
    _total_avail = len(_display_avail)
    _display_avail = _filter_by_position(_display_avail, _avail_pos_labels)

    if _display_avail.empty:
        st.info(
            "No available players at "
            f"{', '.join(_avail_pos_labels) if _avail_pos_labels else 'the selected positions'}."
            if _avail_pos_labels else "Select at least one position to see the board."
        )
    else:
        st.caption(svc.available_caption(_display_avail, _total_avail))

        render_styled_table(
            svc.available_display(_display_avail),
            col_formats=svc.AVAILABLE_FORMATS,
            positive_color_cols=["1GW", "ROS", "Transfer Score"],
            max_height=500,
        )

    # ---------------------------
    # TRANSFER ACTIVITY SECTION
    # ---------------------------
    st.divider()
    st.header("📊 League Transfer Activity")

    activity = svc.transfer_activity(config.FPL_DRAFT_LEAGUE_ID)

    if activity is None:
        st.info("No transaction data available for this league.")
    else:
        summary_df = activity["summary"]
        total_free = activity["totals"]["free"]
        total_waivers = activity["totals"]["accepted"]
        total_failed = activity["totals"]["failed"]

        def _stat_card(label, value, color, icon):
            return (
                f'<div style="flex:1;text-align:center;padding:16px 12px;background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);'
                f'border:1px solid #333;border-radius:10px;margin:0 6px;">'
                f'<div style="font-size:1.4em;margin-bottom:4px;">{icon}</div>'
                f'<div style="color:{color};font-size:1.8em;font-weight:bold;">{value}</div>'
                f'<div style="color:#888;font-size:0.85em;margin-top:4px;">{label}</div>'
                f'</div>'
            )

        cards_html = (
            '<div style="display:flex;margin-bottom:1rem;">'
            + _stat_card("Free Transfers", total_free, "#4ecca3", "🔄")
            + _stat_card("Accepted Waivers", total_waivers, "#3498db", "✅")
            + _stat_card("Failed Waivers", total_failed, "#e74c3c", "❌")
            + '</div>'
        )
        st.markdown(cards_html, unsafe_allow_html=True)

        # Render the stacked bar chart
        _render_transfer_activity_chart(summary_df)

        # Build and display transfer history table
        st.subheader("Transfer History")

        history_df = activity["history"]

        # Filters for the history table
        with st.expander("Filter History", expanded=False):
            filter_col1, filter_col2, filter_col3 = st.columns(3)

            # Team filter
            all_teams = ['All'] + sorted(history_df['Team'].unique().tolist())
            selected_team = filter_col1.selectbox("Team", all_teams, key="history_team_filter")

            # Type filter
            all_types = ['All'] + sorted(history_df['Type'].unique().tolist())
            selected_type = filter_col2.selectbox("Type", all_types, key="history_type_filter")

            # Result filter
            all_results = ['All'] + sorted(history_df['Result'].unique().tolist())
            selected_result = filter_col3.selectbox("Result", all_results, key="history_result_filter")

        # Apply filters
        filtered_history = history_df.copy()
        if selected_team != 'All':
            filtered_history = filtered_history[filtered_history['Team'] == selected_team]
        if selected_type != 'All':
            filtered_history = filtered_history[filtered_history['Type'] == selected_type]
        if selected_result != 'All':
            filtered_history = filtered_history[filtered_history['Result'] == selected_result]

        render_styled_table(filtered_history.reset_index(drop=True), max_height=400)
