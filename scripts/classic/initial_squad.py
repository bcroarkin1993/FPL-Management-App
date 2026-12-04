"""
Classic FPL - Initial Squad Optimizer

Builds a season-opening 15-man squad (before GW1) using PuLP ILP, blending:
- Season value:  literal preseason Rotowire Season Rankings, as points per GW
- Week 1 value:  GW1 Rotowire + FFP blended projection x start likelihood,
                 reusing the app's exact 1GW methodology via compute_player_scores()
- Fixtures:      a small multiplier on the opening slate, not a headline term

The optimizer's objective is denominated in **expected points per gameweek**,
not percentiles. That distinction decides the whole squad, because Classic has a
budget: a premium out-projects a mid-price player by ~20% in points, but as a
positional percentile can rank *below* one (percentile has no headroom above
1.0). Optimizing percentiles makes every premium bad value, leaves money in the
bank, and parks real cash on the bench. Percentiles are still shown — they read
far better than raw points — but nothing optimizes on them.

Unlike Wildcard/Free Hit, this intentionally does NOT use ROS/Transfer/Keep
Score — those are diluted by live-season signals (form, starts, multi-GW
FFP data) that don't exist yet before GW1. See CLAUDE.md's "Transfer Scoring
Model" section for why ROS is a poor fit here.

Captaincy is baked into the objective (not just assigned post-hoc): a
season-pedigree-heavy CapPts is rewarded for whichever starter the solver
designates captain, giving it a real incentive to *acquire* one standout option
rather than several merely-good players. In points currency that bonus is worth
what the armband is actually worth — a doubled score — rather than a rounding
error on a percentile.
"""

import pandas as pd
import streamlit as st

import config
from scripts.classic import initial_squad_service as svc
# Re-exported for callers and tests that import them from the page.
from scripts.classic.initial_squad_service import (  # noqa: F401
    CAPTAIN_BONUS_WEIGHT,
    CAPTAIN_EFFECTIVE_MULTIPLIER,
    CAPTAIN_MULTIPLIER,
    CAPTAIN_SEASON_WEIGHT,
    DEFAULT_BENCH_WEIGHT,
    DEFAULT_W_OPENING,
    DEFAULT_W_SEASON,
    FIXTURE_TILT,
    GWS_PER_SEASON,
    NEUTRAL_FDR,
    UNRANKED_FLOOR_FRACTION,
    _apply_eligibility_filters,
    _build_full_player_pool,
    _compute_scores,
    _display_rows,
    _drop_dead_weight,
    _format_money,
    _positional_color_ratios,
    _source_status_row,
)
from scripts.common.error_helpers import get_logger, show_api_error
from scripts.common.fixture_helpers import style_fixture_difficulty
from scripts.common.scraping import FFP_POINTS_PREDICTOR_URL
from scripts.common.styled_tables import render_styled_table
from scripts.common.utils import get_current_gameweek

_logger = get_logger("fpl_app.initial_squad")
_SCORE_COL_FORMATS = svc.SCORE_COL_FORMATS


def _score_card(label: str, value: str, accent: str = "#00ff87") -> str:
    return (
        f'<div style="border:1px solid #333;border-radius:10px;padding:16px;'
        f'background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);text-align:center;">'
        f'<div style="color:#9ca3af;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:0.5px;margin-bottom:6px;">{label}</div>'
        f'<div style="color:{accent};font-size:22px;font-weight:700;">{value}</div>'
        f'</div>'
    )


# Streamlit widgets own their value via session_state, so binding two sliders
# together means writing the partner's key in an on_change callback -- which
# runs before the rerun that redraws it.
_W_SEASON_KEY = "isq_w_season_pct"
_W_OPENING_KEY = "isq_w_opening_pct"


def _init_weight_state() -> None:
    """Seed the weight sliders once per session."""
    if _W_SEASON_KEY not in st.session_state:
        st.session_state[_W_SEASON_KEY] = int(round(DEFAULT_W_SEASON * 100))
    if _W_OPENING_KEY not in st.session_state:
        st.session_state[_W_OPENING_KEY] = int(round(DEFAULT_W_OPENING * 100))


def _sync_weight_from_season() -> None:
    st.session_state[_W_OPENING_KEY] = 100 - st.session_state[_W_SEASON_KEY]


def _sync_weight_from_opening() -> None:
    st.session_state[_W_SEASON_KEY] = 100 - st.session_state[_W_OPENING_KEY]


def _data_source_urls():
    """Where every input to this page comes from.

    The two Rotowire articles are editable: neither slug is auto-discoverable
    the way weekly rankings articles are, so both are pinned in config and
    re-pinned each preseason. The season URL used to be uneditable, which meant
    a stale slug could only be fixed by editing config.py — and because a failed
    fetch degrades to an empty frame, the page looked identical either way.

    FFP is a published Google Sheet on a fixed address, so it is shown as a
    link rather than an input: there is nothing to re-point each season.
    """
    with st.expander("Data URLs", expanded=False):
        st.caption(
            "Three feeds build this squad: Rotowire's season-long Top 400 and "
            "GW1 rankings, plus FFP for start likelihood and its own GW1 "
            "projection. The Rotowire article slugs aren't auto-discoverable, "
            "so update them here each preseason."
        )
        season_url = st.text_input(
            "Season rankings article URL",
            value=config.ROTOWIRE_SEASON_RANKINGS_URL or "",
            placeholder="https://www.rotowire.com/soccer/article/...",
            help="Rotowire's 'Top 400 for the season' article — drives season-long value.",
        )
        gw1_url = st.text_input(
            "GW1 rankings article URL",
            value=config.ROTOWIRE_GW1_URL or "",
            placeholder="https://www.rotowire.com/soccer/article/...",
            help="Rotowire's GW1 'best picks' article — drives the Week 1 projection.",
        )
        st.markdown(
            "**Fantasy Football Pundit** — start likelihood and a second GW1 "
            f"projection · [open the Points Predictor]({FFP_POINTS_PREDICTOR_URL})"
        )
        st.caption(
            "Read from FFP's own site (its published spreadsheet is the fallback), "
            "so there is no URL to update here."
        )
    return season_url.strip(), gw1_url.strip()


def _data_source_urls():
    """Where every input to this page comes from.

    The two Rotowire articles are editable: neither slug is auto-discoverable
    the way weekly rankings articles are, so both are pinned in config and
    re-pinned each preseason. The season URL used to be uneditable, which meant
    a stale slug could only be fixed by editing config.py — and because a failed
    fetch degrades to an empty frame, the page looked identical either way.

    FFP is a published Google Sheet on a fixed address, so it is shown as a
    link rather than an input: there is nothing to re-point each season.
    """
    with st.expander("Data URLs", expanded=False):
        st.caption(
            "Three feeds build this squad: Rotowire's season-long Top 400 and "
            "GW1 rankings, plus FFP for start likelihood and its own GW1 "
            "projection. The Rotowire article slugs aren't auto-discoverable, "
            "so update them here each preseason."
        )
        season_url = st.text_input(
            "Season rankings article URL",
            value=config.ROTOWIRE_SEASON_RANKINGS_URL or "",
            placeholder="https://www.rotowire.com/soccer/article/...",
            help="Rotowire's 'Top 400 for the season' article — drives season-long value.",
        )
        gw1_url = st.text_input(
            "GW1 rankings article URL",
            value=config.ROTOWIRE_GW1_URL or "",
            placeholder="https://www.rotowire.com/soccer/article/...",
            help="Rotowire's GW1 'best picks' article — drives the Week 1 projection.",
        )
        st.markdown(
            "**Fantasy Football Pundit** — start likelihood and a second GW1 "
            f"projection · [open the Points Predictor]({FFP_POINTS_PREDICTOR_URL})"
        )
        st.caption(
            "Read from FFP's own site (its published spreadsheet is the fallback), "
            "so there is no URL to update here."
        )
    return season_url.strip(), gw1_url.strip()


def _render_source_status(rows: list) -> None:
    """Render the Data Sources status table.

    Match rate is the headline number here. A name-based merge that silently
    misses is the quietest bug in this app -- unmatched players fall back to a
    neutral default, so the #2 asset in the game can score as exactly average
    with nothing on screen to suggest anything went wrong.
    """
    if not rows:
        return
    st.markdown("##### Data Sources")
    render_styled_table(pd.DataFrame(rows))
    warning = svc.degraded_warning([r["Source"] for r in rows if r["Status"].startswith("🔴")])
    if warning:
        st.warning(warning)


def _render_table(frame, ratios):
    render_styled_table(
        frame,
        col_formats=_SCORE_COL_FORMATS,
        positive_color_cols=["Exp Pts/GW"],
        color_values={"Exp Pts/GW": ratios} if ratios else None,
        color_range_overrides={"Exp Pts/GW": (0.0, 1.0)} if ratios else None,
    )


# ---------------------------
# MAIN PAGE
# ---------------------------

def show_initial_squad_optimizer_page():
    st.title("🆕 Initial Squad Optimizer")
    st.caption(
        f"Build your season-opening 15-man squad by trading **season-long value "
        f"({DEFAULT_W_SEASON:.0%})** against a **fast start ({DEFAULT_W_OPENING:.0%})** "
        "— the latter combining the GW1 projection with opening-fixture ease. "
        "Players are ranked by expected points per gameweek, so a premium has to "
        "out-score its price tag, and captaincy is part of that maths rather than "
        "assigned after the fact."
    )

    current_gw = get_current_gameweek() or 1

    st.markdown("### Settings")
    col1, col2, col3 = st.columns(3)
    with col1:
        budget = st.number_input(
            "Total Budget (£m)", min_value=80.0, max_value=120.0,
            value=100.0, step=0.1, format="%.1f",
        )
    with col2:
        horizon = st.slider(
            "Opening Fixture Horizon (GWs)", min_value=1, max_value=5, value=3,
            help="How many opening gameweeks count toward the Fixture Score",
        )
    with col3:
        formation = st.selectbox(
            "Formation",
            ["auto", "3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"],
            index=0,
            help="Auto lets the optimizer choose the best formation",
        )

    with st.expander("Advanced — Scoring Weights & Filters", expanded=False):
        st.caption(
            f"One trade-off: season-long quality versus a fast start. Defaults to "
            f"{DEFAULT_W_SEASON:.0%}/{DEFAULT_W_OPENING:.0%} — a season-opening squad is a "
            "hold-for-many-weeks decision, so pedigree should lead. You shouldn't "
            "need to touch this."
        )
        # The two weights are a single split, so they are bound to each other:
        # moving one drives the other down to keep the total at 100%. The
        # alternative -- two free sliders normalized after the fact -- silently
        # rescales whatever you type, so 70/70 becomes 50/50 and the numbers on
        # screen stop meaning what they say.
        _init_weight_state()
        wcol1, wcol2 = st.columns(2)
        with wcol1:
            st.slider(
                "Season-Long Weight (%)", 0, 100, step=5,
                key=_W_SEASON_KEY, on_change=_sync_weight_from_season,
                help="Rotowire's season-long Top 400 — value over all 38 "
                     "gameweeks. Leads by default.",
            )
        with wcol2:
            st.slider(
                "Fast Start Weight (%)", 0, 100, step=5,
                key=_W_OPENING_KEY, on_change=_sync_weight_from_opening,
                help="Rotowire's GW1 projection, scaled by how kind the opening "
                     "fixtures are over your chosen horizon. Raise it to "
                     "prioritise points now over points across the season.",
            )
        w_season_pct = st.session_state[_W_SEASON_KEY]
        w_opening_pct = st.session_state[_W_OPENING_KEY]
        st.caption(
            f"Split: **{w_season_pct}% season-long / {w_opening_pct}% fast start** "
            "— the two always total 100%. Fast start = GW1 projection adjusted "
            f"by opening fixtures (±{FIXTURE_TILT:.0%} per FDR point away from average)."
        )
        w_season = w_season_pct / 100.0
        w_opening = w_opening_pct / 100.0


        st.markdown("---")
        bench_weight = st.slider(
            "Bench Weight", min_value=0.0, max_value=0.5,
            value=DEFAULT_BENCH_WEIGHT, step=0.05,
            help="How much bench players' score counts toward the objective. "
                 "Well below Wildcard's default — this is a starting point, not a "
                 "final squad, and budget spent on the bench is budget missing "
                 "from the XI. Raise it if you want a Bench-Boost-ready squad.",
        )
        st.caption(
            f"**Captaincy is fixed, not adjustable.** Your captain scores "
            f"{CAPTAIN_MULTIPLIER:.0f}x, so the optimizer counts your best player "
            f"twice over when choosing the squad — that is the rule, not a "
            f"preference. It values him at **{CAPTAIN_EFFECTIVE_MULTIPLIER:.2f}x** "
            f"rather than exactly {CAPTAIN_MULTIPLIER:.0f}x because Triple Captain "
            f"can be played twice a season, turning two of his gameweeks into 3x."
        )

        st.markdown("#### Player Filters")
        exclude_dead_weight = st.checkbox(
            "Avoid players with no points appeal", value=True,
            help="Skip players who appear in neither the season rankings nor the "
                 "GW1 table — there is no evidence they will ever score. Bench "
                 "Boost makes all four bench slots live, and a ranked "
                 "replacement costs the same at DEF/MID/FWD and £0.5m more at GK. "
                 "Separate from Bench Weight, which asks how much bench points "
                 "count rather than whether a slot can score at all.",
        )
        fcol1, fcol2 = st.columns(2)
        with fcol1:
            exclude_injured = st.checkbox("Exclude injured/doubtful players", value=True)
        with fcol2:
            min_chance = st.slider(
                "Min chance of playing (%)", min_value=0, max_value=100, value=75, step=25,
                disabled=not exclude_injured,
            )

    season_url, gw1_url = _data_source_urls()

    st.markdown("---")

    if not st.button("Build Optimal Squad", type="primary"):
        return

    with st.spinner("Loading player data, projections, and fixture data..."):
        res = svc.build(budget, horizon, formation, w_season, w_opening, bench_weight,
                        exclude_dead_weight, exclude_injured, min_chance, season_url, gw1_url)
        for kind, text in res["messages"]:
            getattr(st, kind)(text)
        if res["status"] == "no_bootstrap":
            show_api_error("loading player data for the Initial Squad Optimizer")
            return
        if res["status"] == "empty":
            st.error("No players available.")
            return
        if res["status"] == "empty_pool":
            st.error("No players available after filtering.")
            return

    _render_source_status(res["sources"])
    for kind, text in res["after_sources"]:
        getattr(st, kind)(text)
    if res["status"] == "infeasible":
        st.error(
            "Optimization failed. Try increasing your budget or changing the formation. "
            "The constraints may be too restrictive."
        )
        return

    st.success("Squad built!")
    v = svc.result_view(res)
    for issue in v["issues"]:
        st.error(f"⚠️ {issue.message}. {issue.hint}")

    st.markdown("### Squad Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(_score_card("Starting XI", f"{v['xi_exp_pts']:.1f} pts/GW"), unsafe_allow_html=True)
    with col2:
        st.markdown(_score_card("Captain", v["captain"], accent="#f0c419"), unsafe_allow_html=True)
    with col3:
        st.markdown(_score_card("Total Cost", v["total_cost"], accent="#e0e0e0"), unsafe_allow_html=True)
    with col4:
        st.markdown(_score_card("Remaining Budget", v["remaining"],
                                accent="#00ff87" if v["remaining_ok"] else "#f87171"),
                    unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Starting XI")
    st.caption(f"Formation: {v['formation']} | Captain: {v['captain']}")
    _render_table(v["starters"], v["starter_ratios"])

    st.markdown("---")
    st.markdown("### Bench")
    _render_table(v["bench"], v["bench_ratios"])

    st.markdown("---")
    st.markdown("### Opening Fixture Difficulty (Squad Teams)")
    st.caption(
        "Difficulty of each squad team's opening fixtures, easiest first. "
        "1 = easiest, 5 = hardest."
    )
    try:
        disp, fdr_filtered = svc.fdr_frames(res["squad"], res["opening_gw"], horizon)
        if disp is not None:
            # Shared renderer, so this grid matches the FDR tables elsewhere.
            st.markdown(style_fixture_difficulty(disp, fdr_filtered), unsafe_allow_html=True)
        else:
            st.info("FDR data not available for the selected horizon.")
    except Exception as e:
        _logger.warning("Squad FDR grid unavailable: %s", e)
        st.info("FDR data not available.")

    st.markdown("---")
    with st.expander("Team Breakdown"):
        render_styled_table(v["by_team"])
    with st.expander("Position Breakdown"):
        render_styled_table(v["by_position"])

    st.markdown("---")
    st.info(
        "**Tips:**\n"
        "- Season/Week1/Fixture scores are positional percentiles (0-1) — 0.85 means top 15% at that position\n"
        "- The captain is chosen by the optimizer itself, not picked afterward, and counted at his real "
        "worth (double, plus the two Triple Captains) — which is what makes one standout premium worth buying\n"
        "- Raise the Fast Start weight if you want the squad to lean harder into a strong opening fixture run\n"
        "- Transfers can reshape this squad as the season develops — treat this as a strong starting point, not a final answer"
    )
