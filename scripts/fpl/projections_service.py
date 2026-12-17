"""The Projections Hub, computed: every board, tile and report as plain data.

Rendered by the legacy page (``scripts/fpl/player_projections.py``) and by the
React app through ``api/routers/projections.py``; both read these functions, so
they cannot disagree about a projection, a rank or a probability. The golden
harness freezes the legacy page as it renders (``scripts/golden/figures.py``,
``hub_figures``), so an unchanged baseline proves the extraction moved nothing.

Two rules carry over from the page, and live here so both frontends obey them:

* **Ranks are taken over the whole board, before any filter.** ``#`` and
  ``Pos RK`` are positions on the board; a rank re-derived from filtered rows
  ranks a selection against itself, so searching one player reports him as #1.
  Every frame returned here carries its ranks already; a frontend only narrows.
* **Unknown is never defaulted to calm.** A tile that could not answer says so
  (``ok: False`` with a reason) rather than showing a reassuring value.

Streamlit-free in its own body: caching is ``@memo``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from scripts.common import analytics, projection_accuracy, projection_archive
from scripts.common.classic_squad import resolve_classic_squad
from scripts.common.data_validation import check_ffp_horizon
from scripts.common.element_ids import code_maps
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_classic_api import get_classic_bootstrap_static
from scripts.common.fpl_draft_api import (get_fpl_player_mapping,
                                          get_league_element_states)
from scripts.common.memo import memo
from scripts.common.player_pool import blended_pool as _blended_pool
from scripts.common.scraping import (
    get_ffp_feed,
    get_ffp_horizon,
    get_rotowire_article_updated,
)
from scripts.common.text_helpers import (_strip_accents, format_last_updated,
                                         relative_age)
from scripts.common.utils import (
    get_ffp_clean_sheet_odds,
    get_ffp_goalscorer_odds,
    get_odds_api_match_odds,
    get_rotowire_player_projections,
)

_logger = get_logger("fpl_app.projections_hub")



# =============================================================================
# Helpers shared by every section (moved verbatim from the page)
# =============================================================================

def _positional_rank(df: pd.DataFrame, value_col: str,
                     position_col: str = "Pos") -> pd.Series:
    """1-based rank within position, best first, over *every* row of ``df``.

    A projection is only interpretable against the other players who could fill
    that slot: 4.2 points is a fine goalkeeper and a poor forward, and the
    overall ``#`` column cannot say which. This is the same quantity
    ``analytics.positional_rank()`` reports on the squad pages, as a bare
    integer rather than a "#8 MID" label, because here the position is already
    its own column and the value has to sort.

    **Call this before filtering.** A rank re-derived from the filtered rows
    ranks a selection against itself -- filter to one club and its best
    midfielder reads "1" whatever he is worth league-wide -- which is the trap
    ``render_styled_table``'s colour ranges document, one column over.

    Ties share a rank (``method="min"``), matching ``positional_rank()``'s
    "number of players strictly better, plus one". A row with no value ranks
    nowhere and comes back NaN, which renders as an empty cell rather than as a
    confident last place.
    """
    if value_col not in df.columns or position_col not in df.columns:
        return pd.Series(float("nan"), index=df.index)
    vals = pd.to_numeric(df[value_col], errors="coerce")
    return vals.groupby(df[position_col].astype("object"),
                        dropna=False).rank(method="min", ascending=False)


def _name_filter(frame: pd.DataFrame, needle: str,
                 cols=("Player", "_search_name")) -> pd.Series:
    """Rows whose name matches ``needle``, accents and legal names included.

    Two things a bare ``str.contains`` on the rendered name gets wrong, both
    reported from the app:

    * **The rendered name may not be the one you would type.** FPL abbreviates
      some surnames in ``web_name``, so searching "Nunes" matched nothing while
      the Horizon grid showed "Matheus N." -- the display bug
      ``to_display_name`` now fixes, but the search should not depend on having
      fixed it. Matching the full legal name as well means a surname always
      works.
    * **Accents.** "Guimaraes" typed on an ASCII keyboard does not contain-match
      "Guimarães", and no user is going to type the ã.

    Both sides are accent-stripped and lowercased, so the needle and the
    haystack meet in the middle.
    """
    needle = _strip_accents(str(needle or "")).lower().strip()
    if not needle:
        return pd.Series(True, index=frame.index)
    hay = pd.Series("", index=frame.index)
    for col in cols:
        if col in frame.columns:
            hay = hay.str.cat(
                frame[col].astype(str).map(lambda v: _strip_accents(v).lower()),
                sep=" ", na_rep="")
    return hay.str.contains(re.escape(needle), regex=True, na=False)


def _overall_rank(df: pd.DataFrame, value_col: str,
                  ascending: bool = False) -> pd.Series:
    """1-based rank over *every* row of ``df``, best first.

    The board's ``#`` column, and it obeys the same rule as
    ``_positional_rank`` above: **compute it before filtering.** It used to be
    ``range(1, len(display) + 1)`` stamped on after the search and position
    filters had run, so searching one player reported him as **#1** whatever he
    was worth -- the overall-rank twin of the trap that function documents.

    Ties share a rank and a row with no value comes back NaN, for the same
    reasons.
    """
    if value_col not in df.columns:
        return pd.Series(float("nan"), index=df.index)
    vals = pd.to_numeric(df[value_col], errors="coerce")
    return vals.rank(method="min", ascending=ascending)


def _ffp_caption(feed):
    """One line naming the gameweek, the publish time and which source answered."""
    bits = []
    if feed.gameweek is not None:
        bits.append(f"Gameweek {feed.gameweek}")
    if feed.updated is not None:
        bits.append(f"published {format_last_updated(feed.updated)}")
    if feed.provenance == "sheet":
        bits.append("read from FFP's published spreadsheet (their site was unreachable)")
    elif feed.provenance == "archive":
        # Every other page says this via render_ffp_status(). The Hub did not,
        # so an archived table read here exactly like a live one -- and FFP
        # rolls its window forward mid-gameweek, so this is the normal state
        # for most of every week rather than an edge case.
        bits.append("from our archive of FFP's last publication for this gameweek")
        if feed.note:
            bits.append(feed.note)
    return " · ".join(bits)


def is_rotowire_url_stale(url: str, current_gw: int) -> bool:
    """Check whether a Rotowire rankings article URL covers the current
    gameweek, so the app doesn't display a previous gameweek's projections
    as if they were current.

    Handles both a single-GW article ("...-gameweek-26-...") and a
    preseason range-preview article ("...-gameweeks-1-5-..."), where the
    article is fresh for any GW within its range. Returns False (not stale)
    if the URL doesn't match either pattern, since there's nothing to
    compare against — that's a different failure mode than "unknown but
    fine," but it's already handled separately by "no URL at all."
    """
    import re
    url_lower = url.lower()
    range_match = re.search(r'gameweeks-(\d+)-(\d+)', url_lower)
    if range_match:
        gw_start, gw_end = int(range_match.group(1)), int(range_match.group(2))
        return not (gw_start <= current_gw <= gw_end)
    single_match = re.search(r'gameweek-(\d+)', url_lower)
    if single_match:
        return int(single_match.group(1)) != current_gw
    return False


def _is_finite_number(val) -> bool:
    """True only for a real, finite number -- NaN and inf are not averageable."""
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _horizon_fixture_cell(fixtures, count, fdr=None) -> str:
    """One cell for the fixtures view: the opponent(s) and the difficulty.

    A blank gameweek must not render as an empty string beside a column of real
    fixtures -- it reads as missing data rather than as the fact that the club
    is not playing, which is the single most important thing a horizon can tell
    you. Same reasoning as ``attach_matchups()`` writing "No fixture" rather
    than leaving the cell to be read as "N/A".

    **The FDR is printed, not only coloured.** ``render_styled_table`` colours
    *text*, not the cell background, so difficulty encoded as colour alone is
    the weakest signal on the page and carries nothing at all for a colour-blind
    reader. The number is the data; the colour is the shortcut.
    """
    if not fixtures:
        return "—"
    label = " / ".join(fixtures)
    try:
        if int(count) > len(fixtures):
            # FFP priced a double but published one opponent for it.
            label += " ×%d" % int(count)
    except (TypeError, ValueError):
        pass
    try:
        if fdr is not None and math.isfinite(float(fdr)):
            label += "  %g" % round(float(fdr), 1)
    except (TypeError, ValueError):
        pass
    return label


def _horizon_frames(horizon, blended, current_gw):
    """Wide points / fixture / FDR grids keyed on element id.

    FFP's horizon rows carry ``Player_ID`` resolved from the bootstrap ``code``,
    and the blend is keyed on the element id too, so this whole path joins on an
    integer. That is the point of FFP publishing ``player_code`` at all -- every
    other cross-source join in this app is a name match with a tier ladder
    behind it, and this one needs none.
    """
    h = horizon.df.copy()
    h = h[h["Player_ID"].notna()]
    if h.empty:
        return None, None, None, None
    h["Player_ID"] = pd.to_numeric(h["Player_ID"], errors="coerce").astype("int64")
    h["FFP_GW"] = pd.to_numeric(h["FFP_GW"], errors="coerce").astype("int64")

    # Expected points, which is the chosen basis: `Predicted` already carries
    # the start discount (the site's `predicted_points_start`). Summed, so a
    # double gameweek counts twice rather than being averaged away.
    points = h.pivot_table(index="Player_ID", columns="FFP_GW",
                           values="Predicted", aggfunc="sum")
    fdr = h.pivot_table(index="Player_ID", columns="FFP_GW",
                        values="Difficulty", aggfunc="mean")
    counts = h.pivot_table(index="Player_ID", columns="FFP_GW",
                           values="Fixture_Count", aggfunc="max")
    fixtures = (h.groupby(["Player_ID", "FFP_GW"])["Fixture"]
                 .apply(lambda s: [x for x in dict.fromkeys(s.dropna()) if x])
                 .unstack())

    # The current gameweek's column comes from the engine, not from FFP. These
    # are the same two calls the Blended tab makes, so the first column *is*
    # the number the rest of the app scores on rather than a re-derivation of
    # it that can drift -- the failure this codebase has paid for three times.
    if current_gw in points.columns and blended is not None and not blended.empty:
        engine = blended[blended["Player_ID"].notna()].copy()
        engine["Player_ID"] = pd.to_numeric(engine["Player_ID"], errors="coerce").astype("int64")
        proj = pd.to_numeric(engine.set_index("Player_ID")["Proj"], errors="coerce")
        points[current_gw] = proj.reindex(points.index).combine_first(points[current_gw])

    return points, fixtures, fdr, counts


def _num(val):
    """One value as a finite float, or None.

    `pd.to_numeric` wants a Series and the tiles read single cells, so this is
    the scalar form. None rather than NaN because every caller here has to
    branch on "is there a number" anyway, and `x != x` at four callsites is how
    a NaN leaks into a rendered string.
    """
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _source_rows(rotowire_df, feed, blended, current_gw):
    """One record per source: up or down, how many players, how fresh, what weight.

    Modelled on the Initial Squad Optimizer's Data Sources panel, which exists
    because every fetch in this app degrades to an empty frame on failure --
    without a panel like this a broken source renders a page identical to a
    working one, just with every number quietly leaning on whatever survived.

    **This used to be the renderer.** It is now the data behind two
    presentations -- the one-line strip above the board and the full table
    inside `Source detail` -- and that split is the point: a strip that did its
    own reading of the same feeds would be a second implementation able to
    disagree with the table a click below it, which is the twin-drift failure
    this codebase keeps paying for.
    """
    weights = getattr(config, "PROJECTION_SOURCE_WEIGHTS", {}) or {}

    def _row(name, short, ok, rows, note, updated, weight_key, waiting=False):
        if weight_key == "__start_only__":
            weight, label = None, "start signal only"
        else:
            w = float(weights.get(weight_key, 0.0))
            weight, label = w, ("%.0f%%" % (w * 100) if w > 0 else "fallback only")
        if waiting:
            # Not published yet is the normal state for a day or two each week,
            # not an outage, and a red light that is on every week gets ignored.
            status = "\U0001F7E1 %s" % note
        elif not ok or not rows:
            status = "\U0001F534 Unavailable"
        elif note:
            status = "\U0001F7E1 %s" % note
        else:
            status = "\U0001F7E2 OK"
        return {"name": name, "short": short, "ok": bool(ok and rows),
                "rows": int(rows or 0), "note": note or "", "updated": updated,
                "weight": weight, "weight_label": label, "status": status,
                "waiting": bool(waiting)}

    rows = []
    rw_ok = rotowire_df is not None and not rotowire_df.empty
    rw_waiting = not rw_ok and bool(config.rotowire_article_note())
    rows.append(_row(
        "Rotowire", "Rotowire", rw_ok, len(rotowire_df) if rw_ok else 0,
        "" if rw_ok else ("not published for GW%s yet" % current_gw if rw_waiting
                          else "no rankings table for this gameweek"),
        get_rotowire_article_updated(config.ROTOWIRE_URL) if config.ROTOWIRE_URL else None,
        "rotowire", waiting=rw_waiting,
    ))
    ffp_note = ""
    if feed.ok and feed.is_stale(current_gw):
        ffp_note = "published for GW%s - excluded" % feed.gameweek
    elif feed.ok and feed.provenance == "sheet":
        ffp_note = "read from their spreadsheet"
    elif feed.ok and feed.provenance == "archive":
        ffp_note = "from our archive of their last publication"
    rows.append(_row(
        "Fantasy Football Pundit", "FFP", feed.ok, len(feed.df) if feed.ok else 0,
        ffp_note, feed.updated, "ffp",
    ))
    _n_xp = int((blended["Proj_Src"] == "xP").sum()) if "Proj_Src" in blended.columns else 0
    rows.append(_row(
        "FPL expected points (ep_next)", "FPL xP", True, _n_xp,
        "" if _n_xp else "not needed - every player priced by another source",
        None, "fpl_ep",
    ))

    # One row per publication. Listing them separately is the point: a single
    # "projected XIs" row would hide which of them is stale, and the engine
    # needs every XI with an opinion to agree before it promotes or benches, so
    # *how many* have an opinion about a club decides what the signal can do.
    _xis = analytics._lineup_xis()
    for _src, _label, _short in (("rotowire", "Rotowire projected XIs", "RW XIs"),
                                 ("sportsgambler", "Sportsgambler projected XIs", "SG XIs")):
        xi = _xis.get(_src)
        n_starters = len(getattr(xi, "player_ids", ()) or ()) if xi else 0
        n_clubs = len(getattr(xi, "clubs", ()) or ()) if xi else 0
        pending = tuple(getattr(xi, "pending_fixtures", ()) or ()) if xi else ()
        if not n_starters and pending:
            xi_note = ("not published yet (%s) - the other XI source stands alone"
                       % ", ".join(pending))
        elif not n_starters:
            xi_note = "unavailable - the other XI source stands alone"
        elif n_clubs < 20:
            # A club short of a complete XI can promote its starters but bench
            # nobody, so say so rather than showing a green tick for a signal
            # that is working in one direction only.
            xi_note = "%d/20 clubs complete - no benchings at the rest" % n_clubs
            if pending:
                # Listed by the source but no XI yet: a timing gap, not a fault.
                xi_note += " (%s not published yet)" % ", ".join(pending)
        else:
            xi_note = ""
        rows.append(_row(_label, _short, bool(n_starters), n_starters,
                         xi_note, None, "__start_only__",
                         waiting=not n_starters and bool(pending)))
    return rows


@memo(ttl=600, show_spinner=False)
def _trust_figures() -> dict:
    """The start model's Brier against the no-skill baseline, as primitives.

    Cached, and returning plain values rather than a frame, for two separate
    reasons. The archive read measured **0.61s** of what used to be a 0.92s
    rerun back when the Accuracy section was eager -- precisely the cost the
    lazy radio removed, and putting a tile on the board must not quietly bring
    it back on every search keystroke. And nothing unhashable enters a cache
    key here, which is the rule `my_week._assemble` already follows.

    **The gate is `confident_gameweeks`, not a second threshold.** The Accuracy
    section refuses to act on fewer than `MIN_GAMEWEEKS_FOR_CONFIDENCE`
    pre-deadline gameweeks, and a tile printing a confident percentage off a
    history that section disclaims would have the page contradict itself two
    clicks apart.
    """
    try:
        # `common_subset=False` deliberately, and this is the whole subtlety of
        # the tile. The common subset exists so that *sources* can be compared
        # on the players all of them priced -- which is right for the Accuracy
        # section's per-source table and wrong here, because this is an
        # absolute score against `no_skill_reference`, and that baseline is
        # computed over the full population. Measured live: the blend scores
        # Brier 0.085 over 5,308 player-gameweeks unrestricted, and 0.136 over
        # the 1,009 the subset leaves -- which are mostly the doubtful players
        # FPL bothered to rate. Scoring the model on the hard subset and the
        # baseline on everybody turns 62% skill into 39%, which is the
        # two-populations-one-comparison error this app has paid for elsewhere.
        # So the figure here legitimately differs from that table, and the note
        # on the tile says which basis it is on.
        scored = projection_accuracy.score_archive(common_subset=False)
    except Exception:
        _logger.warning("Trust tile: the projection archive could not be scored",
                        exc_info=True)
        return {"ok": False, "reason": "the projection archive could not be read"}
    if scored is None or scored.empty:
        return {"ok": False, "reason": "no gameweek has been scored yet"}

    gws = int(projection_accuracy.confident_gameweeks(scored))
    if gws < projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE:
        return {"ok": False, "gameweeks": gws,
                "reason": "only %d of %d pre-deadline gameweeks scored so far"
                          % (gws, projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE)}

    summary = projection_accuracy.summarise(scored)
    if summary is None or summary.empty:
        return {"ok": False, "gameweeks": gws, "reason": "nothing to summarise"}

    def _blend(scope, metric):
        rows = summary[(summary["scope"] == scope) & (summary["source"] == "blend")]
        return _num(rows[metric].iloc[0]) if not rows.empty and metric in rows else None

    brier = _blend(projection_accuracy.SCOPE_START, "brier")
    ref = projection_accuracy.no_skill_reference(projection_accuracy.SCOPE_START)
    skill = (projection_accuracy.skill_against_no_skill(brier, ref)
             if brier is not None else None)
    if skill is None:
        return {"ok": False, "gameweeks": gws,
                "reason": "the start model has no scored rows yet"}
    rows_scored = summary[(summary["scope"] == projection_accuracy.SCOPE_START)
                          & (summary["source"] == "blend")]["n"]
    return {"ok": True, "gameweeks": gws, "skill": float(skill), "brier": brier,
            "baseline": _num(ref.get("value")),
            "n": int(rows_scored.iloc[0]) if not rows_scored.empty else None}


#: A player below this resolved start probability is not expected to start, so
#: he is not a candidate for the slot and does not belong in the field a number
#: is read against. The app already draws this line twice at the same place --
#: `chance_of_playing < 50` is what `projection_engine` calls *unavailable*,
#: and `DEPUTY_MIN_START_PCT` is 0.5 for "he is third choice" -- so this reuses
#: the existing threshold rather than introducing a tuned one.
EXPECTED_TO_START_PCT = 50.0


def _expected_to_start(board):
    """The rows that are candidates for a starting slot.

    **`Proj > 0` is the wrong test and was the first thing tried.** `Proj` is
    `Proj_Start x Start_Pct`, so a player at 2% to start off a 4.0 conditional
    projection scores 0.08 -- non-zero, and through the filter. Reported from
    the app: Luca Gunter at Spurs, 2% to start, sitting in the midfield field
    alongside players who will actually play. That test only removes the
    players the engine zeroed *outright*, which is a different and much
    smaller cohort.

    Filtering on the start probability itself is the test that matches what the
    chart claims. Measured live at GW11 the two differ by a third of the
    board: `Proj > 0` leaves 384 players and `Start % >= 50` leaves 255.

    Falls back to the `Proj` test with a warning when the frame carries no
    start column. That is the weaker filter, and saying so in the log matters:
    a gate keyed on a column some frames do not carry is the failure this
    codebase has recorded five times, and it is always silent.
    """
    if board is None or board.empty:
        return board
    if "Start %" not in board.columns:
        _logger.warning(
            "Position strips: no 'Start %' column, so the field falls back to "
            "Proj > 0 -- which keeps players with a small chance of starting.")
        return board[pd.to_numeric(board["Proj"], errors="coerce").fillna(0) > 0]
    start = pd.to_numeric(board["Start %"], errors="coerce").fillna(0)
    return board[start >= EXPECTED_TO_START_PCT]


#: Your own players, by **format** -- deliberately not by league.
#:
#: A Classic squad belongs to a *team*: it is the same fifteen in every
#: mini-league you are in, so a colour per league would draw a distinction
#: that does not exist and show the same players three times over. A Draft
#: roster genuinely is per-league, and the configured Draft league is the one
#: the rest of the app works from. So two series, which is also as many as a
#: strip chart can carry before the overlay is noisier than the field.
#:
#: Neither colour is the page's green or amber: those already mean "your
#: filter" and "the sources disagree" a few hundred pixels away.
OWNED_SERIES = (
    ("draft", "Your Draft roster", "#38bdf8"),
    ("classic", "Your Classic squad", "#c084fc"),
)


@memo(ttl=60, show_spinner=False)
def _owned_player_codes(current_gw: int) -> dict:
    """``{format: [player codes]}`` for the configured teams, or ``{}``.

    **Keyed on `Player_Code`, never on an element id.** The Draft and Classic
    APIs number 64 of 669 players differently and every collision lands on a
    *real but wrong* player, so an ownership overlay joined on an element id
    would quietly ring the wrong dots -- with nothing on screen looking
    unusual, which is the failure mode `scripts/common/element_ids.py` exists
    to prevent. The code is the only id both APIs agree on.

    A 60s TTL where the rest of this page uses 300s: the Classic side can
    resolve through `my-team`, which must never be held longer than that
    because it changes the instant a transfer is made.

    Every failure degrades to "no overlay". A missing highlight costs a visual
    cue and nothing on the chart depends on it, so neither half is allowed to
    take the other down.
    """
    out = {}

    league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    entry_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    if league_id and entry_id:
        try:
            states = get_league_element_states(league_id) or {}
            player_map = get_fpl_player_mapping() or {}
            codes = []
            for element_id, state in states.items():
                if str((state or {}).get("owner")) != str(entry_id):
                    continue
                code = (player_map.get(element_id) or {}).get("Player_Code")
                if code is not None and not pd.isna(code):
                    codes.append(int(code))
            if codes:
                out["draft"] = sorted(codes)
        except Exception:
            _logger.warning("Owned overlay: the Draft roster could not be read",
                            exc_info=True)

    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if team_id:
        try:
            resolved = resolve_classic_squad(
                int(team_id), get_classic_bootstrap_static(), current_gw)
            to_code = code_maps().classic_id_to_code or {}
            codes = [int(to_code[el]) for pick in (resolved.picks or [])
                     for el in [pick.get("element")]
                     if el is not None and el in to_code]
            if codes:
                out["classic"] = sorted(codes)
        except Exception:
            _logger.warning("Owned overlay: the Classic squad could not be read",
                            exc_info=True)
    return out


# =============================================================================
# GW Projections -- the blended board
# =============================================================================

# =============================================================================
# The board's two charts -- who is drawn, where, and against what
# =============================================================================
#
# Both are drawn from the **whole board**: a scatter of one club against itself
# has no diagonal worth reading, and a field re-derived from a selection grades
# that selection against itself. React only rings the rows its filter keeps,
# by `code`; every decision about who appears is made here, where it is tested.

#: Fewer players priced by both sources than this is not a comparison.
AGREEMENT_MIN_PAIRS = 10
#: Points apart (if he starts) at which the blend is doing real work.
AGREEMENT_FAR = 1.5
#: Half-height of a strip lane's jitter band; owned markers sit above it.
STRIP_JITTER = 0.2
STRIP_OWNED_OFFSET = 0.3
_STRIP_ORDER = ("G", "D", "M", "F")


def _code_of(row) -> Optional[int]:
    v = _num(row.get("_code"))
    return int(v) if v is not None else None


def agreement_chart(board) -> Dict[str, Any]:
    """Rotowire against FFP, one point per player both priced.

    ``ok`` False with a ``reason`` below `AGREEMENT_MIN_PAIRS`. Each axis is
    scaled to its own data plus a 5% pad -- never to the origin, and never
    anchored to the other axis, which is what once drew a -3 to 12 axis around
    a cloud between 2 and 8. The diagonal spans both ranges.
    """
    reason = ("Too few players are priced by both sources to compare them "
              "this gameweek.")
    if board is None or board.empty or not {"Rotowire", "FFP"} <= set(board.columns):
        return {"ok": False, "reason": reason}
    rw = pd.to_numeric(board["Rotowire"], errors="coerce")
    ffp = pd.to_numeric(board["FFP"], errors="coerce")
    both = board[rw.notna() & ffp.notna() & np.isfinite(rw) & np.isfinite(ffp)]
    if len(both) < AGREEMENT_MIN_PAIRS:
        return {"ok": False, "reason": reason}
    xs = pd.to_numeric(both["Rotowire"]).astype(float)
    ys = pd.to_numeric(both["FFP"]).astype(float)

    def _range(v):
        pad = (v.max() - v.min()) * 0.05 or 0.5
        return [float(v.min() - pad), float(v.max() + pad)]

    x_range, y_range = _range(xs), _range(ys)
    lo, hi = min(x_range[0], y_range[0]), max(x_range[1], y_range[1])
    span = hi - lo
    points = [{"code": _code_of(r), "player": str(r.get("Player", "")),
               "rotowire": float(x), "ffp": float(y),
               "far": bool(abs(x - y) >= AGREEMENT_FAR)}
              for (_, r), x, y in zip(both.iterrows(), xs, ys)]
    return {"ok": True, "points": points, "x_range": x_range, "y_range": y_range,
            "diagonal": [lo, hi], "dtick": 1 if span <= 8 else 2,
            "label_at": min(x_range[1], y_range[1]) - span * 0.06,
            "far_threshold": AGREEMENT_FAR}


def strip_chart(board, owned_codes: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """Every expected starter by position, the field a number is read against.

    The field is `_expected_to_start` (the start probability, not `Proj > 0`).
    Lanes run G, D, M, F from the top, each labelled with its own size and
    carrying its median; the jitter is seeded, so a rerun draws the same
    cloud. Your own players (`owned_codes`, ``{format: [codes]}``, joined on
    `Player_Code`) sit above their lane's jitter band, and only if they are in
    the field. None when nobody is.
    """
    field = _expected_to_start(board)
    if field is None or field.empty or "Pos" not in field.columns:
        return None
    proj = pd.to_numeric(field["Proj"], errors="coerce")
    field = field[proj.notna()].assign(_proj=proj[proj.notna()].astype(float))
    order = [p for p in _STRIP_ORDER if (field["Pos"] == p).any()]
    if not order:
        return None
    lane_y = {p: float(len(order) - i) for i, p in enumerate(order)}
    rng = np.random.default_rng(0)
    lanes = []
    for pos in order:
        rows = field[field["Pos"] == pos]
        vals = rows["_proj"]
        y0 = lane_y[pos]
        jitter = rng.uniform(-STRIP_JITTER, STRIP_JITTER, len(rows))
        lanes.append({
            "pos": pos, "y": y0, "n": int(len(rows)),
            "label": "%s · %d" % (pos, len(rows)),
            "median": float(vals.median()), "lo": float(vals.min()), "hi": float(vals.max()),
            "points": [{"code": _code_of(r), "player": str(r.get("Player", "")),
                        "proj": float(v), "y": float(y0 + j)}
                       for (_, r), v, j in zip(rows.iterrows(), vals, jitter)],
        })
    owned = []
    codes_col = field.apply(_code_of, axis=1) if "_code" in field.columns else None
    for key, label, colour in OWNED_SERIES:
        codes = set((owned_codes or {}).get(key) or [])
        if not codes or codes_col is None:
            continue
        mine = field[codes_col.isin(codes)]
        if mine.empty:
            continue
        owned.append({"key": key, "label": label, "colour": colour, "points": [
            {"code": _code_of(r), "player": str(r.get("Player", "")),
             "proj": float(r["_proj"]), "y": lane_y[r["Pos"]] + STRIP_OWNED_OFFSET}
            for _, r in mine.iterrows()]})
    return {"lanes": lanes, "owned": owned, "lane_y": lane_y,
            "start_pct": EXPECTED_TO_START_PCT}


def blended_board(current_gw, rotowire_url) -> Dict[str, Any]:
    """The board every other page scores on, with both ranks already taken.

    ``status`` is ``ok``, ``no_sources`` (Rotowire has no table and FFP could
    not be read) or ``no_pool`` (the FPL player pool could not be loaded);
    ``message`` says which. On ``ok`` the dict also carries the inputs the
    source audit reads, so it is not a second fetch of them.

    The board's underscore columns are for searching and joining and are never
    rendered: ``_search_name`` (the full legal name, so a surname FPL
    abbreviates out of the display name is still findable), ``_pid`` (element
    id, for the sparkline join) and ``_code`` (``Player_Code``, for the
    ownership overlay -- the two FPL APIs disagree about 64 element ids).
    """
    rotowire_df = pd.DataFrame()
    if rotowire_url:
        rotowire_df = get_rotowire_player_projections(rotowire_url)
    feed = get_ffp_feed()

    if (rotowire_df is None or rotowire_df.empty) and not feed.ok:
        return {"status": "no_sources", "message": (
            "No projections available for GW%d. Rotowire has not published a "
            "rankings table and Fantasy Football Pundit could not be read."
            % current_gw)}

    blended = _blended_pool(current_gw, rotowire_url)
    if blended is None or blended.empty:
        return {"status": "no_pool", "message": (
            "Could not load the FPL player pool, so projections cannot be assembled.")}

    display = pd.DataFrame({
        "Player": blended.get("Display_Name", blended["Player"]),
        "Team": blended["Team"],
        "Pos": blended["Position"],
        "Proj": pd.to_numeric(blended["Proj"], errors="coerce"),
        "If Starts": pd.to_numeric(blended["Proj_Start"], errors="coerce"),
        "Start %": pd.to_numeric(blended["Start_Pct"], errors="coerce") * 100,
        "Rotowire": pd.to_numeric(blended.get("Proj_Start__rotowire"), errors="coerce"),
        "FFP": pd.to_numeric(blended.get("Proj_Start__ffp"), errors="coerce"),
        # FPL's own xP is deliberately not a column. It carries little weight,
        # and a column beside Rotowire and FFP read as a third contributor to
        # the blend. `Src` shows `xP` where it filled a player nobody else
        # priced, the source detail counts them, and Accuracy scores it.
        "Spread": pd.to_numeric(blended.get("Proj_Spread"), errors="coerce"),
        "Src": blended["Proj_Src"],
        "_search_name": blended["Player"],
        "_pid": pd.to_numeric(blended.get("Player_ID"), errors="coerce"),
        "_code": pd.to_numeric(blended.get("Player_Code"), errors="coerce"),
    })
    display = display[display["Proj"].notna()]

    # Both ranks here, over the whole board, so filtering narrows the rows
    # without re-ranking them against each other.
    display.insert(3, "Pos RK", _positional_rank(display, "Proj"))
    display.insert(0, "#", _overall_rank(display, "Proj"))
    board = display.sort_values("Proj", ascending=False).reset_index(drop=True)
    return {"status": "ok", "board": board, "blended": blended,
            "rotowire_df": rotowire_df, "feed": feed}


def source_health(rows) -> Optional[Dict[str, Any]]:
    """The source audit as one line: is anything down, how fresh is what is up.

    Derived from `_source_rows`, so it cannot contradict the detail table. A
    source carrying weight is always listed and anything degraded or down is
    always listed; a healthy zero-weight fallback is not, since it has nothing
    to say at a glance.

    ``tone`` is ``bad`` / ``warn`` / ``ok``. Each segment carries a ``kind``:
    ``down`` (unavailable), ``note`` (the headline half of a degraded note),
    ``age`` (how long ago it published) or None.
    """
    if not rows:
        return None
    down = [r for r in rows if not r["ok"] and not r.get("waiting")]
    degraded = [r for r in rows if (r["ok"] or r.get("waiting")) and r["note"]]
    waiting = [r for r in rows if r.get("waiting")]
    live = len(rows) - len(down) - len(waiting)
    if down:
        tone, verdict = "bad", "%d of %d sources down" % (len(down), len(rows))
    elif waiting:
        tone, verdict = "warn", "%d of %d live, %s not published yet" % (
            live, len(rows), ", ".join(r["short"] for r in waiting))
    elif degraded:
        tone, verdict = "warn", "All %d live, %d degraded" % (live, len(degraded))
    else:
        tone, verdict = "ok", "All %d sources live" % live

    segments = []
    for r in rows:
        carries_weight = r["weight"] is not None and r["weight"] > 0
        if not (carries_weight or not r["ok"] or r["note"]):
            continue
        seg = {"short": r["short"],
               "weight": ("%.0f%%" % (r["weight"] * 100)) if carries_weight else None,
               "kind": None, "text": ""}
        if not r["ok"] and not r.get("waiting"):
            seg.update(kind="down", text="unavailable")
        elif r["note"]:
            # The headline half only; the detail table carries the rest.
            seg.update(kind="note", text=r["note"].split(" - ")[0])
        elif r["updated"] is not None:
            seg.update(kind="age", text=relative_age(r["updated"]) or "")
        segments.append(seg)
    return {"tone": tone, "verdict": verdict, "segments": segments}


def source_detail_rows(rows) -> pd.DataFrame:
    """The full audit table behind `Source detail`."""
    return pd.DataFrame([
        {"Source": r["name"], "Status": r["status"], "Players": r["rows"],
         "Weight": r["weight_label"],
         "Updated": format_last_updated(r["updated"]) if r["updated"] else "-"}
        for r in rows
    ])


def tile_top(board) -> Dict[str, Any]:
    """The best projected player, or why there is none."""
    label = "Top of the board"
    if board is None or board.empty:
        return {"ok": False, "label": label,
                "reason": "no player is projected for this gameweek"}
    row = board.iloc[0]
    proj = _num(row.get("Proj"))
    if proj is None:
        return {"ok": False, "label": label,
                "reason": "the leading row carries no projection"}
    sub = " · ".join(str(v) for v in (row.get("Team"), row.get("Pos")) if v)
    start = _num(row.get("Start %"))
    if start is not None:
        sub += " · %.0f%% to start" % start
    return {"ok": True, "label": label, "player": str(row.get("Player", "")),
            "value": proj, "note": sub}


def tile_disagreement(board) -> Dict[str, Any]:
    """The player the blend is working hardest on -- the widest source gap.

    A wide spread is not a verdict on the player; it flags that his number is
    a compromise between two opinions, worth a second look before acting.
    """
    label = "Sources disagree most"
    if board is None or board.empty or "Spread" not in board.columns:
        return {"ok": False, "label": label,
                "reason": "no spread was computed for this gameweek"}
    spread = pd.to_numeric(board["Spread"], errors="coerce")
    if not spread.notna().any():
        return {"ok": False, "label": label,
                "reason": "only one source priced this gameweek, so there is "
                          "nothing to compare"}
    row = board.loc[spread.idxmax()]
    gap = _num(row.get("Spread"))
    if gap is None:
        return {"ok": False, "label": label,
                "reason": "no spread was computed for this gameweek"}
    rw, ffp = _num(row.get("Rotowire")), _num(row.get("FFP"))
    if rw is not None and ffp is not None:
        hi, lo = ("FFP", "Rotowire") if ffp > rw else ("Rotowire", "FFP")
        detail = "%s %.2f against %s %.2f" % (hi, max(rw, ffp), lo, min(rw, ffp))
    else:
        detail = "one source did not price him"
    wide = int((spread >= 1.5).sum())
    return {"ok": True, "label": label, "player": str(row.get("Player", "")),
            "value": gap, "wide": wide,
            "note": "%s · %d player%s over 1.5" % (detail, wide,
                                                        "" if wide == 1 else "s")}


def tile_trust() -> Dict[str, Any]:
    """How good the start model behind this board has actually been.

    One claim, on the half of the question with the evidence: a start
    probability is checked against a binary outcome for every player, where the
    points model is scoreable only on those who started.
    """
    label = "Model trust"
    figs = _trust_figures()
    if not figs.get("ok"):
        return {"ok": False, "label": label,
                "reason": figs.get("reason", "not yet measurable")}
    note = ("Will-he-start model scores Brier %.3f against %.3f for one number "
            "for everybody" % (figs["brier"], figs["baseline"]))
    if figs.get("n"):
        note += " · %s player-gameweeks" % format(figs["n"], ",")
    note += " over %d gameweeks" % figs["gameweeks"]
    return {"ok": True, "label": label, "value": figs["skill"] * 100, "note": note}


def sparkline_series(blended, current_gw) -> Dict[str, Any]:
    """Each player's forecast over the horizon, on one board-wide scale.

    ``{"gws", "lo", "hi", "series": {element_id: [values]}}``, or ``{}``. Built
    from `_horizon_frames`, the Horizon section's own assembly, whose current
    gameweek column is the engine's ``Proj`` -- so a line's first point is the
    ``Proj`` on its own row. ``lo``/``hi`` are board-wide: a line normalised to
    its own player fills its cell whatever he is worth.
    """
    try:
        horizon = get_ffp_horizon()
    except Exception:
        _logger.warning("Sparklines: the FFP horizon could not be read", exc_info=True)
        return {}
    if horizon is None or not getattr(horizon, "ok", False):
        return {}
    gws = horizon.gameweeks()
    if not gws:
        return {}
    try:
        points = _horizon_frames(horizon, blended, current_gw)[0]
    except Exception:
        _logger.warning("Sparklines: the horizon grid could not be built", exc_info=True)
        return {}
    if points is None or points.empty:
        return {}
    cols = [g for g in gws if g in points.columns]
    if len(cols) < 2:
        return {}
    series = points[cols].apply(pd.to_numeric, errors="coerce")
    finite = series.to_numpy(dtype="float64").ravel()
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {}
    return {"gws": [int(g) for g in cols], "lo": float(finite.min()),
            "hi": float(finite.max()),
            "series": {int(pid): row.tolist() for pid, row in series.iterrows()}}




# =============================================================================
# GW Projections -- the Rotowire and FFP tabs
# =============================================================================

def rotowire_projections(url, current_gw) -> Dict[str, Any]:
    """Rotowire's own table for this gameweek, or why it is not shown.

    ``status``: ``no_url``, ``stale`` (the article is for another gameweek --
    a previous week's projections must not read as this week's), ``failed`` or
    ``ok``. ``updated`` is the article's own publish stamp, for the banner.
    """
    out = {"url": url,
           "updated": get_rotowire_article_updated(url) if url else None}
    if not url:
        out.update(status="no_url", message=(
            config.rotowire_article_note()
            or "No Rotowire URL available. Please configure one above."))
        return out
    if is_rotowire_url_stale(url, current_gw):
        out.update(status="stale", message=(
            f"GW{current_gw} projections are not yet available from Rotowire. "
            "Check back closer to the gameweek deadline."))
        return out
    player_projections = get_rotowire_player_projections(url)
    if player_projections is None or player_projections.empty:
        out.update(status="failed", message=(
            "Could not load Rotowire projections. The URL may be invalid or "
            "the page structure changed."))
        return out

    display_cols = ['Player', 'Team', 'Position', 'Pos Rank', 'Matchup', 'TSB %',
                    'Points', 'Price']
    df = player_projections[[c for c in display_cols
                             if c in player_projections.columns]].copy()
    # Rotowire occasionally lists a player with no price (0.0); an unguarded
    # points/price is inf, which sorts to the top and broke the colour scale.
    if 'Points' in df.columns and 'Price' in df.columns:
        _price = pd.to_numeric(df['Price'], errors='coerce')
        df['Value'] = (pd.to_numeric(df['Points'], errors='coerce') / _price).where(_price > 0)
    out.update(status="ok", df=df)
    return out


def ffp_gate(feed, current_gw) -> Tuple[bool, List[Tuple[str, str]]]:
    """``(show the table, messages)`` -- FFP's own gameweek, said plainly when
    it is not ours.

    FFP states its gameweek outright. What this replaced was a set-overlap
    test between fixture teams and the current gameweek's, which scored 18/19
    for GW2, GW3 and GW4 alike and could never fail.
    """
    if not feed.ok:
        return False, [("warning",
                        "Could not load Fantasy Football Pundit data. "
                        + (feed.note or "Neither their site nor their published "
                                        "spreadsheet responded.")
                        + " This usually clears on its own — reload in a moment.")]
    if feed.gameweek is None:
        return True, [("info",
                       "Fantasy Football Pundit data loaded, but which gameweek "
                       "it covers could not be determined. Check the Fixture "
                       "column before relying on it.")]
    if feed.is_stale(current_gw):
        return True, [("warning",
                       f"Fantasy Football Pundit has published **GW{feed.gameweek}**, "
                       f"but the current gameweek is **GW{current_gw}**. The numbers "
                       f"below are for GW{feed.gameweek} and are excluded from "
                       f"scoring elsewhere in the app.")]
    return True, []


_FFP_PRED_COLS = ['Pred Pts', 'Pts (if starts)', 'Next 2 GW', 'Next 3 GW', 'Next 6 GW']


def ffp_table(feed) -> Dict[str, Any]:
    """FFP's table as the tab shows it: renamed, start > 0, sorted, ranked.

    Point predictions when FFP publishes them; its betting-odds columns when it
    does not (``has_predictions`` False, with ``notice`` saying so). ``Pos RK``
    is on whatever the table is about and is taken over the whole board.
    """
    raw_df = feed.df
    prediction_cols = ['Predicted', 'StartingPredicted', 'Next2GWs', 'Next3GWs', 'Next6GWs']
    has_predictions = any(col in raw_df.columns and (raw_df[col] != 0).any()
                          for col in prediction_cols)
    # The common name, not the legal one; the spreadsheet fallback has none.
    name_col = 'Display_Name' if 'Display_Name' in raw_df.columns else 'Name'
    base_cols = [name_col, 'Team', 'Position', 'Fixture', 'Price', 'Ownership', 'Start']
    notice = None
    if has_predictions:
        display_cols = base_cols + prediction_cols
        names = {name_col: 'Player', 'Ownership': 'Own %', 'Start': 'Start %',
                 'Predicted': 'Pred Pts', 'StartingPredicted': 'Pts (if starts)',
                 'Next2GWs': 'Next 2 GW', 'Next3GWs': 'Next 3 GW', 'Next6GWs': 'Next 6 GW'}
        gradient = ['Pred Pts', 'Pts (if starts)', 'Next 2 GW', 'Next 3 GW',
                    'Next 6 GW', 'Start %', 'Own %']
    else:
        display_cols = base_cols + ['CS', 'AnytimeGoal', 'AnytimeAssist', 'AnytimeReturn']
        names = {name_col: 'Player', 'Ownership': 'Own %', 'Start': 'Start %',
                 'CS': 'CS %', 'AnytimeGoal': 'Goal %', 'AnytimeAssist': 'Assist %',
                 'AnytimeReturn': 'Return %'}
        gradient = ['Start %', 'Own %', 'CS %', 'Goal %', 'Assist %', 'Return %']
        notice = ("Point predictions are currently unavailable from FFP. Showing "
                  "ownership and betting odds data instead.")

    df = raw_df[[c for c in display_cols if c in raw_df.columns]].copy()
    df = df.rename(columns={k: v for k, v in names.items() if k in df.columns})
    if 'Start %' in df.columns:
        df = df[df['Start %'] > 0].copy()
    sort_col = 'Pred Pts' if 'Pred Pts' in df.columns else (
        'Goal %' if 'Goal %' in df.columns else None)
    if sort_col and sort_col in df.columns:
        df = df.sort_values(sort_col, ascending=False)
    if sort_col and 'Position' in df.columns:
        df.insert(df.columns.get_loc('Position') + 1, 'Pos RK',
                  _positional_rank(df, sort_col, position_col='Position'))
    return {"df": df, "has_predictions": has_predictions, "sort_col": sort_col,
            "gradient": [c for c in gradient if c in df.columns], "notice": notice,
            "caption": _ffp_caption(feed)}


def ffp_display(df: pd.DataFrame) -> pd.DataFrame:
    """Round for display; percentages stay numeric for the colour scale."""
    out = df.copy()
    if 'Price' in out.columns:
        out['Price'] = pd.to_numeric(out['Price'], errors='coerce').round(1)
    for col in _FFP_PRED_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors='coerce').round(1)
    for col in [c for c in out.columns if '%' in c]:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    return out


def ffp_formats(df: pd.DataFrame) -> Dict[str, str]:
    fmts = {'Price': '{:.1f}', 'Pos RK': '{:.0f}'}
    for col in [c for c in df.columns if '%' in c]:
        fmts[col] = '{:.0f}%'
    for col in _FFP_PRED_COLS:
        if col in df.columns:
            fmts[col] = '{:.1f}'
    return fmts


# =============================================================================
# Horizon -- FFP's six-gameweek forecasts as a player x gameweek grid
# =============================================================================

def horizon_data(current_gw, rotowire_url) -> Dict[str, Any]:
    """The horizon's frames and identities, or why there are none.

    ``status``: ``unavailable`` (nothing readable), ``no_gameweeks``,
    ``unresolved`` (no row joined to an FPL player) or ``ok``. The first
    column is the engine's blend -- the frame the Blended board renders -- so a
    player's first week matches that board to the digit.
    """
    horizon = get_ffp_horizon()
    out = {"horizon": horizon, "updated": getattr(horizon, "updated", None)}
    if not horizon.ok:
        out.update(status="unavailable", message=(
            "No multi-gameweek forecasts could be read. "
            + (horizon.note or "Fantasy Football Pundit's site was unreachable "
                               "and we hold no archived forecasts for this gameweek.")))
        return out

    # Logged rather than raised. Contiguity is the check worth having: a gap
    # shifts every later column one week left of its own heading.
    for issue in check_ffp_horizon(horizon.df, horizon.start_gw,
                                   horizon.per_gw_provenance):
        if issue.severity == "error":
            _logger.error("FFP horizon: %s — %s", issue.message, issue.hint)
        else:
            _logger.info("FFP horizon: %s", issue.message)

    gws = horizon.gameweeks()
    if not gws:
        out.update(status="no_gameweeks", message=(
            "The forecasts carry no gameweek, so they cannot be laid out in "
            "gameweek order."))
        return out

    blended = _blended_pool(current_gw, rotowire_url)
    if blended is None:
        blended = pd.DataFrame()
    built = _horizon_frames(horizon, blended, current_gw)
    if built[0] is None:
        out.update(status="unresolved", message=(
            "None of FFP's forecast rows resolved to an FPL player, so there is "
            "nothing to join the grid onto."))
        return out
    points, fixtures, fdr, counts = built

    # Identity from the blend where we have it, from FFP's own rows otherwise.
    ident = (horizon.df[horizon.df["FFP_GW"] == gws[0]]
             .dropna(subset=["Player_ID"]).copy())
    ident["Player_ID"] = pd.to_numeric(ident["Player_ID"], errors="coerce").astype("int64")
    _ident_cols = ["Display_Name", "Team", "Position"]
    if "Name" in ident.columns:
        ident = ident.rename(columns={"Name": "Player"})
    if "Player" in ident.columns:
        _ident_cols.append("Player")
    ident = ident.set_index("Player_ID")[_ident_cols]
    if not blended.empty:
        b = blended[blended["Player_ID"].notna()].copy()
        b["Player_ID"] = pd.to_numeric(b["Player_ID"], errors="coerce").astype("int64")
        b = b.set_index("Player_ID")
        ident = pd.DataFrame({
            "Display_Name": b.get("Display_Name", b.get("Player")).reindex(points.index)
                             .combine_first(ident["Display_Name"].reindex(points.index)),
            "Team": b["Team"].reindex(points.index).combine_first(
                ident["Team"].reindex(points.index)),
            "Position": b["Position"].reindex(points.index).combine_first(
                ident["Position"].reindex(points.index)),
            "Player": (b["Player"].reindex(points.index) if "Player" in b.columns
                       else pd.Series(index=points.index, dtype="object")
                       ).combine_first(
                ident["Player"].reindex(points.index) if "Player" in ident.columns
                else pd.Series(index=points.index, dtype="object")),
        })
    ident = ident.reindex(points.index)
    out.update(status="ok", gws=gws, points=points, fixtures=fixtures, fdr=fdr,
               counts=counts, ident=ident,
               archived=horizon.archived_gameweeks())
    return out


def horizon_grid(data: Dict[str, Any], weeks: int) -> Dict[str, Any]:
    """The points grid over the first ``weeks`` gameweeks, ranked and scaled.

    ``Pos RK`` ranks the window ``Total`` within position over the whole board,
    and ``span`` is one colour range over every gameweek column of the whole
    board -- per-column ranges would make each week self-normalising, and a
    range from filtered rows would grade a selection against itself. Both are
    fixed here, before any filter. A row of nothing but zeros is a declared
    non-starter and is dropped.
    """
    points, ident = data["points"], data["ident"]
    shown = [g for g in data["gws"] if g in points.columns][:int(weeks)]
    gw_labels = {g: "GW%d" % g for g in shown}
    grid = pd.DataFrame({
        "Player": ident["Display_Name"].fillna(""),
        "Team": ident["Team"].fillna(""),
        "Pos": ident["Position"].fillna(""),
        "_search_name": ident.get("Player", pd.Series("", index=ident.index)).fillna(""),
    }, index=points.index)
    for g in shown:
        grid[gw_labels[g]] = pd.to_numeric(points[g], errors="coerce")
    label_cols = [gw_labels[g] for g in shown]
    grid["Total"] = grid[label_cols].sum(axis=1, min_count=1)
    grid = grid[grid[label_cols].fillna(0).abs().sum(axis=1) > 0]
    grid.insert(3, "Pos RK", _positional_rank(grid, "Total"))
    finite = pd.concat([pd.to_numeric(grid[c], errors="coerce")
                        for c in label_cols]).replace(
        [float("inf"), float("-inf")], float("nan")).dropna()
    span = (float(finite.min()), float(finite.max())) if not finite.empty else None
    return {"grid": grid, "shown": shown, "label_cols": label_cols, "span": span}


def horizon_rank(grid: pd.DataFrame, sort_by: str, descending: bool) -> pd.DataFrame:
    """Add ``#`` on the sorted column, over the whole board, and sort.

    Moves with the sort control -- which is the point of it -- but never with
    a filter.
    """
    grid = grid.copy()
    grid.insert(0, "#", _overall_rank(grid, sort_by, ascending=not descending))
    return grid.sort_values(sort_by, ascending=not descending)


def horizon_fixture_rows(data: Dict[str, Any], grid: pd.DataFrame,
                         shown) -> Tuple[pd.DataFrame, Dict[str, list]]:
    """The fixtures view: opponent and FFP difficulty per week, plus both
    summaries -- how hard the run is (``Avg FDR``) and what it is worth
    (``Total``), since a soft run for a non-starter is still worth nothing.

    Returns ``(rows, colour)`` where ``colour[GWn]`` is each row's FDR, which
    the cell is coloured by rather than by its text.
    """
    fixtures, counts, fdr = data["fixtures"], data["counts"], data["fdr"]
    gw_labels = {g: "GW%d" % g for g in shown}
    label_cols = [gw_labels[g] for g in shown]
    rows, colour = [], {c: [] for c in label_cols}
    for pid in list(grid.index):
        row = {"#": grid.at[pid, "#"], "Player": grid.at[pid, "Player"],
               "Team": grid.at[pid, "Team"], "Pos": grid.at[pid, "Pos"],
               "Pos RK": grid.at[pid, "Pos RK"]}
        week_fdrs = []
        for g in shown:
            fx = fixtures[g].get(pid) if g in fixtures.columns else None
            cnt = counts[g].get(pid) if g in counts.columns else None
            this_fdr = fdr[g].get(pid) if g in fdr.columns else float("nan")
            row[gw_labels[g]] = _horizon_fixture_cell(
                fx if isinstance(fx, list) else [], cnt, this_fdr)
            colour[gw_labels[g]].append(this_fdr)
            week_fdrs.append(this_fdr)
        finite_fdrs = [f for f in week_fdrs if f is not None and _is_finite_number(f)]
        row["Avg FDR"] = (sum(finite_fdrs) / len(finite_fdrs)
                          if finite_fdrs else float("nan"))
        row["Total"] = grid.at[pid, "Total"]
        rows.append(row)
    return pd.DataFrame(rows), colour


def horizon_caption(data: Dict[str, Any], shown, current_gw) -> List[str]:
    """What the grid is, as sentences: which column is the blend, why rows sum,
    what the ranks are over, and which weeks came from the archive."""
    bits = [
        "**GW%d is the app's blended projection**, from Rotowire and FFP with "
        "FPL's own expected points filling players neither priced; GW%d onwards "
        "are FFP's forecasts alone, as the only source publishing beyond the "
        "next gameweek." % (shown[0], shown[0] + 1)
        if shown[0] == current_gw and len(shown) > 1 else
        "Every column is FFP's own forecast.",
        "Both are expected points — allowing for the chance he does not start — "
        "so a row sums. **Total** therefore differs slightly from FFP's own "
        "\"Next %d GW\" on the FFP Data tab, which uses FFP for the first week too."
        % len(shown),
        "**#** ranks the sorted column and **Pos RK** ranks **Total** against "
        "every player at the same position, both over these same weeks and "
        "over the whole board — so they move when you change the window or the "
        "sort, but not when you filter.",
    ]
    archived = data.get("archived") or []
    if archived:
        bits.append("From our archive: %s." % ", ".join("GW%d" % g for g in archived))
    if data.get("updated") is not None:
        bits.append("FFP published %s." % format_last_updated(data["updated"]))
    return bits


# =============================================================================
# Odds
# =============================================================================

def goalscorer_table() -> Optional[pd.DataFrame]:
    """Anytime goal/assist probabilities, percentages numeric for colouring."""
    df = get_ffp_goalscorer_odds()
    if df is None or df.empty:
        return None
    return df


def clean_sheet_table() -> Optional[pd.DataFrame]:
    """Clean sheet probability per club, highest first, or None."""
    df = get_ffp_clean_sheet_odds()
    if df is None or df.empty:
        return None
    if 'CS Prob %' not in df.columns or 'Team' not in df.columns:
        return pd.DataFrame()
    return df.sort_values('CS Prob %', ascending=False).reset_index(drop=True)


def format_kickoff(kickoff) -> str:
    """"Saturday, December 6th, 7:30am EST" -- Eastern Time, spelled out."""
    from zoneinfo import ZoneInfo
    try:
        kickoff_dt = pd.to_datetime(kickoff)
        if kickoff_dt.tzinfo is None:
            kickoff_dt = kickoff_dt.replace(tzinfo=ZoneInfo('UTC'))
        k = kickoff_dt.astimezone(ZoneInfo('America/New_York'))
        day = k.day
        suffix = 'th' if 10 <= day % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th')
        time_str = k.strftime("%I:%M%p").lstrip('0').lower()
        return f"{k.strftime('%A')}, {k.strftime('%B')} {day}{suffix}, {time_str} EST"
    except Exception:
        return str(kickoff) if kickoff else ""


def _fixture_gameweeks() -> Dict[Tuple[str, str], int]:
    """``{(home code, away code): gameweek}`` from FPL's own fixture list.

    An ordered pair occurs once a season, so it names its gameweek outright --
    the technique that already proves FFP's and both XIs' gameweek. Empty when
    the fixture list or the bootstrap cannot be read.
    """
    from scripts.common.fixture_helpers import _all_fixtures_min
    try:
        fixtures = _all_fixtures_min()
        teams = {int(t["id"]): t.get("short_name")
                 for t in (get_classic_bootstrap_static() or {}).get("teams", [])}
    except Exception:
        _logger.warning("Match odds: the fixture list could not be read", exc_info=True)
        return {}
    out = {}
    for _, f in fixtures.iterrows():
        h, a = teams.get(int(f["team_h"])), teams.get(int(f["team_a"]))
        if h and a:
            out[(h, a)] = int(f["event"])
    return out


def match_odds(api_key: str, current_gw) -> Dict[str, Any]:
    """Match odds grouped into gameweeks, or why there are none.

    ``status``: ``no_key``, ``failed`` or ``ok``. **Each match takes the
    gameweek FPL's fixture list gives its (home, away) pair.** The grouping
    used to be a date heuristic -- a new gameweek after a five-day gap from the
    first kickoff -- which, measured 2026-12-03, filed Saturday's GW14 matches
    under GW13 because Thursday's Spurs v Fulham (GW13) sat two days before
    them. A match whose clubs cannot be resolved keeps that heuristic, so a
    renamed club costs its label rather than its card.
    """
    from scripts.common.transfer_risk import team_code
    if not api_key:
        return {"status": "no_key"}
    df = get_odds_api_match_odds(api_key)
    if df is None or df.empty:
        return {"status": "failed", "message": (
            "Could not load match odds data. The API may be temporarily "
            "unavailable or rate limited.")}

    def _match(row):
        return {"home": row.get('Home Team', ''), "away": row.get('Away Team', ''),
                "kickoff": row.get('Kickoff', ''),
                "kickoff_text": format_kickoff(row.get('Kickoff', '')),
                "home_pct": row.get('Home Win %', 0) or 0,
                "draw_pct": row.get('Draw %', 0) or 0,
                "away_pct": row.get('Away Win %', 0) or 0}

    if 'Kickoff' not in df.columns:
        return {"status": "ok", "groups": [
            {"gameweek": None, "matches": [_match(r) for _, r in df.iterrows()]}]}

    df = df.copy()
    df['Kickoff_dt'] = pd.to_datetime(df['Kickoff'], errors='coerce')
    df = df.sort_values('Kickoff_dt')
    pairs = _fixture_gameweeks()
    gw_of, gw_num = [], current_gw
    first_date = df['Kickoff_dt'].min()
    for _, row in df.iterrows():
        match_date = row['Kickoff_dt']
        if pd.notna(match_date) and pd.notna(first_date):
            if (match_date - first_date).days > 5:
                gw_num = current_gw + 1
                first_date = match_date
        known = pairs.get((team_code(row.get('Home Team')), team_code(row.get('Away Team'))))
        gw_of.append(known if known is not None else gw_num)
    df['GW'] = gw_of
    return {"status": "ok", "groups": [
        {"gameweek": int(gw), "matches": [_match(r) for _, r in df[df['GW'] == gw].iterrows()]}
        for gw in sorted(df['GW'].unique())]}


# =============================================================================
# Accuracy -- how wrong has each source actually been?
# =============================================================================

SOURCE_LABELS = {
    "blend": "Blended (what the app uses)",
    "rotowire": "Rotowire",
    "ffp": "Fantasy Football Pundit",
    "fpl_ep": "FPL expected points",
}


def _label(source):
    return SOURCE_LABELS.get(source, source)


def gw_list(gws) -> str:
    """'GW1, GW2 and GW3', or 'none'."""
    if not gws:
        return "none"
    labels = [f"GW{g}" for g in gws]
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " and " + labels[-1]


def join_names(items) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    if len(items) <= 1:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def plain_skill(value, reference) -> Optional[Dict[str, Any]]:
    """A raw error score against the no-information baseline, as data.

    ``{"kind": "better"|"worse"|"level", "pct", "baseline"}``. "Brier 0.076"
    is unreadable without knowing what good looks like; against one constant
    for everybody it becomes readable -- and on points, informative: no source
    beats that constant on average miss.
    """
    if not reference:
        return None
    skill = projection_accuracy.skill_against_no_skill(value, reference)
    if skill is None:
        return None
    baseline = reference.get("label", "no information")
    if skill >= 0.02:
        return {"kind": "better", "pct": skill * 100, "baseline": baseline}
    if skill <= -0.02:
        return {"kind": "worse", "pct": abs(skill) * 100, "baseline": baseline}
    return {"kind": "level", "pct": 0.0, "baseline": baseline}


def band_label(interval) -> str:
    """'70-85%' for a calibration bucket."""
    try:
        return "%d–%d%%" % (max(0, round(interval.left * 100)), round(interval.right * 100))
    except Exception:
        return str(interval)


def accuracy_overview() -> Dict[str, Any]:
    """The archive, scored: the confidence note, and what is held when nothing
    is scoreable yet."""
    scored = projection_accuracy.score_archive(common_subset=True)
    note = projection_accuracy.confidence_note(scored)
    out = {"scored": scored, "note": note}
    if scored.empty:
        out.update(empty=True, pre=projection_archive.list_pre(),
                   actuals=projection_archive.list_actuals())
        return out
    out["empty"] = False
    # The same count `confidence_note` reports, and pre-deadline only: a
    # backfill must not buy the page confidence it is refused for fitting.
    out["confident"] = (projection_accuracy.confident_gameweeks(scored)
                        >= projection_accuracy.MIN_GAMEWEEKS_FOR_CONFIDENCE)
    out["backfilled"] = sorted(
        scored.loc[scored["capture"] == "backfill", "gameweek"].unique()
    ) if (scored["capture"] == "backfill").any() else []
    return out


def accuracy_verdicts() -> List[Dict[str, Any]]:
    """Which source is best on each question, compared pairwise and per player."""
    questions = [
        (projection_accuracy.SCOPE_START, "Who starts", "Brier", "{:.3f}"),
        (projection_accuracy.SCOPE_STARTERS, "Points if he starts", "MAE", "{:.2f}"),
    ]
    out = []
    for scope, label, metric, fmt in questions:
        v = projection_accuracy.verdict(scope)
        ref = projection_accuracy.no_skill_reference(scope)
        item = {"question": label, "metric": metric, "fmt": fmt, "verdict": v,
                "best_label": _label(v["best"]) if v.get("best") else None,
                "contenders": [_label(c) for c in v.get("contenders") or []],
                "skill": plain_skill(v.get("value"), ref) if v.get("best") else None}
        out.append(item)
    return out


def head_to_head_tables() -> List[Tuple[str, pd.DataFrame]]:
    out = []
    for scope, label in ((projection_accuracy.SCOPE_START, "Who starts"),
                         (projection_accuracy.SCOPE_STARTERS, "Points if he starts")):
        h2h = projection_accuracy.head_to_head(scope)
        if h2h.empty:
            continue
        out.append((label, pd.DataFrame({
            "Matchup": ["%s  vs  %s" % (_label(r["a"]), _label(r["b"]))
                        for _, r in h2h.iterrows()],
            "Shared players": h2h["n"],
            "Better": [_label(w) if w else "—" for w in h2h["winner"]],
            "By": h2h["difference"].abs(),
            "95% interval": ["%+.3f to %+.3f" % (r["ci_low"], r["ci_high"])
                             for _, r in h2h.iterrows()],
        }).reset_index(drop=True)))
    return out


def glossary() -> Dict[str, Any]:
    """Every metric, which direction is good, and the no-skill baseline each
    is read against -- computed from the archive, not asserted."""
    refs = {
        "Who starts": projection_accuracy.no_skill_reference(projection_accuracy.SCOPE_START),
        "Points if he starts": projection_accuracy.no_skill_reference(
            projection_accuracy.SCOPE_STARTERS),
    }
    rows = [{"Metric": name,
             "Good is": {"lower": "lower", "higher": "higher",
                         "toward zero": "near 0"}.get(direction, direction),
             "What it measures": blurb}
            for key, (name, direction, blurb) in projection_accuracy.METRIC_GLOSSARY.items()]
    baselines = []
    for label, ref in refs.items():
        if not ref:
            continue
        baselines.append(
            "· **%s** — %s (%s) scores %s **%.3f** over %s player-gameweeks."
            % (label, ref["label"], ref["detail"],
               projection_accuracy.METRIC_GLOSSARY[ref["metric"]][0],
               ref["value"], f"{ref['n']:,}"))
    return {"table": pd.DataFrame(rows), "baselines": baselines}


def error_by_source(scored) -> Optional[pd.DataFrame]:
    summary = projection_accuracy.summarise(scored)
    starters = summary[summary["scope"] == projection_accuracy.SCOPE_STARTERS].copy()
    if starters.empty:
        return None
    return pd.DataFrame({
        "Source": starters["source"].map(SOURCE_LABELS).fillna(starters["source"]),
        "GWs": starters["gameweeks"],
        "Players scored": starters["n"],
        "Coverage": starters["coverage"] * 100,
        "MAE": starters["mae"],
        "RMSE": starters["rmse"],
        "Bias": starters["bias"],
        "Rank corr": starters["spearman"],
    }).reset_index(drop=True)


def end_to_end(scored) -> Optional[Dict[str, float]]:
    summary = projection_accuracy.summarise(scored)
    ev = summary[summary["scope"] == projection_accuracy.SCOPE_ALL]
    if ev.empty:
        return None
    row = ev.iloc[0]
    return {"mae": float(row["mae"]), "bias": float(row["bias"]),
            "spearman": float(row["spearman"])}


def start_model(scored) -> Optional[Dict[str, Any]]:
    """The minutes model scored on its own: by source, calibration, cohorts."""
    if scored[scored["scope"] == projection_accuracy.SCOPE_START].empty:
        return None
    summary = projection_accuracy.summarise(scored)
    rows = summary[summary["scope"] == projection_accuracy.SCOPE_START]
    by_source = None
    if not rows.empty:
        by_source = pd.DataFrame({
            "Source": rows["source"].map(SOURCE_LABELS).fillna(rows["source"]),
            "GWs": rows["gameweeks"],
            "Players scored": rows["n"],
            "Coverage": rows["coverage"] * 100,
            "Brier": rows["brier"],
            "Bias": rows["bias"],
            "AUC": rows["auc"],
        }).reset_index(drop=True)
    calib = projection_accuracy.start_calibration()
    calibration = None if calib.empty else pd.DataFrame({
        "Rated to start": calib["bucket"].map(band_label),
        "Players": calib["n"],
        "Predicted": calib["predicted"] * 100,
        "Actually started": calib["actual"] * 100,
        "Gap": calib["gap"] * 100,
    }).reset_index(drop=True)
    cohorts = projection_accuracy.start_cohort_rates()
    cohort_table = None if cohorts.empty else pd.DataFrame({
        "Position": cohorts["position"],
        "Rotowire": cohorts["cohort"],
        "Players": cohorts["n"],
        "Predicted": cohorts["predicted"] * 100,
        "Started": cohorts["actual"] * 100,
        "Constant": cohorts["constant"] * 100,
        "Enough to fit": cohorts["enough_rows"].map({True: "yes", False: "no"}),
    }).reset_index(drop=True)
    return {"by_source": by_source, "calibration": calibration, "cohorts": cohort_table}


def per_gameweek(scored) -> pd.DataFrame:
    detail = scored.copy()
    detail["Source"] = detail["source"].map(SOURCE_LABELS).fillna(detail["source"])
    detail = detail[["gameweek", "Source", "scope", "capture", "n", "mae", "bias", "spearman"]]
    detail.columns = ["GW", "Source", "Scope", "Capture", "N", "MAE", "Bias", "Rank corr"]
    return detail.reset_index(drop=True)


def horizon_length() -> Optional[Dict[str, Any]]:
    """Whether looking further ahead than three gameweeks helps -- it does not."""
    lengths = projection_accuracy.score_horizon_lengths()
    if lengths.empty:
        return None
    verdict = projection_accuracy.horizon_verdict()
    pivot = lengths.pivot_table(index="horizon_weeks", columns="anchor_gw", values="rho")
    table = pd.DataFrame({
        "Window": ["%d GW%s" % (w, " ← ROS" if w == projection_accuracy.ROS_HORIZON_WEEKS
                                else "") for w in pivot.index],
    })
    for anchor in pivot.columns:
        weeks_scored = int(lengths.loc[lengths["anchor_gw"] == anchor,
                                       "weeks_scored"].iloc[0])
        table["GW%d (%dw)" % (anchor, weeks_scored)] = pivot[anchor].values
    table["Mean"] = pivot.mean(axis=1).values

    decay = projection_accuracy.score_horizon_decay()
    decay_table = None
    if not decay.empty and decay["lead_weeks"].nunique() > 1:
        decay_table = decay.rename(columns={
            "target_gw": "Gameweek", "lead_weeks": "Weeks early",
            "rho": "Rank corr", "n": "N"})[
            ["Gameweek", "Weeks early", "Rank corr", "N"]].reset_index(drop=True)
    overlap = projection_accuracy.score_horizon_overlap()
    overlap_table = None
    if not overlap.empty:
        overlap_table = (overlap.groupby("horizon_weeks")[["rho_vs_season", "rho_vs_ros"]]
                         .mean().reset_index())
        overlap_table.columns = ["Window (GW)", "vs season points", "vs the 3GW window"]
    anchors = int(verdict.get("anchors", 0))
    longest = int(lengths["weeks_scored"].max())
    thin = None
    if anchors < 2 or longest < 4:
        thin = ("Thin evidence: %d anchor%s, and the longest outcome window is %d "
                "gameweek%s. A six-week horizon cannot really be judged against "
                "fewer than six weeks of results, so read this as *no reason to "
                "look further ahead* rather than as proof that %d is optimal."
                % (anchors, "" if anchors == 1 else "s", longest,
                   "" if longest == 1 else "s", projection_accuracy.ROS_HORIZON_WEEKS))
    return {"best_weeks": verdict.get("best_weeks", projection_accuracy.ROS_HORIZON_WEEKS),
            "note": verdict.get("note", ""), "table": table,
            "n": int(lengths["n"].max()), "decay": decay_table,
            "overlap": overlap_table, "thin": thin}


def weight_fit() -> Dict[str, Any]:
    """What blend weights would have been best, the smallest supported change,
    and whether an unused source would help."""
    fit = projection_accuracy.fit_blend_weights()
    current_weights = config.PROJECTION_SOURCE_WEIGHTS or {}
    if fit.get("fitted") is None:
        return {"fitted": False,
                "note": fit.get("note") or "Not enough pre-deadline history to fit weights yet.",
                "current": " · ".join(f"{_label(k)} {v:.0%}"
                                      for k, v in current_weights.items() if v > 0)}
    fitted, current = fit["fitted"], fit["current"]
    recommended = fit.get("recommended") or current
    table = pd.DataFrame([{
        "Source": _label(k),
        "Current": current.get(k, 0.0) * 100,
        "Best fit": fitted.get(k, 0.0) * 100,
        "Recommended": recommended.get(k, 0.0) * 100,
    } for k in fitted])
    unused = [k for k, v in current.items() if not v]
    marginals = [m for m in (projection_accuracy.marginal_source_value(k) for k in unused) if m]
    marginal_table = None if not marginals else pd.DataFrame([{
        "Source": _label(m["source"]),
        "At weight": m["weight"] * 100,
        "MAE change": -m["mean"],
        "95% interval": "%+.3f to %+.3f" % (-m["ci_high"], -m["ci_low"]),
        "Helped in": "%d of %d GW" % (m["gameweeks_helped"], m["gameweeks"]),
        "Verdict": "worth adding" if m["supported"] else "no evidence",
    } for m in marginals])
    return {"fitted": True, "fit": fit, "table": table,
            "recommended_changed": recommended != current,
            "recommended_text": " · ".join("%s %.0f%%" % (_label(k), v * 100)
                                           for k, v in recommended.items() if v > 0),
            "band_size": len(fit.get("tie_band") or []),
            "marginals": marginal_table}


# =============================================================================
# One player in detail -- /projections/player/<code>
# =============================================================================
#
# Everything here reads columns the engine already wrote; nothing re-derives a
# number. The start explanation is the engine's own record (`Start_Why*`) of
# which stage set his probability, and the source shares are checked against
# `Proj_Start` by the tests, so the page cannot tell a story the blend did not.

_BLEND_SOURCES = ("rotowire", "ffp", "fpl_ep")
_STATUS_TEXT = {"i": "injured", "s": "suspended", "u": "unavailable (left the club or on loan)",
                "d": "doubtful", "n": "not in the squad"}
_XI_LABELS = {"rotowire": "Rotowire's projected XI", "sportsgambler": "Sportsgambler's projected XI"}


def _pct(v) -> str:
    return "%.0f%%" % (v * 100)


def _source_rows_for(row, weights) -> List[Dict[str, Any]]:
    """Each blended source's 'if he starts' number and its share of his blend.

    A source shares in proportion to its weight among the sources that priced
    him (above zero), which is the engine's own rule; one that did not price
    him is listed with ``value`` None rather than left off, so "not priced"
    reads as an answer and not as a missing bar.
    """
    rows = []
    for key in _BLEND_SOURCES:
        v = _num(row.get("Proj_Start__%s" % key))
        rows.append({"key": key, "label": SOURCE_LABELS.get(key, key),
                     "value": v if (v is not None and v > 0) else None,
                     "weight": float(weights.get(key, 0.0))})
    priced = [r for r in rows if r["value"] is not None and r["weight"] > 0]
    total = sum(r["weight"] for r in priced)
    for r in rows:
        r["share"] = (r["weight"] / total) if (total > 0 and r in priced) else None
    if not priced:
        # The engine's fallback: no weighted source priced him, so FPL's own
        # number (if any) stood in whole.
        fb = next((r for r in rows if r["key"] == "fpl_ep" and r["value"] is not None), None)
        if fb is not None:
            fb["share"] = 1.0
    return rows


def _start_steps(row) -> List[Dict[str, Any]]:
    """How his start probability was reached, stage by stage, from the
    engine's `Start_Why*` record. Plain text; ``**bold**`` only."""
    steps = []
    origin = row.get("Start_Why_From")
    opinion = _num(row.get("Start_Why_Opinion"))
    before_cap = _num(row.get("Start_Why_Before_Cap"))
    final = _num(row.get("Start_Pct"))
    decided = row.get("Start_Why")
    pos = row.get("Position") or row.get("Pos")
    if opinion is None or final is None:
        return [{"stage": "unknown", "value": None,
                 "text": "The engine recorded no start reasoning for him."}]

    if origin == "ffp":
        text = "Fantasy Football Pundit's start model rates him **%s** to start." % _pct(opinion)
    elif origin == "fpl_ep":
        text = ("No start model priced him, so FPL's own chance of playing, "
                "**%s**, is the opinion." % _pct(opinion))
    elif origin == "listed":
        text = ("No start model priced him, but a projected XI names him, which "
                "is worth his position's floor of **%s**." % _pct(opinion))
    elif origin == "split":
        text = ("No start model priced him and the two projected XIs disagree, "
                "so he sits at the even-money **%s**." % _pct(opinion))
    else:
        text = ("Nothing priced him or listed him, so he is assumed to start "
                "(**%s**) -- with no projection, that costs nothing." % _pct(opinion))
    steps.append({"stage": origin or "default", "value": opinion, "text": text})

    if before_cap is not None and abs(before_cap - opinion) > 1e-9:
        if before_cap > opinion:
            steps.append({"stage": "listed_floor", "value": before_cap, "text": (
                "Rotowire lists him as a starter, which raises him to the %s floor "
                "of **%s**." % (pos or "position", _pct(before_cap)))})
        else:
            implied = _num(row.get("Start_Pct__rotowire"))
            steps.append({"stage": "omitted", "value": before_cap, "text": (
                "He is not among the expected starters at a club Rotowire covers%s, "
                "which pulls him down to **%s**." % (
                    (" (that omission alone implies %s)" % _pct(implied)) if implied is not None else "",
                    _pct(before_cap)))})

    if before_cap is not None and abs(final - before_cap) > 1e-9:
        if decided == "status":
            status = str(row.get("status") or "")
            steps.append({"stage": "status", "value": final, "text": (
                "FPL lists him as **%s**, so he cannot start: **0%%**."
                % _STATUS_TEXT.get(status, "out"))})
        else:
            chance = _num(row.get("chance_of_playing_next_round"))
            steps.append({"stage": "availability", "value": final, "text": (
                "FPL gives him a %s chance of playing, which caps him at **%s**."
                % (_pct(chance / 100.0) if chance is not None else "reduced", _pct(final)))})
    return steps


def _xi_votes(row) -> List[Dict[str, Any]]:
    out = []
    for key, label in _XI_LABELS.items():
        v = _num(row.get("Start_XI__%s" % key))
        out.append({"key": key, "label": label,
                    "vote": None if v is None else ("in" if v > 0 else "out")})
    return out


def _fixture_run(row, horizon, blended, current_gw) -> Dict[str, Any]:
    """His next gameweeks from the Horizon grid (FFP's per-gameweek forecast,
    current gameweek replaced by the engine's `Proj`), with FFP's difficulty.

    Each week also carries ``if_starts``: FFP's conditional forecast
    (`StartingPredicted`), and for the current gameweek the engine's
    `Proj_Start`, so a dip can be read as a start doubt or a hard fixture.
    The totals are sums of these weeks, which are FFP's forecast; the board's
    `Proj_Next3` is a blend of sources and is reported beside them, labelled,
    rather than silently disagreeing.
    """
    pid = _num(row.get("Player_ID"))
    if horizon is None or not getattr(horizon, "ok", False) or pid is None:
        return {"ok": False, "reason": "Fantasy Football Pundit's six-week forecast is not available."}
    try:
        points, fixtures, fdr, _counts = _horizon_frames(horizon, blended, current_gw)
    except Exception:
        _logger.warning("Player detail: the horizon grid could not be built", exc_info=True)
        return {"ok": False, "reason": "The six-week forecast could not be read."}
    pid = int(pid)
    if points is None or pid not in points.index:
        return {"ok": False, "reason": "Fantasy Football Pundit has no forecast for him."}

    cond = None
    hdf = getattr(horizon, "df", None)
    if isinstance(hdf, pd.DataFrame) and {"Player_ID", "FFP_GW", "StartingPredicted"} <= set(hdf.columns):
        h = hdf[pd.to_numeric(hdf["Player_ID"], errors="coerce") == pid]
        if not h.empty:
            cond = (h.assign(FFP_GW=pd.to_numeric(h["FFP_GW"], errors="coerce"),
                             StartingPredicted=pd.to_numeric(h["StartingPredicted"], errors="coerce"))
                     .groupby("FFP_GW")["StartingPredicted"].sum(min_count=1))

    gws = [g for g in horizon.gameweeks() if g in points.columns]
    weeks = []
    for g in gws:
        fx = fixtures.loc[pid, g] if (fixtures is not None and pid in fixtures.index
                                      and g in fixtures.columns) else None
        fx = fx if isinstance(fx, list) else []
        if int(g) == int(current_gw):
            if_starts = _num(row.get("Proj_Start"))
        else:
            if_starts = _num(cond.get(g)) if cond is not None else None
        weeks.append({"gw": int(g), "points": _num(points.loc[pid, g]),
                      "if_starts": if_starts if fx else None,
                      "fixtures": fx,
                      "difficulty": _num(fdr.loc[pid, g]) if (fdr is not None and pid in fdr.index
                                                             and g in fdr.columns) else None})
    if not weeks:
        return {"ok": False, "reason": "Fantasy Football Pundit has no forecast for him."}

    def _total(n):
        vals = [w["points"] for w in weeks[:n] if w["points"] is not None]
        return round(sum(vals), 2) if vals else None
    return {"ok": True, "weeks": weeks, "reason": None,
            "next3": _total(3), "next6": _total(6),
            "board_next3": _num(row.get("Proj_Next3"))}


_ELEMENT_POS = {1: "G", 2: "D", 3: "M", 4: "F"}
#: A player with fewer minutes than this is left out of the positional field:
#: three full games, so a cameo's per-90 rate does not set the scale.
SEASON_FIELD_MIN_MINUTES = 270
_POS_NAMES = {"G": "goalkeepers", "D": "defenders", "M": "midfielders", "F": "forwards"}


def _per90(value, minutes):
    return (value * 90.0 / minutes) if (value is not None and minutes) else None


def _season_field(bootstrap) -> pd.DataFrame:
    """Every player's season figures from the bootstrap, one row per code."""
    rows = []
    for e in ((bootstrap or {}).get("elements") or []):
        minutes = _num(e.get("minutes"))
        pts = _num(e.get("total_points"))
        xgi = _num(e.get("expected_goal_involvements"))
        rows.append({"code": e.get("code"), "pos": _ELEMENT_POS.get(e.get("element_type")),
                     "minutes": minutes, "pp90": _per90(pts, minutes),
                     "xgi90": _per90(xgi, minutes), "form": _num(e.get("form")),
                     "price": (_num(e.get("now_cost")) / 10.0) if _num(e.get("now_cost")) is not None else None})
    return pd.DataFrame(rows)


def _played_gameweeks(bootstrap) -> int:
    return sum(1 for ev in ((bootstrap or {}).get("events") or []) if ev.get("finished"))


def _season_strips(code, pos, bootstrap) -> List[Dict[str, Any]]:
    """Where he sits among his position on five figures: a percentile (share
    of the field he is above, ties counted half) and the field's median.

    The field is his position with at least `SEASON_FIELD_MIN_MINUTES`; a
    player below that is still placed, against it. Minutes are per finished
    gameweek. A figure FPL did not give is left out, never
    placed at 0.
    """
    field = _season_field(bootstrap)
    if field.empty or pos is None:
        return []
    played = _played_gameweeks(bootstrap)
    # Per finished gameweek, not a share of 90: a double gameweek makes a
    # share read over 100%.
    field["share"] = (field["minutes"] / played) if played else np.nan
    me = field[field["code"] == code]
    if me.empty:
        return []
    me = me.iloc[0]
    pool = field[(field["pos"] == pos) & (pd.to_numeric(field["minutes"], errors="coerce") >= SEASON_FIELD_MIN_MINUTES)]
    specs = [("pp90", "Points per 90", "%.1f"), ("xgi90", "xGI per 90", "%.2f"),
             ("share", "Minutes per gameweek", "%.0f"), ("form", "Form", "%.1f"), ("price", "Price", "£%.1fm")]
    out = []
    for key, label, fmt in specs:
        v = _num(me.get(key))
        vals = pd.to_numeric(pool[key], errors="coerce").dropna()
        if v is None or len(vals) < 5:
            continue
        pct = float(((vals < v).sum() + 0.5 * (vals == v).sum()) / len(vals))
        med = float(vals.median())
        show = (lambda x: "%.0f%%" % (x * 100)) if fmt is None else (lambda x, f=fmt: f % x)
        out.append({"key": key, "label": label, "value": v, "display": show(v),
                    "pct": pct, "median": med, "median_display": show(med), "n": int(len(vals))})
    return out


def _season(row, bootstrap) -> Dict[str, Any]:
    """His season so far, from FPL's bootstrap joined on `code`. Each field is
    None when FPL did not say, never 0."""
    el = None
    code = _num(row.get("Player_Code"))
    for e in ((bootstrap or {}).get("elements") or []):
        if code is not None and e.get("code") == int(code):
            el = e
            break
    if el is None:
        return {"ok": False, "reason": "FPL's player list could not be read."}
    minutes = _num(el.get("minutes"))
    points = _num(el.get("total_points"))
    pos = _ELEMENT_POS.get(el.get("element_type")) or row.get("Position")
    return {"ok": True, "points": points, "minutes": minutes, "starts": _num(el.get("starts")),
            "form": _num(el.get("form")), "ppg": _num(el.get("points_per_game")),
            "pp90": _per90(points, minutes),
            "goals": _num(el.get("goals_scored")), "assists": _num(el.get("assists")),
            "clean_sheets": _num(el.get("clean_sheets")),
            "xgi": _num(el.get("expected_goal_involvements")),
            "owned_pct": _num(el.get("selected_by_percent")),
            "price": (_num(el.get("now_cost")) / 10.0) if _num(el.get("now_cost")) is not None else None,
            "fpl_xp": _num(el.get("ep_next")),
            "field": _POS_NAMES.get(pos, "his position"),
            "field_min_minutes": SEASON_FIELD_MIN_MINUTES,
            "strips": _season_strips(int(code), pos, bootstrap)}


def _track_record(code, pid, current_gw, archive=None, pos=None) -> Dict[str, Any]:
    """What the app projected for him before each deadline against what he
    scored, from `archive/projections/`. Pre-deadline rows join on the code;
    snapshots from before GW10 carry no code, so those join on the Classic
    `player_id` (stable within a season, and what the accuracy harness joins
    on), checked against his position so a renumbered id cannot attach
    someone else. Actuals are Classic-space and join on `player_id`. A
    gameweek with no snapshot has ``proj`` None -- a gap, never a zero.
    """
    archive = archive or projection_archive
    weeks = []
    for gw in range(1, int(current_gw) + 1):
        try:
            pre, _m = archive.load_pre(gw)
        except Exception:
            pre = None
        proj = start = None
        snap_pid = None
        has_pre = pre is not None and not pre.empty
        if has_pre:
            if "player_code" in pre.columns:
                hit = pre[pd.to_numeric(pre["player_code"], errors="coerce") == code]
            elif pid is not None and "player_id" in pre.columns:
                hit = pre[pd.to_numeric(pre["player_id"], errors="coerce") == pid]
                if pos is not None and "position" in hit.columns:
                    hit = hit[hit["position"] == pos]
            else:
                hit = pre.iloc[0:0]
            if not hit.empty:
                r = hit.iloc[0]
                proj, start = _num(r.get("proj")), _num(r.get("start_pct"))
                snap_pid = _num(r.get("player_id"))
        points = started = minutes = None
        if gw < int(current_gw):
            try:
                act, _m = archive.load_actuals(gw)
            except Exception:
                act = None
            key = snap_pid if snap_pid is not None else pid
            if act is not None and not act.empty and key is not None and "player_id" in act.columns:
                mine = act[pd.to_numeric(act["player_id"], errors="coerce") == int(key)]
                if not mine.empty:
                    points = float(pd.to_numeric(mine["points"], errors="coerce").sum())
                    minutes = float(pd.to_numeric(mine.get("minutes"), errors="coerce").sum()) if "minutes" in mine else None
                    started = bool(pd.to_numeric(mine.get("started"), errors="coerce").max() > 0) if "started" in mine else None
                elif has_pre or act is not None:
                    points = None
        weeks.append({"gw": gw, "proj": proj, "start_pct": start, "points": points,
                      "minutes": minutes, "started": started, "snapshot": has_pre})
    both = [w for w in weeks if w["proj"] is not None and w["points"] is not None]
    summary = None
    if both:
        p = sum(w["proj"] for w in both) / len(both)
        a = sum(w["points"] for w in both) / len(both)
        summary = {"n": len(both), "mean_proj": round(p, 2), "mean_points": round(a, 2),
                   "bias": round(a - p, 2)}
    return {"ok": any(w["proj"] is not None or w["points"] is not None for w in weeks),
            "weeks": weeks, "summary": summary,
            "missing": [w["gw"] for w in weeks if not w["snapshot"]],
            "reason": None}


#: Alternatives: same position, within this many £m of his price.
ALT_PRICE_BAND = 0.5
ALT_COUNT = 5
ALT_NEAREST = 15


def _alternatives(blended, row) -> Dict[str, Any]:
    """The best players at his position within `ALT_PRICE_BAND` of his price
    (or the nearest `ALT_NEAREST` by price, where that finds too few), by the
    board's `Proj_Next3`, with him placed among them."""
    price = _num(row.get("now_cost"))
    pos = row.get("Position")
    if price is None or pos is None or "Proj_Next3" not in blended.columns:
        return {"ok": False, "reason": "His price or position is not known.", "rows": []}
    price /= 10.0
    cost = pd.to_numeric(blended.get("now_cost"), errors="coerce") / 10.0
    same = blended[blended["Position"] == pos].assign(_gap=(cost - price).abs())
    band = same[same["_gap"] <= ALT_PRICE_BAND + 1e-9].copy()
    width = ALT_PRICE_BAND
    if len(band) <= ALT_COUNT:
        # Too few at his price (the most expensive players): the nearest
        # fifteen by price instead, and say how wide that went.
        band = same.nsmallest(ALT_NEAREST, "_gap", keep="first").copy()
        width = round(float(band["_gap"].max()), 1) if not band.empty else ALT_PRICE_BAND
    band["_next3"] = pd.to_numeric(band["Proj_Next3"], errors="coerce")
    band = band[band["_next3"].notna()].sort_values("_next3", ascending=False, kind="mergesort")
    codes = pd.to_numeric(band["Player_Code"], errors="coerce")
    me = int(row.get("Player_Code"))
    top = band.head(ALT_COUNT)
    if me not in set(pd.to_numeric(top["Player_Code"], errors="coerce")):
        top = pd.concat([top, band[codes == me]])
    from scripts.common.display_names import display_of
    rows = []
    for _, r in top.iterrows():
        c = int(r["Player_Code"])
        rows.append({"code": c, "name": display_of(r), "team": r.get("Team"),
                     "price": _num(r.get("now_cost")) / 10.0 if _num(r.get("now_cost")) is not None else None,
                     "start_pct": _num(r.get("Start_Pct")), "proj": _num(r.get("Proj")),
                     "next3": _num(r.get("Proj_Next3")), "me": c == me,
                     "rank": int((band["_next3"] > r["_next3"]).sum()) + 1})
    return {"ok": True, "rows": rows, "band": width, "of": int(len(band)),
            "price": price, "pos": pos}


def _board_nav(board, code) -> Dict[str, Any]:
    """His place on the board (its own order: `Proj`, best first) and the
    players either side, so the page can step through it."""
    if board is None or board.empty or "_code" not in board.columns:
        return {}
    codes = pd.to_numeric(board["_code"], errors="coerce").tolist()
    if code not in codes:
        return {}
    i = codes.index(code)

    def _at(j):
        if 0 <= j < len(codes) and not pd.isna(codes[j]):
            return {"code": int(codes[j]), "name": str(board.iloc[j]["Player"])}
        return None
    r = board.iloc[i]
    return {"rank": _num(r.get("#")), "pos_rank": _num(r.get("Pos RK")), "of": int(len(board)),
            "pos_of": int((board["Pos"] == r.get("Pos")).sum()),
            "prev": _at(i - 1), "next": _at(i + 1)}


def _verdict(row, start, run, nav) -> str:
    """One sentence: the most important thing about him this gameweek.
    Built from the engine's own record, like the steps it heads."""
    status = str(row.get("status") or "")
    pct = _num(row.get("Start_Pct"))
    proj = _num(row.get("Proj"))
    if_starts = _num(row.get("Proj_Start"))
    if status in ("i", "s", "u", "n"):
        return "**Out this gameweek**: FPL lists him as %s." % _STATUS_TEXT.get(status, "unavailable")
    if pct is None or proj is None:
        return "No source projected him this gameweek."
    xis = {x["key"]: x["vote"] for x in start.get("xis", [])}
    decided = start.get("decided")
    if pct < 0.5:
        why = []
        if decided == "availability":
            chance = _num(row.get("chance_of_playing_next_round"))
            why.append("FPL gives him a %s chance of playing" % (_pct(chance / 100.0) if chance is not None else "reduced"))
        else:
            if xis.get("rotowire") == "out" and xis.get("sportsgambler") == "out":
                why.append("both projected XIs leave him out")
            elif xis.get("sportsgambler") == "out" or xis.get("rotowire") == "out":
                who = "Sportsgambler" if xis.get("sportsgambler") == "out" else "Rotowire"
                why.append("%s leaves him out" % who)
            if decided == "omitted" and xis.get("rotowire") is None:
                why.append("Rotowire doesn't list him")
            if not why:
                why.append({"split": "the projected XIs disagree",
                            "ffp": "Fantasy Football Pundit's model doubts him"}.get(decided, "the sources doubt him"))
        tail = (" Worth **%.2f** if he does." % if_starts) if if_starts else ""
        return "Rated to **start only %s**: %s.%s" % (_pct(pct), " and ".join(why), tail)
    rank = ""
    if nav.get("pos_rank"):
        rank = ", **#%d of %d** %s this gameweek" % (nav["pos_rank"], nav["pos_of"],
                                                     _POS_NAMES.get(row.get("Position"), "at his position"))
    lead = "**%s** to start and **%.2f** expected points%s." % (_pct(pct), proj, rank)
    if run.get("ok") and run.get("weeks"):
        diffs = [w["difficulty"] for w in run["weeks"][1:4] if w["difficulty"] is not None]
        if diffs:
            avg = sum(diffs) / len(diffs)
            if avg <= 2.5:
                lead += " An easy run follows."
            elif avg >= 3.75:
                lead += " A hard run follows."
    if status == "d" and row.get("news"):
        lead += " A doubt: %s." % str(row.get("news")).rstrip(".")
    return lead


def player_detail(blended, code, current_gw, horizon=None, weights=None,
                  bootstrap=None, board=None, archive=None) -> Dict[str, Any]:
    """One player's projection explained: sources, start probability, the
    next six gameweeks, his season against his position, his projection
    track record and the alternatives at his price. Keyed on `Player_Code`.

    ``ok`` False with a ``reason`` when the code is not on the board.
    """
    from scripts.common.display_names import display_of
    if blended is None or blended.empty or "Player_Code" not in blended.columns:
        return {"ok": False, "reason": "The projection board could not be built."}
    codes = pd.to_numeric(blended["Player_Code"], errors="coerce")
    match = blended[codes == code]
    if match.empty:
        return {"ok": False, "reason": "No player with that code is on this gameweek's board."}
    row = match.iloc[0]
    weights = dict(weights if weights is not None else getattr(config, "PROJECTION_SOURCE_WEIGHTS", {}))
    chance = _num(row.get("chance_of_playing_next_round"))
    start = {"pct": _num(row.get("Start_Pct")), "decided": row.get("Start_Why"),
             "origin": row.get("Start_Why_From"),
             "opinion": _num(row.get("Start_Why_Opinion")),
             "before_cap": _num(row.get("Start_Why_Before_Cap")),
             # What a Rotowire omission alone implies (only where it acted).
             "implied_omission": (_num(row.get("Start_Pct__rotowire"))
                                  if row.get("Start_Why") == "omitted" or (
                                      _num(row.get("Start_Why_Before_Cap")) is not None
                                      and _num(row.get("Start_Why_Opinion")) is not None
                                      and _num(row.get("Start_Why_Before_Cap")) < _num(row.get("Start_Why_Opinion")))
                                  else None),
             "ceiling": (chance / 100.0) if chance is not None else None,
             "steps": _start_steps(row), "xis": _xi_votes(row)}
    run = _fixture_run(row, horizon, blended, current_gw)
    nav = _board_nav(board, int(code))
    pid = _num(row.get("Player_ID"))
    return {
        "ok": True, "gameweek": int(current_gw),
        "player": {"code": int(code), "name": display_of(row), "full_name": str(row.get("Player", "")),
                   "team": row.get("Team"), "pos": row.get("Position"),
                   "status": row.get("status"), "news": row.get("news") or None,
                   "chance": chance},
        "verdict": _verdict(row, start, run, nav),
        "projection": {"proj": _num(row.get("Proj")), "proj_start": _num(row.get("Proj_Start")),
                       "start_pct": _num(row.get("Start_Pct")), "proj_next3": _num(row.get("Proj_Next3")),
                       "src": row.get("Proj_Src") or None, "spread": _num(row.get("Proj_Spread"))},
        "sources": _source_rows_for(row, weights),
        "start": start,
        "run": run,
        "season": _season(row, bootstrap),
        "history": _track_record(int(code), int(pid) if pid is not None else None, current_gw, archive,
                                 pos=row.get("Position")),
        "alternatives": _alternatives(blended, row),
        "nav": nav,
    }


def player_view(code, current_gw, rotowire_url) -> Dict[str, Any]:
    """`player_detail` on this gameweek's board, fetched the way the Blended
    tab fetches it."""
    data = blended_board(current_gw, rotowire_url)
    if data["status"] != "ok":
        return {"ok": False, "reason": data["message"]}
    try:
        horizon = get_ffp_horizon()
    except Exception:
        _logger.warning("Player detail: the FFP horizon could not be read", exc_info=True)
        horizon = None
    try:
        bootstrap = get_classic_bootstrap_static()
    except Exception:
        _logger.warning("Player detail: the FPL bootstrap could not be read", exc_info=True)
        bootstrap = None
    return player_detail(data["blended"], code, current_gw, horizon, bootstrap=bootstrap,
                         board=data["board"])


# -- His place in your leagues --------------------------------------------------
#
# A separate call from the detail: resolving every rival's Classic squad is
# slow cold, and the rest of the page must not wait on it. Each format is its
# own block with its own "could not check" state -- an unreadable league is
# never "not owned".

_DRAFT_STATE_TEXT = {"o": "owned", "a": "available", "l": "locked"}


def _draft_league_block(code) -> Dict[str, Any]:
    league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
    entry_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
    if not league_id:
        return {"configured": False}
    try:
        draft_id = (code_maps().code_to_draft_id or {}).get(int(code))
    except Exception:
        draft_id = None
    if draft_id is None:
        return {"configured": True, "ok": False, "reason": "He has no Draft id yet."}
    try:
        states = get_league_element_states(league_id) or {}
    except Exception:
        states = {}
    if not states:
        return {"configured": True, "ok": False,
                "reason": "The Draft league's player states could not be read."}
    state = states.get(int(draft_id))
    if state is None:
        return {"configured": True, "ok": False, "reason": "The Draft league does not list him."}
    owner = state.get("owner")
    mine = owner is not None and entry_id is not None and str(owner) == str(entry_id)
    owner_name = None
    if owner is not None and not mine:
        try:
            from scripts.common.fpl_draft_api import get_league_entries
            owner_name = (get_league_entries(league_id) or {}).get(int(owner))
        except Exception:
            owner_name = None
    status = state.get("status")
    if mine:
        headline, link = "On your Draft roster", {"to": "/draft/team", "label": "Team analysis"}
    elif status == "o":
        headline = "Owned by %s" % (owner_name or "a league rival")
        link = {"to": "/draft/trades", "label": "Trade analyzer"}
    elif status == "l":
        headline = "Locked until the next waiver"
        link = {"to": "/draft/waivers", "label": "Waiver wire"}
    else:
        headline, link = "Available", {"to": "/draft/waivers", "label": "Waiver wire"}
    return {"configured": True, "ok": True, "status": status,
            "status_text": _DRAFT_STATE_TEXT.get(status, status), "mine": mine,
            "owner": owner_name, "in_trade": bool(state.get("in_accepted_trade")),
            "headline": headline, "link": link}


def _classic_league_block(code, current_gw) -> Dict[str, Any]:
    team_id = getattr(config, "FPL_CLASSIC_TEAM_ID", None)
    if not team_id:
        return {"configured": False}
    try:
        classic_id = (code_maps().code_to_classic_id or {}).get(int(code))
    except Exception:
        classic_id = None
    if classic_id is None:
        return {"configured": True, "ok": False, "reason": "He has no Classic id."}
    out: Dict[str, Any] = {"configured": True}
    try:
        res = resolve_classic_squad(int(team_id), get_classic_bootstrap_static(), current_gw)
    except Exception:
        _logger.warning("Player leagues: own Classic squad", exc_info=True)
        res = None
    if res is None or not res.ok:
        return {"configured": True, "ok": False, "reason": "Your Classic squad could not be read."}
    mine = any(p.get("element") == classic_id for p in (res.picks or []))
    out.update({"ok": True, "mine": mine, "stale": bool(res.is_stale),
                "headline": "In your Classic squad" if mine else "Not in your Classic squad",
                "link": {"to": "/classic/team" if mine else "/classic/transfers",
                         "label": "Team analysis" if mine else "Transfer suggestions"}})

    leagues = list(getattr(config, "FPL_CLASSIC_LEAGUE_IDS", None) or [])
    if leagues:
        first = leagues[0]
        lid = first.get("id") if isinstance(first, dict) else first
        lname = first.get("name") if isinstance(first, dict) else None
        try:
            from scripts.classic import league_analysis_service as las
            lg = las.league(int(lid))
            squads = las._resolve_league_squads(lg["team_ids"], current_gw, team_id) if lg else {}
        except Exception:
            _logger.warning("Player leagues: mini-league squads", exc_info=True)
            lg, squads = None, {}
        if lg and squads:
            owners = sum(1 for meta in squads.values()
                         if any(p.get("element") == classic_id for p in (meta.get("picks") or [])))
            out["mini_league"] = {"ok": True, "name": lg.get("name") or lname,
                                  "owners": owners, "of": len(squads)}
        else:
            out["mini_league"] = {"ok": False, "name": lname,
                                  "reason": "The mini-league's squads could not be read."}
    return out


def player_leagues(code, current_gw) -> Dict[str, Any]:
    """His standing in the configured Draft league and Classic squad and
    mini-league, each independently fallible."""
    return {"draft": _draft_league_block(code),
            "classic": _classic_league_block(code, current_gw)}


def player_index(current_gw, rotowire_url) -> Dict[str, Any]:
    """Every player on this gameweek's board, small enough to search in the
    browser: code, rendered and legal name, club, position, the board's
    projection and rank. In the board's own order."""
    data = blended_board(current_gw, rotowire_url)
    if data["status"] != "ok":
        return {"ok": False, "reason": data["message"], "players": []}
    board = data["board"]
    players = []
    for _, r in board.iterrows():
        code = _num(r.get("_code"))
        if code is None:
            continue
        players.append({"code": int(code), "name": str(r.get("Player") or ""),
                        "full_name": str(r.get("_search_name") or ""),
                        "team": r.get("Team"), "pos": r.get("Pos"),
                        "proj": _num(r.get("Proj")), "start_pct": _num(r.get("Start %")),
                        "rank": _num(r.get("#")), "pos_rank": _num(r.get("Pos RK"))})
    return {"ok": True, "gameweek": int(current_gw), "players": players}
