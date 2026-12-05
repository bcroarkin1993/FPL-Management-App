"""The Draft Helper, computed: the season board, its transfer-risk discount and
FPL's own draft rank beside it.

``scripts/draft/draft_helper.py`` renders from this module, as does the React
app through ``api/routers/draft_helper.py``; the golden harness freezes the
legacy board as it renders (``figures.helper_figures``), so an unchanged
baseline is the proof this extraction moved nothing.

What is *not* here is the board's state -- which players are Taken and which
are Mine. That belongs to whoever is drafting: Streamlit session state for the
legacy page, the browser for the React one. Every function takes it as an
argument rather than reading it.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd

import config
from scripts.common.analytics import _claim_reference_rows
from scripts.common.data_validation import check_merge_match_rate, format_issues
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_draft_api import get_fpl_player_mapping
from scripts.common.memo import memo
from scripts.common.scraping import (
    club_news_cache_status,
    get_club_transfer_news,
    get_transfer_news,
    transfer_news_cache_status,
)
from scripts.common.transfer_risk_app import (
    build_inbound_competition,
    build_transfer_risk,
    get_pl_team_names,
)
from scripts.common.utils import get_rotowire_season_rankings

_logger = get_logger("fpl_app.draft.draft_helper")

#: How deep to scan for transfer news by default. One request per player, so
#: this is a real cost -- and beyond a couple of hundred names a draft board is
#: not going to reach anybody anyway.
DEFAULT_SCAN_DEPTH = 150

#: Measured throughput of the parallel fetcher (150 players in ~8s), rounded up
#: a little so the estimate errs toward overpromising time rather than under.
SECONDS_PER_PLAYER = 0.07

RISK_COLUMNS = ["Transfer_Risk", "Transfer_Mult", "Transfer_Destination",
                "Transfer_Outlets", "Transfer_Note"]
MINUTES_COLUMNS = ["Minutes_Mult", "Competition"]
_KEY = ["Player", "Team", "Position"]

#: The board's columns, by whether a scan has produced risk data. Risk sits
#: immediately after Position: it is the reason the board is ordered the way it
#: is, so it must be readable without scrolling past three numeric columns.
RISK_BOARD_COLUMNS = ["Rank", "RW Rank", "FPL Rank", "Δ", "Player", "Team", "Position",
                      "Risk", "Transfer Note", "Points", "Adj Points",
                      "PP/90", "Pos Rank", "Taken", "Mine"]
PLAIN_BOARD_COLUMNS = ["Rank", "FPL Rank", "Δ", "Player", "Team", "Position",
                       "Points", "PP/90", "Pos Rank", "Taken", "Mine"]

#: Column help, shared by both frontends.
COLUMN_HELP = {
    "Rank": "Overall Rank",
    "Points": "Rotowire projected season points, undiscounted",
    "RW Rank": "Rotowire's original overall rank",
    "FPL Rank": ("FPL's own draft_rank — the order absent managers' picks are "
                 "auto-made in when they have set no watchlist. Blank means FPL "
                 "has not ranked him, not that he is unranked by us."),
    "Δ": ("FPL Rank minus this board's rank. Positive means we rate him "
          "higher than FPL does, so he may last longer in the draft than "
          "his value suggests. Note FPL's rank leans on last season's "
          "points, so it systematically buries promoted-club players — "
          "measured 2026-09-24, the five largest positive deltas were all "
          "Coventry and Ipswich defenders. Read a big gap as a difference "
          "in method before reading it as an edge."),
    "Adj Points": "Season points after the transfer-risk discount",
    "Risk": "Chance he leaves the Premier League, weighted by destination",
    "Transfer Note": "Destination and how many outlets report it",
}


def player_key(row) -> str:
    """Unique key for a player row to persist selection reliably."""
    return f"{row.get('Player','')}|{row.get('Team','')}|{row.get('Position','')}"


# ---------------------------------------------------------------------------
# The board
# ---------------------------------------------------------------------------
def load_rankings() -> pd.DataFrame:
    """Rotowire's season Top 400, typed and de-duplicated (best rank kept).

    Raises where the configured URL is missing or the fetch fails; both
    frontends say so rather than render an empty board.
    """
    url = getattr(config, "ROTOWIRE_SEASON_RANKINGS_URL", None)
    if not url:
        raise LookupError("Missing `config.ROTOWIRE_SEASON_RANKINGS_URL`. Please set it "
                          "to your Rotowire season rankings page.")
    rankings = get_rotowire_season_rankings(url, limit=400).copy()
    for c in ["Overall Rank", "FW Rank", "MID Rank", "DEF Rank", "GK Rank",
              "Price", "TSB %", "Points", "PP/90", "Pos Rank", "Value"]:
        if c in rankings.columns:
            rankings[c] = pd.to_numeric(rankings[c], errors="coerce")
    if "Overall Rank" in rankings.columns:
        rankings = rankings.rename(columns={"Overall Rank": "Rank"})
    for col in ["Rank", "Player", "Team", "Position", "Points", "PP/90", "Pos Rank"]:
        if col not in rankings.columns:
            rankings[col] = pd.NA
    for col in ("Rank", "Points", "PP/90", "Pos Rank"):
        rankings[col] = pd.to_numeric(rankings[col], errors="coerce")
    return rankings.sort_values(["Rank", "Player"], na_position="last").drop_duplicates(
        subset=_KEY, keep="first")


@memo(ttl=3600)
def fpl_draft_board() -> pd.DataFrame:
    """FPL's own draft board: one row per element with its `draft_rank`.

    `draft_rank` is the order an absent manager's picks are auto-made in when
    they have set no watchlist -- so it is not just a second opinion, it is what
    actually happens to the players nobody is at the keyboard for.

    Empty frame on failure: the board renders exactly as it did before.
    """
    try:
        mapping = get_fpl_player_mapping()
    except Exception:
        _logger.warning("Could not load the FPL draft board", exc_info=True)
        return pd.DataFrame()
    if not mapping:
        return pd.DataFrame()
    df = pd.DataFrame([
        {"Player": v.get("Player"), "Web_Name": v.get("Web_Name"),
         "Team": v.get("Team"), "Position": v.get("Position"),
         "Draft_Rank": v.get("Draft_Rank")}
        for v in mapping.values()
    ])
    df["Draft_Rank"] = pd.to_numeric(df["Draft_Rank"], errors="coerce")
    return df.dropna(subset=["Draft_Rank"])


def attach_draft_rank(rankings: pd.DataFrame) -> pd.DataFrame:
    """Join FPL's `draft_rank` onto the Rotowire board as `FPL Rank`.

    The board carries no element id, so this is a cross-source name merge and
    goes through `_claim_reference_rows()` like every other one -- never a
    hand-rolled ladder. A board is read by eye during a live draft, and a
    surname collision would put another player's rank beside this one with
    nothing on screen to suggest it.

    A missing rank stays missing. The two boards also disagree by method: FPL's
    rank leans on last season's points, so promoted-club players sit near the
    bottom of it regardless of their projection (see `COLUMN_HELP["Δ"]`).
    """
    result = rankings.copy()
    result["FPL Rank"] = pd.NA
    board = fpl_draft_board()
    if board.empty or "Player" not in result.columns:
        return result
    try:
        claims = _claim_reference_rows(
            result, board, name_col="Player", ref_name_col="Player",
            ref_team_col="Team", ref_web_col="Web_Name", source_name="FPL draft_rank",
        )
    except Exception:
        _logger.warning("Could not match the board against FPL draft ranks", exc_info=True)
        return result
    for idx, ref_idx in claims.items():
        result.at[idx, "FPL Rank"] = board.at[ref_idx, "Draft_Rank"]
    result["FPL Rank"] = pd.to_numeric(result["FPL Rank"], errors="coerce")
    issues = check_merge_match_rate(len(claims), len(board), "FPL draft_rank -> board",
                                    input_rows=len(result))
    if issues:
        _logger.warning(format_issues(issues))
    return result


def with_fpl_rank(rankings: pd.DataFrame) -> pd.DataFrame:
    """`FPL Rank`, plus `Δ` against the *final* Rank -- after any transfer-risk
    re-ranking, because that is the order on screen, and a delta measured
    against a different ordering than the one displayed is worse than none."""
    rankings = attach_draft_rank(rankings)
    if "FPL Rank" in rankings.columns:
        rankings["Δ"] = (pd.to_numeric(rankings["FPL Rank"], errors="coerce")
                         - pd.to_numeric(rankings["Rank"], errors="coerce"))
    return rankings


def load_reference_data():
    """FPL availability (ground truth on completed moves) and the PL club list."""
    from scripts.common.fpl_classic_api import get_classic_bootstrap_static
    from scripts.fpl.availability_service import get_fpl_availability_df

    try:
        availability = get_fpl_availability_df()
    except Exception:
        availability = pd.DataFrame()
    try:
        pl_teams = get_pl_team_names(get_classic_bootstrap_static())
    except Exception:
        pl_teams = []
    return availability, pl_teams


# ---------------------------------------------------------------------------
# Transfer risk
# ---------------------------------------------------------------------------
def scan_pairs(rankings: pd.DataFrame, depth: int) -> Tuple[Tuple[str, str], ...]:
    """The (player, club) pairs a scan of the top ``depth`` covers."""
    return tuple((str(r["Player"]), str(r["Team"])) for _, r in rankings.head(depth).iterrows())


def news_cache(pairs) -> Tuple[int, int]:
    """(cached, missing) for the pairs; unreadable reads as nothing cached."""
    try:
        return transfer_news_cache_status(pairs)
    except Exception:
        return 0, len(pairs)


def clubs_missing(pl_teams) -> int:
    try:
        return club_news_cache_status(pl_teams)[1]
    except Exception:
        return len(pl_teams or [])


def scan_caption(cached_n: int, total: int, missing_n: int) -> str:
    if missing_n:
        return ("%d of %d players cached · scanning the rest takes about %ds."
                % (cached_n, total, max(1, round(missing_n * SECONDS_PER_PLAYER))))
    return "All %d players cached. Re-scan before a draft or on deadline day." % total


def assess_risk(pool: pd.DataFrame, availability, pl_teams, *, scan: bool,
                prior: Optional[Dict[str, Any]] = None,
                progress: Optional[Callable] = None) -> Dict[str, Any]:
    """Transfer risk and minutes competition for the scanned pool.

    ``scan`` fetches afresh; otherwise only what is cached is read, which never
    touches the network. ``prior`` is the last result: a cached read that comes
    back empty keeps it, so filtering or searching the board cannot blank the
    risk columns mid-draft. Returns ``scored``, ``arrivals`` and ``minutes``
    (each a frame or None) and ``news_error``.
    """
    prior = prior or {}
    out = {"scored": prior.get("scored"), "arrivals": prior.get("arrivals"),
           "minutes": prior.get("minutes"), "news_error": None}
    pairs = scan_pairs(pool, len(pool))
    news = None
    try:
        if scan:
            news = get_transfer_news(pairs, force_refresh=True, progress=progress)
        else:
            news = get_transfer_news(pairs, cached_only=True)
    except Exception as e:
        out["news_error"] = str(e)
    if news is not None and not news.empty:
        scored = build_transfer_risk(pool, availability, news, pl_teams)
        out["scored"] = scored[_KEY + RISK_COLUMNS]
        scored_full = scored
    else:
        scored_full = out["scored"]

    club_news = None
    try:
        club_news = get_club_transfer_news(pl_teams, force_refresh=bool(scan),
                                           cached_only=not scan)
    except Exception as e:
        _logger.warning("Club signings news unavailable: %s", e)
    if club_news is not None and not club_news.empty:
        # Run over the *scored* pool when there is one: a player who is himself
        # leaving must be exempt from competition for his own place.
        base = (scored_full if scored_full is not None
                and not getattr(scored_full, "empty", True) else pool)
        if "Transfer_Status" not in getattr(base, "columns", []):
            base = pool
        arrivals, discounted = build_inbound_competition(base, club_news, pl_teams)
        out["arrivals"] = arrivals
        if not discounted.empty and "Minutes_Mult" in discounted.columns:
            out["minutes"] = discounted[_KEY + MINUTES_COLUMNS]
    return out


def merge_risk(rankings: pd.DataFrame, scored: pd.DataFrame,
               minutes: pd.DataFrame = None, use_risk: bool = True,
               use_minutes: bool = True) -> pd.DataFrame:
    """Left-join risk (and minutes competition) onto the full board.

    The unscanned tail fills neutrally -- a player nobody checked is not a
    player with no news, and must not be ranked as though he were penalised.
    ``Adj Points`` shows exactly the adjustments that are switched on, so the
    column and the ordering can never disagree about what was applied.
    """
    merged = rankings.merge(scored[_KEY + RISK_COLUMNS], on=_KEY, how="left")
    merged["Transfer_Risk"] = merged["Transfer_Risk"].fillna(0.0)
    merged["Transfer_Mult"] = merged["Transfer_Mult"].fillna(1.0)
    for col in ("Transfer_Destination", "Transfer_Note"):
        merged[col] = merged[col].fillna("")
    merged["Transfer_Outlets"] = merged["Transfer_Outlets"].fillna(0).astype(int)
    if minutes is not None and not getattr(minutes, "empty", True):
        merged = merged.merge(minutes[_KEY + MINUTES_COLUMNS], on=_KEY, how="left")
    if "Minutes_Mult" not in merged.columns:
        merged["Minutes_Mult"] = 1.0
        merged["Competition"] = ""
    merged["Minutes_Mult"] = merged["Minutes_Mult"].fillna(1.0)
    merged["Competition"] = merged["Competition"].fillna("")
    factor = pd.Series(1.0, index=merged.index)
    if use_risk:
        factor = factor * merged["Transfer_Mult"]
    if use_minutes:
        factor = factor * merged["Minutes_Mult"]
    merged["Adj Points"] = (pd.to_numeric(merged["Points"], errors="coerce") * factor).round(1)
    return merged


def rerank(merged: pd.DataFrame, adjusted: bool) -> pd.DataFrame:
    """Re-order on `Adj Points` when an adjustment is on, keeping Rotowire's
    own rank as `RW Rank`."""
    if adjusted:
        merged = merged.sort_values("Adj Points", ascending=False, na_position="last")
        merged["RW Rank"] = merged["Rank"]
        merged["Rank"] = range(1, len(merged) + 1)
    else:
        merged["RW Rank"] = merged["Rank"]
    return merged


def risk_message(merged: pd.DataFrame) -> Tuple[str, str]:
    """(kind, text): how many players are flagged and the biggest faller."""
    flagged = merged[merged["Transfer_Risk"] > 0.05]
    if not len(flagged):
        return "success", "No meaningful transfer risk found."
    biggest = flagged.nlargest(1, "Transfer_Risk").iloc[0]
    return "warning", (
        "**%d player%s flagged.** Biggest faller: **%s** (%s) — %s, "
        "%.0f%% risk, %.0f → %.0f projected points."
        % (len(flagged), "" if len(flagged) == 1 else "s",
           biggest["Player"], biggest["Team"],
           biggest["Transfer_Destination"] or "destination unclear",
           100 * biggest["Transfer_Risk"],
           float(biggest["Points"]), float(biggest["Adj Points"])))


def no_risk_message(missing_n: int) -> Tuple[str, str]:
    """Why the board is Rotowire's raw ranking: still fetching, or no news."""
    if missing_n:
        return "info", ("Checking transfer news in the background — press **Scan transfer "
                        "news** to fetch now, or reload in a moment. Until then the board is "
                        "Rotowire's raw ranking.")
    return "warning", "No transfer news found. Rankings shown undiscounted."


def apply_risk(rankings: pd.DataFrame, risk: Dict[str, Any], *, adjust: bool,
               adjust_minutes: bool, missing_n: int) -> Dict[str, Any]:
    """The board after the discount, and the message that goes above it.

    ``has_risk`` is False where no scan has produced data, in which case the
    board is returned untouched and the risk columns stay off it.
    """
    scored = risk.get("scored")
    if scored is None or getattr(scored, "empty", True):
        kind, text = no_risk_message(missing_n)
        return {"board": rankings, "has_risk": False, "message": (kind, text)}
    merged = merge_risk(rankings, scored, risk.get("minutes"),
                        use_risk=adjust, use_minutes=adjust_minutes)
    message = risk_message(merged)
    return {"board": rerank(merged, adjust or adjust_minutes), "has_risk": True,
            "message": message}


def arrivals_table(arrivals) -> Optional[pd.DataFrame]:
    """Reported signings, formatted for display, or None when there are none."""
    if arrivals is None or getattr(arrivals, "empty", True):
        return None
    show = arrivals.copy()
    show["Fee"] = show["Fee"].map(
        lambda v: "" if pd.isna(v) else ("£%.0fm" % v if v >= 10 else "£%.1fm" % v))
    show["Confidence"] = (pd.to_numeric(show["Confidence"], errors="coerce")
                          .fillna(0.0) * 100).round(0).astype(int).astype(str) + "%"
    show["Position"] = show["Position"].fillna("?")
    return show[["Player", "Club", "Position", "Fee", "Outlets", "Confidence", "Headline"]]


ARRIVALS_CAPTION = ("Reported arrivals, corroborated by at least two outlets. A signing "
                    "discounts players at the same club and position by up to 25% — the "
                    "established starter least of all.")


# ---------------------------------------------------------------------------
# The board as drawn
# ---------------------------------------------------------------------------
def mark(board: pd.DataFrame, taken: Iterable[str], mine: Iterable[str]) -> pd.DataFrame:
    """`key`, `Taken` and `Mine` on every row, from the drafter's own state."""
    board = board.copy()
    board["key"] = board.apply(player_key, axis=1)
    board["Taken"] = board["key"].isin(set(taken))
    board["Mine"] = board["key"].isin(set(mine))
    return board


def board_view(board: pd.DataFrame, has_risk: bool) -> Tuple[pd.DataFrame, List[str]]:
    """The board with its display columns (``Risk`` as a percentage)."""
    df = board
    if has_risk:
        df = df.rename(columns={"Transfer_Note": "Transfer Note"})
        df["Risk"] = (pd.to_numeric(df["Transfer_Risk"], errors="coerce").fillna(0.0) * 100).round(0)
        cols = RISK_BOARD_COLUMNS
    else:
        cols = PLAIN_BOARD_COLUMNS
    return df, [c for c in cols if c in df.columns]


def filter_board(df: pd.DataFrame, search: str, positions, only_available: bool) -> pd.DataFrame:
    if search.strip():
        df = df[df["Player"].str.lower().str.contains(search.lower(), na=False)]
    if positions:
        df = df[df["Position"].isin(positions)]
    if only_available:
        df = df[~df["Taken"]]
    return df


def my_picks(board: pd.DataFrame, mine: Iterable[str]) -> pd.DataFrame:
    picks = board[board["key"].isin(set(mine))]
    return picks.sort_values("Rank", na_position="last")[["Rank", "Player", "Team", "Position"]]


def summary(board: pd.DataFrame, taken: Iterable[str]) -> Dict[str, int]:
    """Available, taken and total -- counting only players on this board.

    A taken key is a ``Player|Team|Position`` string, so one carried over from
    an earlier board (a player since re-labelled, or one the Top 400 has
    dropped) is not on this one; counting it made Available fall below what the
    board itself showed.
    """
    total = len(board)
    taken_here = int(board["key"].isin(set(taken)).sum()) if "key" in board else 0
    return {"available": total - taken_here, "taken": taken_here, "total": total}
