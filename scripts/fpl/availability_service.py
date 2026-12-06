"""Availability, computed: the transfer-window state, the transfer-risk board
and its evidence, the headline feed, a player's destination odds, and the
injury table, as data.

``scripts/fpl/availability.py`` (and ``fpl/injuries.py``) render from this
module, as does the React app through ``api/routers/availability.py``; the
golden harness freezes the legacy page as it renders
(``figures.availability_figures``). ``get_fpl_availability_df`` lives here,
Streamlit-free, so the My Week services and the lineups page can read it
without importing a page.
"""

from __future__ import annotations

import datetime as _dt
import re  # noqa: F401
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from scripts.common.analytics import gameweek_deadlines
from scripts.common.display_names import attach_display_names, display_series
from scripts.common.error_helpers import get_logger
from scripts.common.injury_helpers import (
    ABSENCE_FROM_NEWS,
    ABSENCE_NONE,
    absence_estimate,
    is_departed,
)
from scripts.common.memo import memo
from scripts.common.scraping import (get_player_odds_ladder, get_transfer_news,
                                     get_transfer_odds_index,
                                     transfer_news_cache_status)
from scripts.common.transfer_odds import (age_band, group_ladder,
                                          ladder_overround, odds_age_days)
from scripts.common.transfer_risk import (TIER_A, TIER_B, TIER_C,
                                          attach_transfer_risk,
                                          classify_headline, window_status)
from scripts.common.transfer_risk_app import attach_odds, get_pl_team_names
from scripts.common.utils import get_classic_bootstrap_static

_logger = get_logger("fpl_app.availability")

#: How many players to scan news for. Matches the Draft Helper's default so the
#: two pages share cache entries rather than each warming their own.
SCAN_DEPTH = 150
SECONDS_PER_PLAYER = 0.07

TIER_LABELS = [
    (TIER_A, "Confirmed", "#00ff87"),
    (TIER_B, "In talks", "#ffd166"),
    (TIER_C, "Linked", "#8ecae6"),
]

BAND_STYLE = {
    "live": ("🟢", "live"),
    "aging": ("🟡", "aging"),
    "stale": ("🟠", "stale"),
    "archival": ("🔴", "archival"),
}


def _tier_label(headline):
    """Headline -> (label, colour). ``None`` when it carries no transfer signal."""
    tier = classify_headline(headline)
    for threshold, label, colour in TIER_LABELS:
        if tier >= threshold:
            return label, colour
    return None


def _parse_published(value):
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(str(value))
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=_dt.timezone.utc)


def _age_text(when):
    if when is None:
        return "—"
    delta = _dt.datetime.now(_dt.timezone.utc) - when
    hours = delta.total_seconds() / 3600.0
    if hours < 1:
        return "%dm ago" % max(1, int(delta.total_seconds() / 60))
    if hours < 48:
        return "%dh ago" % int(hours)
    return "%dd ago" % int(hours / 24)


def _tier_label(headline):
    """Headline -> (label, colour). ``None`` when it carries no transfer signal."""
    tier = classify_headline(headline)
    for threshold, label, colour in TIER_LABELS:
        if tier >= threshold:
            return label, colour
    return None


def _parse_published(value):
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(str(value))
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=_dt.timezone.utc)


def _age_text(when):
    if when is None:
        return "—"
    delta = _dt.datetime.now(_dt.timezone.utc) - when
    hours = delta.total_seconds() / 3600.0
    if hours < 1:
        return "%dm ago" % max(1, int(delta.total_seconds() / 60))
    if hours < 48:
        return "%dh ago" % int(hours)
    return "%dd ago" % int(hours / 24)




@memo(ttl=600)
def load_pool():
    """FPL availability plus the current PL club names.

    Cross-format on purpose: this page sits under FPL App Home and must work for
    a Classic-only user with no Draft league configured.
    """
    try:
        pool = get_fpl_availability_df()
    except Exception:
        _logger.warning("Availability pool unavailable", exc_info=True)
        pool = pd.DataFrame()

    pl_teams = []
    try:
        bootstrap = get_classic_bootstrap_static()
        pl_teams = get_pl_team_names(bootstrap)
        # Rank by prominence so a capped news scan spends its ~150 requests on
        # players anyone would notice leaving. The availability frame arrives in
        # element-id order, which is arbitrary.
        points = {e["id"]: e.get("total_points") or 0
                  for e in (bootstrap or {}).get("elements", [])}
        cost = {e["id"]: e.get("now_cost") or 0
                for e in (bootstrap or {}).get("elements", [])}
        if points and not pool.empty and "Player_ID" in pool.columns:
            pool = pool.copy()
            pool["_prominence"] = pool["Player_ID"].map(
                lambda i: (points.get(i, 0), cost.get(i, 0)))
            pool = pool.sort_values("_prominence", ascending=False).drop(
                columns=["_prominence"])
    except Exception:
        _logger.warning("Could not rank availability pool by prominence", exc_info=True)
    return pool, pl_teams


def scan_pairs(pool, odds_index):
    """Which players to fetch news for.

    Everyone with a live betting market, then down the pool to the scan depth.
    Markets come first because a quoted player is by definition one the market
    thinks is moving, and there are only ~57 of them.
    """
    if pool is None or pool.empty:
        return []
    priority, seen, pairs = set(), set(), []
    if odds_index is not None and not odds_index.empty:
        matched = attach_odds(pool, odds_index)
        priority = set(matched["Player"].astype(str)) if not matched.empty else set()

    ordered = pd.concat([
        pool[pool["Player"].astype(str).isin(priority)],
        pool[~pool["Player"].astype(str).isin(priority)],
    ]) if priority else pool

    for _, row in ordered.head(SCAN_DEPTH).iterrows():
        name = str(row.get("Player") or "")
        key = name.lower()
        if not name or key in seen:
            continue
        seen.add(key)
        pairs.append((name, str(row.get("Team") or "")))
    return pairs


def build_board(pool, news_df, odds_index, pl_teams):
    """Score the pool, keeping only players the sources actually say something about.

    Returns ``(board, matched_odds)``; the caller needs the matched frame for the
    site's own URL slugs.
    """
    if pool is None or pool.empty:
        return pd.DataFrame(), None

    named = set()
    if news_df is not None and not news_df.empty:
        named |= {str(p).lower() for p in news_df["Player"].dropna()}

    matched_odds = attach_odds(pool, odds_index) if odds_index is not None else None
    if matched_odds is not None and not matched_odds.empty:
        named |= {str(p).lower() for p in matched_odds["Player"]}

    # Departed players matter even when nobody is writing about them any more.
    subset = pool[
        pool["Player"].astype(str).str.lower().isin(named)
        | pool["Status"].astype(str).str.lower().eq("u")
    ].copy()
    if subset.empty:
        return pd.DataFrame(), matched_odds

    subset["status"] = subset["Status"]
    subset["news"] = subset["News"]
    try:
        return attach_transfer_risk(subset, news_df, pl_teams, odds_df=matched_odds), matched_odds
    except Exception:
        _logger.warning("Transfer board scoring failed", exc_info=True)
        return pd.DataFrame(), matched_odds





# ============================================================================
# Injuries
# ============================================================================
# FPL element_type -> position letter

_POS_LETTER = {1:"G", 2:"D", 3:"M", 4:"F"}

_AVAILABILITY_COLUMNS = [
    "Player_ID", "Player_Code", "Player", "Web_Name", "Team", "Position",
    "Status", "PlayPct", "StatusBucket", "News", "News_Added",
]

def _bucket_from_playpct(pct: float) -> str:
    if pct is None: return "Questionable"
    if pct <= 0:    return "Out"
    if pct <= 33:   return "Doubtful"
    if pct <= 66:   return "Questionable"
    if pct < 100:   return "Likely"
    return "Available"

def _fallback_pct_from_status(status: str) -> int:
    # FPL status codes: a=available, d=doubtful, i=injured, n=not available, s=suspended, u=unavailable
    s = (status or "").lower()
    if s == "a": return 100
    if s == "d": return 75   # no % provided? assume likely-ish but not 100
    if s in {"i","n","s","u"}: return 0
    return 50

def _clubs_past_this_round(bootstrap: dict) -> set:
    """Clubs whose next match falls in the *next* round: every club once the
    current gameweek is finished (or between gameweeks), otherwise the clubs
    whose current-gameweek fixtures are all over."""
    current = next((e for e in bootstrap.get("events", []) if e.get("is_current")), None)
    every = {t["id"] for t in bootstrap.get("teams", [])}
    if current is None or current.get("finished"):
        return every if current is not None else set()
    try:
        from scripts.common.fpl_classic_api import get_gw_team_fixture_status
        status = get_gw_team_fixture_status(current["id"])
    except Exception:
        return set()
    return {tid for tid, s in status.items() if s.get("finished")}


def get_fpl_availability_df() -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
      ['Player_ID','Player','Web_Name','Team','Position','Status','PlayPct','StatusBucket','News','News_Added']
    using only the public FPL bootstrap-static endpoint.

    **The Classic bootstrap, because `Player_ID` leaves this function.** Every
    field read below is published identically by both APIs -- names, club,
    position, status, chances, news -- so for a year this read the Draft one and
    nothing looked wrong. Only `id` differs, and it differs for 64 of 669
    players (see `scripts/common/element_ids.py`). Every consumer of this frame
    joins it to Classic-keyed data: `availability.py` maps it against the
    Classic bootstrap, `projected_lineups.py` joins it to Classic elements, and
    `_attach_pl_injuries` below merges on `Player_ID`. A Draft id resolves to
    *somebody* on each of those joins, just the wrong somebody -- measured
    live, 10 of the affected players carry news, so this page was attributing
    ten injuries to the wrong player.
    """
    js = get_classic_bootstrap_static() or {}
    teams = {t["id"]: t["short_name"] for t in js.get("teams", [])}
    next_round_clubs = _clubs_past_this_round(js)

    rows = []
    for p in js.get("elements", []):
        pid = p["id"]
        full = f'{p["first_name"]} {p["second_name"]}'.strip()
        web  = p.get("web_name") or full
        team_short = teams.get(p["team"])
        pos = _POS_LETTER.get(p["element_type"])
        status = p.get("status")  # 'a','d','i','n','s','u'
        # The chance for the player's *next* match. FPL's "this round" is
        # the current gameweek; once his club has played it, the next match
        # is next round's. Preferring this round regardless left 16 players
        # wrong on a GW14 Saturday -- Andrés at 100% while suspended until
        # 20 Dec, McBurnie Out while back to 100%.
        c_this = p.get("chance_of_playing_this_round")
        c_next = p.get("chance_of_playing_next_round")
        if p.get("team") in next_round_clubs:
            play_pct = c_next if c_next is not None else c_this
        else:
            play_pct = c_this if c_this is not None else c_next
        if play_pct is None:
            play_pct = _fallback_pct_from_status(status)
        bucket = _bucket_from_playpct(float(play_pct) if play_pct is not None else None)
        news = p.get("news") or ""
        news_added = p.get("news_added") or ""

        rows.append({
            "Player_ID": pid,
            "Player_Code": p.get("code"),
            "Player": full,
            "Web_Name": web,
            "Team": team_short,
            "Position": pos,
            "Status": status,
            "PlayPct": float(play_pct) if play_pct is not None else None,
            "StatusBucket": bucket,
            "News": news,
            "News_Added": news_added,
        })
    # Columns are declared even when there are no rows. `get_classic_bootstrap_static`
    # returns {} on failure where the old raw `requests.get` raised, so an empty
    # bootstrap now reaches this line instead of propagating -- and a frame with
    # no columns raises KeyError below, on a page that has no try/except.
    df = pd.DataFrame(rows, columns=_AVAILABILITY_COLUMNS)
    # basic clean
    df["Team"] = df["Team"].astype("string")
    df["Position"] = df["Position"].astype("string")
    return df

def _attach_pl_injuries(df: pd.DataFrame) -> pd.DataFrame:
    """Join premierleague.com's official injury table onto the FPL frame.

    Returns the frame unchanged on any failure -- the PL feed is extra
    information, never a dependency of this page.
    """
    # Imported lazily so an import-time failure in the PL feed cannot take the
    # Availability page with it.
    try:
        from scripts.common import pl_content
        from scripts.common.scraping import get_pl_injuries

        injuries = get_pl_injuries()
        if injuries is None or injuries.empty:
            return df
        matched = pl_content.attach_pl_injuries(pl_content.add_display_names(df), injuries)
        if matched.empty:
            return df
        return df.merge(matched, on="Player_ID", how="left")
    except Exception as exc:                # never take the page down
        _logger.warning("PL injury feed unavailable: %s", exc)
        return df




# ============================================================================
# The page, as data
# ============================================================================
def window_view() -> Dict[str, Any]:
    """Every transfer window's state: a headline, one part per region, and
    whether any is open (which decides the tab order)."""
    status = window_status()
    open_regions = [s for s in status.values() if s["open"]]
    if open_regions:
        soonest = min(open_regions, key=lambda s: s["days_remaining"])
        headline = "Transfer window open — %s closes in %d days (%s)" % (
            soonest["label"], soonest["days_remaining"], soonest["closes"].strftime("%d %b"))
    else:
        upcoming = [s for s in status.values() if s["days_until"] is not None]
        if upcoming:
            nxt = min(upcoming, key=lambda s: s["days_until"])
            headline = "All windows closed — %s reopens in %d days (%s)" % (
                nxt["label"], nxt["days_until"], nxt["opens"].strftime("%d %b"))
        else:
            headline = "All windows closed for the season — no move can complete"
    parts = []
    for region in sorted(status, key=lambda r: (not status[r]["open"], r)):
        s = status[region]
        if s["open"]:
            parts.append(("open", "%s open until %s" % (s["label"], s["closes"].strftime("%d %b"))))
        elif s["days_until"] is not None:
            parts.append(("shut", "%s shut, reopens %s" % (s["label"], s["opens"].strftime("%d %b"))))
        else:
            parts.append(("shut", "%s done for the season" % s["label"]))
    return {"open": bool(open_regions), "headline": headline, "parts": parts}


def tracker_news(pool, odds_index, scan: bool = False, progress=None):
    """``(news_df, pairs, cached_n, missing_n)``: the cached transfer news
    for the scan list, refreshed from the network when ``scan``."""
    pairs = scan_pairs(pool, odds_index)
    cached_n, missing_n = transfer_news_cache_status(pairs)
    if scan and pairs:
        news_df = get_transfer_news(tuple(pairs), force_refresh=True, progress=progress)
    else:
        news_df = get_transfer_news(tuple(pairs), cached_only=True)
    return news_df, pairs, cached_n, missing_n


IMPORTANCE_COLS = ["Importance", "Pts", "Own %"]


def importance_scores(bootstrap: Optional[dict] = None) -> pd.DataFrame:
    """How much a player matters, 0-100, keyed on ``Player_Code``.

    The mean of three league-wide percentile ranks: season points, price and
    Classic ownership. Points alone undersell exactly the players these
    tables exist for -- a star out for six weeks has stopped scoring -- while
    price is FPL's own standing judgement of him and ownership is how many
    managers his news reaches. Ranked across the whole pool, not within
    position, because the question is "would anyone notice", and a
    first-choice keeper on £4.5m should not outrank Saka.
    """
    bootstrap = bootstrap if bootstrap is not None else (get_classic_bootstrap_static() or {})
    els = bootstrap.get("elements", [])
    if not els:
        return pd.DataFrame(columns=["Player_Code"] + IMPORTANCE_COLS)
    f = pd.DataFrame({
        "Player_Code": [e.get("code") for e in els],
        "Pts": [e.get("total_points") or 0 for e in els],
        "_cost": [e.get("now_cost") or 0 for e in els],
        "Own %": [pd.to_numeric(e.get("selected_by_percent"), errors="coerce") for e in els],
    })
    f["Own %"] = f["Own %"].fillna(0.0)
    ranks = [f[c].rank(pct=True) for c in ("Pts", "_cost", "Own %")]
    f["Importance"] = (100 * sum(ranks) / 3).round(0).astype("Int64")
    return f[["Player_Code"] + IMPORTANCE_COLS]


def _attach_importance(frame: pd.DataFrame, codes: pd.Series) -> pd.DataFrame:
    """``frame`` with the importance columns, joined on the player code."""
    imp = importance_scores().set_index("Player_Code")
    out = frame.copy()
    for col in IMPORTANCE_COLS:
        out[col] = codes.map(imp[col]).values if not imp.empty else pd.NA
    return out


def board_view(pool, news_df, odds_index, pl_teams) -> Dict[str, Any]:
    """The tracker board: ``table`` (or None and a ``message``), the
    ``evidence`` players still in play, and each player's odds slug."""
    board, matched_odds = build_board(pool, news_df, odds_index, pl_teams)
    if board is None or board.empty:
        return {"table": None, "reason": "empty"}
    board = board[(board["Transfer_Risk"] > 0) | (board["Odds_Risk"] > 0)
                  | (board["Transfer_Status"] != "")].copy()
    if board.empty:
        return {"table": None, "reason": "quiet"}
    # Resolved from the bootstrap's real name fields, by player code or
    # element id -- never by splitting a legal name on whitespace.
    board = attach_display_names(board)
    board["Display"] = display_series(board)
    if "Player_Code" in board.columns:
        board = _attach_importance(board, board["Player_Code"])
    else:
        for col in IMPORTANCE_COLS:
            board[col] = pd.NA
    # Most important first, so a rumour about Haaland is not buried under
    # every club alphabetically ahead of City. Exit % is a click away.
    board = board.sort_values(["Importance", "Transfer_Risk"], ascending=False, na_position="last")
    show = pd.DataFrame({
        "Player": board["Display"],
        "Club": board["Team"],
        "Pos": board["Position"],
        "Leaves PL %": (board["Transfer_Risk"] * 100).round(0).astype("Int64"),
        "Status": board["Transfer_Status"].replace("", "—"),
        "Destination": board["Transfer_Destination"].replace("", "—"),
        "Best odds": board["Odds_Fractional"].replace("", "—"),
        "Bookmaker %": (board["Odds_Risk"] * 100).round(0).astype("Int64"),
        "Odds age": board["Odds_Age_Days"].apply(lambda d: "—" if pd.isna(d) else "%dd" % round(d)),
        "Sources": board["Transfer_Outlets"],
        "Importance": board["Importance"],
        "Pts": board["Pts"],
        "Own %": board["Own %"],
    })
    slug_by_player = {}
    if matched_odds is not None and not matched_odds.empty and "Odds_Slug" in matched_odds.columns:
        slug_by_player = dict(zip(matched_odds["Player"].astype(str),
                                  matched_odds["Odds_Slug"].astype(str)))
    # A completed departure is settled and sorts to the top; the evidence is
    # for the unresolved -- a live market, or a story still being written.
    unresolved = board[board["Transfer_Status"] != "Departed"]
    with_market = unresolved[unresolved["Odds_Risk"] > 0]
    speculative = unresolved[(unresolved["Odds_Risk"] <= 0) & (unresolved["Transfer_Risk"] > 0)]
    evidence = []
    for _, row in pd.concat([with_market, speculative]).head(12).iterrows():
        evidence.append({
            "player": row["Player"], "display": row["Display"], "team": row["Team"],
            "risk": float(row["Transfer_Risk"]),
            "note": row.get("Transfer_Note") or "No summary available.",
            "market": ("Market: %s to %s (%s)" % (row["Odds_Fractional"], row.get("Odds_Destination") or "—",
                                                  row.get("Odds_Bookmaker") or "unknown book"))
                      if row.get("Odds_Fractional") else None,
            "slug": slug_by_player.get(str(row["Player"]), ""),
        })
    return {"table": show, "evidence": evidence}


def headline_feed(news_df) -> Optional[pd.DataFrame]:
    """Every cached headline carrying a transfer signal, newest first; None
    when the cache holds nothing, an empty frame when nothing qualifies."""
    if news_df is None or news_df.empty:
        return None
    rows = []
    for _, item in news_df.iterrows():
        headline = str(item.get("Headline") or "")
        tier = _tier_label(headline)
        if tier is None:
            continue
        when = _parse_published(item.get("Published"))
        rows.append({"Tier": tier[0], "Colour": tier[1], "Player": str(item.get("Player") or ""),
                     "Club": str(item.get("Team") or ""), "Headline": headline,
                     "Source": str(item.get("Source") or ""), "Age": _age_text(when),
                     "URL": str(item.get("URL") or ""), "_sort": when})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("_sort", ascending=False, na_position="last")


def filter_feed(feed: pd.DataFrame, tiers=None, clubs=None, query: str = "") -> pd.DataFrame:
    if tiers:
        feed = feed[feed["Tier"].isin(tiers)]
    if clubs:
        feed = feed[feed["Club"].isin(clubs)]
    query = (query or "").strip().lower()
    if query:
        feed = feed[feed["Headline"].str.lower().str.contains(query, regex=False)
                    | feed["Player"].str.lower().str.contains(query, regex=False)]
    return feed


def ladder_view(player: str, slug: str, cached_only: bool = True) -> Optional[Dict[str, Any]]:
    """A player's destination odds, grouped; None when not (yet) loaded."""
    if not slug:
        return None
    ladder = get_player_odds_ladder(player, slug=slug, cached_only=cached_only)
    if ladder is None or ladder.empty:
        return None
    rows = ladder.to_dict("records")
    age = odds_age_days(rows[0].get("Updated"))
    icon, band = BAND_STYLE.get(age_band(age), ("⚪", "unknown"))
    return {"icon": icon, "band": band, "age_days": round(age),
            "overround": 100 * ladder_overround(rows), "groups": group_ladder(rows)}


def pl_disagreements(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Players the PL reports carrying a knock that FPL rates available --
    a watchlist, never a correction: the two desks each lag the other."""
    if "PL_Injury" not in df.columns:
        return None
    flagged = df[df["PL_Player"].notna() & (df["Status"] == "a") & (df["PlayPct"].fillna(100) >= 100)]
    if flagged.empty:
        return None
    name_col = "Display_Name" if "Display_Name" in flagged.columns else "Player"
    show = flagged[[name_col, "Team", "Position", "PL_Injury"]].copy()
    show["PL_Injury"] = show["PL_Injury"].replace("", "Unspecified")
    return show.rename(columns={"PL_Injury": "PL Injury", name_col: "Player"})


def injuries_frame() -> pd.DataFrame:
    """The availability frame with display names and the PL's injury table."""
    df = get_fpl_availability_df()
    if df.empty:
        return df
    # Resolved before the PL join, which returns the frame untouched when the
    # PL feed is down: the rendered name must not depend on it.
    return _attach_pl_injuries(attach_display_names(df))


def has_something_to_report(df: pd.DataFrame) -> pd.Series:
    """Not fully available, or carrying news: the players an injury table is
    for. Of 677 players at GW14, 471 were fit with no news and buried them."""
    return ((df["Status"].fillna("a") != "a") | (df["News"].fillna("") != "")
            | (df["PlayPct"].fillna(100) < 100))


def injuries_table(df: pd.DataFrame, teams=None, positions=None, min_play: int = 0,
                   flagged_only: bool = False) -> pd.DataFrame:
    """The injury table for these filters, with how long each player is out
    and on what basis: a stated return date, or a bucket guess hedged as one,
    or a departure (which is not an absence)."""
    show = df.copy()
    if flagged_only:
        show = show[has_something_to_report(show)]
    if teams:
        show = show[show["Team"].isin(teams)]
    if positions:
        show = show[show["Position"].isin(positions)]
    show = show[show["PlayPct"].fillna(0) >= min_play]
    deadlines = gameweek_deadlines()
    est, src = [], []
    for _, r in show.iterrows():
        weeks, source = absence_estimate(r.get("News"), r.get("PlayPct"), r.get("Status"),
                                         deadlines=deadlines)
        news = str(r.get("News") or "")
        if is_departed(news):
            est.append("season"); src.append("left the club")
        elif source == ABSENCE_FROM_NEWS and not weeks:
            # A stated return date that has arrived: back for the next match.
            # Left blank, it read as missing data.
            est.append("due back"); src.append("stated")
        elif source == ABSENCE_NONE or not weeks:
            est.append(""); src.append("")
        elif source == ABSENCE_FROM_NEWS:
            est.append("%d GW" % weeks); src.append("stated")
        else:
            est.append("~%d GW" % weeks); src.append("no stated date")
    show = show.copy()
    show["Out For"] = est
    show["Basis"] = src
    show = _attach_importance(show, show["Player_Code"]) if "Player_Code" in show.columns else show
    show = show.sort_values("Importance", ascending=False, na_position="last") \
        if "Importance" in show.columns else show
    cols = ["Display_Name", "Team", "Position", "Importance", "Pts", "Own %", "PlayPct", "StatusBucket",
            "Out For", "Basis", "News", "News_Added"]
    if "PL_Injury" in show.columns:
        show = show.rename(columns={"PL_Injury": "PL Injury"})
        show["PL Injury"] = show["PL Injury"].fillna("")
        cols.insert(8, "PL Injury")
    show = show[[c for c in cols if c in show.columns]].copy()
    show = show.rename(columns={"Display_Name": "Player"})
    show["PlayPct"] = show["PlayPct"].round(0).astype("Int64")
    return show
