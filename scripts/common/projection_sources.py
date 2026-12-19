"""
Projection source adapters — pure, Streamlit-free.

Every projection source in the app is fetched here and returned as a
:class:`SourceResult`: a frame plus a *declared basis*. The declaration is the
point. Historically each caller had to remember whether a number was already
multiplied by a start probability, and the app got it wrong three separate
times -- FFP's two prediction columns, ``blend_fixture_projections`` blending
the unconditional one, and the dead ``apply_availability_penalty``. A source
that states its own basis lets :mod:`scripts.common.projection_engine` do the
conversion once, in one place, so no caller can double-discount.

Streamlit-free is a hard constraint: the GitHub Actions snapshot collector
imports this module, and that workflow installs requirements best-effort. The
cached wrappers live in ``scraping.py``, which delegates here.
"""

import logging
import re
from datetime import datetime
from typing import Dict, NamedTuple, Optional

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests

from scripts.common import ffp_feed

# Named in the repo's ``fpl_app.*`` convention, but via plain logging:
# ``error_helpers.get_logger`` imports Streamlit, and this module must not.
_logger = logging.getLogger("fpl_app.projections")

_HEADERS = {"User-Agent": "Mozilla/5.0"}

#: Floor on the start rate used to recover a conditional projection from an
#: unconditional one. Without it a 2% start probability turns a 0.1-point
#: projection into 5 -- the divisor, not the numerator, decides the blow-up.
FFP_START_RECOVERY_FLOOR = 0.05


# =============================================================================
# The source contract
# =============================================================================

#: Points *if he starts*. Rotowire and FFP's ``StartingPredicted`` are on this
#: basis -- an expert lineup projection is inherently conditional on selection.
BASIS_CONDITIONAL = "conditional"

#: Expected points, start probability already priced in. FPL's ``ep_next`` and
#: FFP's ``Predicted`` are on this basis.
BASIS_UNCONDITIONAL = "unconditional"

#: The source prices only players it expects to start, so absence from it is a
#: signal ("not expected to start"), not a missing value.
COVERS_STARTERS = "starters_only"

#: The source prices everyone, so absence means it simply has no row.
COVERS_ALL = "all_players"


class SourceResult(NamedTuple):
    """One projection source's output, with everything needed to blend it.

    ``df`` is keyed on ``Player_ID`` (the FPL element id) and carries whichever
    of ``Proj_Start`` / ``Start_Pct`` / ``Proj_Next3`` the source can supply.
    The engine fills in the rest from the declared ``basis``.

    Mirrors the shape of ``FFPFeed`` (``scraping.py``), which already proved
    that carrying provenance beside the numbers is what lets the UI say where a
    projection came from and how old it is.
    """

    name: str
    df: Optional[pd.DataFrame]
    basis: str
    covers: str
    gameweek: Optional[int] = None
    updated: Optional[datetime] = None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.df is not None and not self.df.empty

    def is_stale(self, expected_gw: Optional[int]) -> bool:
        """True only when both gameweeks are known and disagree.

        An *unknown* gameweek is not a wrong one -- same rule as
        ``FFPFeed.is_stale`` and ``ffp_gameweek_matches``.
        """
        if expected_gw is None or self.gameweek is None:
            return False
        return int(self.gameweek) != int(expected_gw)



# Rotowire publishes at least two distinct table shapes under the same CSS
# classes: the standard weekly rankings table (12 columns, includes
# per-position rank breakdown and a Matchup/TSB% column) and a preseason
# "best picks" preview table (6 columns: Rank, Player, Team, Pos, Price,
# Adj Total -- no per-position ranks, no matchup). A fixed column-count/order
# assumption silently drops every row of whichever shape it wasn't written
# for. Since both shapes include a real <thead> with clear column names,
# map by header text instead -- resilient to Rotowire adding, removing, or
# reordering columns, not just these two known shapes.
_ROTOWIRE_HEADER_ALIASES = {
    'Overall Rank': ('overall rank', 'overall', 'rank'),
    'FW Rank': ('fw rank', 'fw', 'fwd'),
    'MID Rank': ('mid rank', 'mid'),
    'DEF Rank': ('def rank', 'def'),
    'GK Rank': ('gk rank', 'gk', 'gkp'),
    'Player': ('player',),
    'Team': ('team',),
    'Matchup': ('matchup',),
    'Position': ('pos', 'position'),
    'Price': ('price',),
    'TSB %': ('tsb%', 'tsb %'),
    'Points': ('pts', 'points', 'adj total'),
}


def _map_rotowire_header_row(header_cells):
    """Map a <thead> row's header text to canonical field -> column index."""
    lower_headers = [h.strip().lower() for h in header_cells]
    mapping = {}
    for canonical, aliases in _ROTOWIRE_HEADER_ALIASES.items():
        for alias in aliases:
            if alias in lower_headers:
                mapping[canonical] = lower_headers.index(alias)
                break
    return mapping


#: The position-rank column that is filled, as an FPL position code.
_RANK_POSITION = {'FW Rank': 'F', 'MID Rank': 'M', 'DEF Rank': 'D', 'GK Rank': 'G'}


def _team_from_matchup(matchup) -> str:
    """The player's own club from "MCI v. HUL" / "HUL at MCI": the first code."""
    m = _ARTICLE_MATCHUP_RE.match(str(matchup or ""))
    return m.group(1).upper() if m else ""


def _position_from_rank_cells(ranks: dict) -> str:
    """``F/M/D/G`` from the one filled position-rank cell; "" unless exactly one."""
    filled = [pos for field, pos in _RANK_POSITION.items()
              if str(ranks.get(field, "") or "").strip()]
    return filled[0] if len(filled) == 1 else ""


def _rotowire_row_from_header_map(cells, header_map, safe_numeric):
    """Build a canonical row dict from a <td> row using a header->index map.
    Returns None if the row can't be resolved to at least Player + Team
    (e.g. a stray header/subtitle row inside <tbody>).

    From GW16 (2026-12) Rotowire dropped the Team and Pos columns and shortened
    the rank headers to ``FW / MID / DEF / GK``. Both are still in the row:
    the Matchup is always written from the player's side ("MUN at ARS" is a
    Man Utd player), and exactly one position-rank cell is filled. They are
    derived only when the column is absent, and a row neither can resolve is
    skipped -- a guessed club would mis-gate the omission signal's club
    coverage, so this fails closed.
    """
    def get(field, default=""):
        idx = header_map.get(field)
        return cells[idx] if idx is not None and idx < len(cells) else default

    player = get('Player')
    team = get('Team') if 'Team' in header_map else _team_from_matchup(get('Matchup'))
    if not player or not team:
        return None

    position = get('Position')
    if 'Position' not in header_map and set(_RANK_POSITION) & set(header_map):
        position = _position_from_rank_cells({f: get(f) for f in _RANK_POSITION})
        if not position:
            return None

    return {
        'Overall Rank': get('Overall Rank'),
        'FW Rank': safe_numeric(get('FW Rank')),
        'MID Rank': safe_numeric(get('MID Rank')),
        'DEF Rank': safe_numeric(get('DEF Rank')),
        'GK Rank': safe_numeric(get('GK Rank')),
        'Player': player,
        'Team': team,
        'Matchup': get('Matchup'),
        'Position': position,
        'Price': safe_numeric(get('Price')),
        'TSB %': get('TSB %'),
        'Points': safe_numeric(get('Points')),
    }


# Rotowire's "best picks for gameweeks X-Y" articles are not a projection source at
# all. Their points column is headed "Adj Total" and holds an adjusted value metric
# accumulated over the whole range -- not projected points for any single gameweek.
# Scaling it down by the number of gameweeks would not recover a projection, it would
# just make a fabricated number look plausible, so these are refused outright.
# config._discover_rotowire_article() already declines to select them; this is the
# backstop for a URL pinned by hand via ROTOWIRE_URL.
_ROTOWIRE_RANGE_ARTICLE_RE = re.compile(r"best-fpl-picks-for-gameweeks-(\d+)-(\d+)-")

# Above this, a "single gameweek" projection table is not credible (the highest realistic
# single-GW Rotowire projection is well under 10) — used as a tripwire, not a correction.
_ROTOWIRE_MAX_PLAUSIBLE_MEDIAN = 10


# How many players Rotowire published per club, memoised from the last full
# fetch. The engine needs it to tell "left out of the XI" from "this club is
# missing", and that question is a property of *Rotowire's table*, not of
# whatever frame is being blended: a 15-player Classic squad holds two or three
# players per club, so a coverage test run against the frame can never be
# satisfied and the omission penalty silently does nothing on every per-squad
# page. Recorded here rather than passed down through ten callsites, and read
# through `rotowire_club_coverage()`.
#
# It is only ever *read* as evidence for a penalty, so an empty memo -- offline,
# in unit tests, before the first fetch -- means no penalty, which is the same
# fail-open behaviour as having no team labels at all.
_ROTOWIRE_CLUB_COVERAGE: Dict[str, int] = {}


def _record_club_coverage(df, limit) -> None:
    """Memoise per-club row counts from a full Rotowire table."""
    if limit:
        return   # a truncated table under-counts every club
    try:
        if df is not None and not df.empty and "Team" in df.columns:
            _ROTOWIRE_CLUB_COVERAGE.clear()
            _ROTOWIRE_CLUB_COVERAGE.update(
                {str(k): int(v) for k, v in df["Team"].value_counts().items()})
    except Exception:                       # pragma: no cover - never break a fetch
        _logger.debug("Could not record Rotowire club coverage", exc_info=True)


def rotowire_club_coverage() -> Dict[str, int]:
    """``{club: players published}`` from the last full Rotowire fetch, or {}."""
    return dict(_ROTOWIRE_CLUB_COVERAGE)


def fetch_rotowire_projections(url, limit=None, html=None):
    """
    Fetches fantasy rankings and projected points for players from RotoWire.

    Parameters:
    - url (str): URL to fetch the data from.
    - limit (int, optional): Number of players to display. Defaults to None (displays all players).
    - html (str|bytes, optional): Already-downloaded page, to skip the request.
      The article's "Updated on" stamp is scraped from this same page by
      ``scraping.get_rotowire_article_updated``, so without this the page was
      downloaded twice per cold page load -- the most expensive duplicate on
      the Projections Hub at ~1.0s.

    Returns:
    - DataFrame: A DataFrame containing player rankings, projected points, and calculated value.
                 Returns empty DataFrame on error.
    """
    LEGACY_EXPECTED_COLUMNS = 12  # Fallback positional layout, used only if no <thead> is found

    # Helper to safely convert to numeric
    def _safe_numeric(val, default=0):
        if val is None:
            return default
        s = str(val).strip()
        if s in {"#N/A", "N/A", "", "-", "—"}:
            return default
        s = re.sub(r"[£$,%]", "", s)  # Strip currency/formatting
        s = s.replace("\u200b", "").replace("\xa0", "").strip()
        try:
            return float(s)
        except ValueError:
            return default

    # Download the page, unless the caller already has it.
    if html is None:
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            html = response.content
        except requests.RequestException as e:
            _logger.warning("Failed to fetch Rotowire projections from %s: %s", url, e)
            return pd.DataFrame()

    soup = BeautifulSoup(html, 'html.parser')

    # Find table with fallback selectors (most specific to least specific)
    table = soup.select_one("table.article-table__tablesorter.article-table__standard.article-table__figure")
    if table is None:
        table = soup.select_one("table.article-table__tablesorter")
        if table:
            _logger.info("Rotowire: Using fallback table selector (article-table__tablesorter)")
    if table is None:
        table = soup.select_one("table.ck-table-resized")
        if table:
            _logger.info("Rotowire: Using ck-table-resized selector")
    if table is None:
        table = soup.find("table")
        if table:
            _logger.info("Rotowire: Using generic table selector")
    if table is None:
        _logger.warning("Rotowire: Could not locate any table on page %s", url)
        return pd.DataFrame()

    # Extract rows from table body or table directly
    try:
        tbody = table.find("tbody")
        rows = tbody.find_all("tr") if tbody else table.find_all("tr")
    except AttributeError as e:
        _logger.warning("Rotowire: Error extracting table rows: %s", e)
        return pd.DataFrame()

    thead = table.find("thead")
    header_map = {}
    header_cells = []
    if thead:
        header_cells = [th.get_text(strip=True) for th in thead.find_all("th")]
        header_map = _map_rotowire_header_row(header_cells)
        if 'Player' not in header_map or not ({'Team', 'Matchup'} & set(header_map)):
            _logger.warning(
                "Rotowire: <thead> found but couldn't resolve Player/Team columns from %s -- "
                "falling back to legacy positional parsing.",
                header_cells,
            )
            header_map = {}

    # Parse each row
    data = []
    skipped_rows = 0
    for tr in rows:
        tds = tr.find_all("td")
        if not tds:
            skipped_rows += 1
            continue
        cells = [td.get_text(strip=True) for td in tds]

        if header_map:
            row_data = _rotowire_row_from_header_map(cells, header_map, _safe_numeric)
            if row_data is None:
                skipped_rows += 1
                continue
            data.append(row_data)
            continue

        # Legacy fallback: fixed 12-column positional layout (no <thead> on the page)
        if len(cells) < LEGACY_EXPECTED_COLUMNS:
            skipped_rows += 1
            continue
        cells = cells[:LEGACY_EXPECTED_COLUMNS]
        try:
            row_data = {
                'Overall Rank': cells[0],
                'FW Rank': _safe_numeric(cells[1]),
                'MID Rank': _safe_numeric(cells[2]),
                'DEF Rank': _safe_numeric(cells[3]),
                'GK Rank': _safe_numeric(cells[4]),
                'Player': cells[5],
                'Team': cells[6],
                'Matchup': cells[7],
                'Position': cells[8],
                'Price': _safe_numeric(cells[9]),
                'TSB %': cells[10],
                'Points': _safe_numeric(cells[11]),
            }
            data.append(row_data)
        except IndexError as e:
            _logger.warning("Rotowire: Error parsing row, skipping: %s", e)
            skipped_rows += 1
            continue

    if skipped_rows > 0:
        _logger.debug("Rotowire: Skipped %d rows with unexpected structure", skipped_rows)

    if not data:
        _logger.warning("Rotowire: No valid player data extracted from %s (table headers: %s)",
                        url, header_cells or "none")
        return pd.DataFrame()

    # Create DataFrame
    player_rankings = pd.DataFrame(data)

    # Refuse multi-gameweek range articles outright -- see _ROTOWIRE_RANGE_ARTICLE_RE.
    # Returning nothing surfaces the app's existing "projections unavailable" warning,
    # which is a far better outcome than plausible-looking invented numbers.
    if _ROTOWIRE_RANGE_ARTICLE_RE.search(url or ""):
        _logger.error(
            "Rotowire: %s is a multi-gameweek 'best picks' article, not a gameweek "
            "projection table (its column is an adjusted value total, not points). "
            "Refusing to use it. Pin a single-gameweek rankings article via "
            "ROTOWIRE_URL, or leave it unset to let discovery find one.",
            url,
        )
        return pd.DataFrame()

    # Tripwire for the next slug shape Rotowire invents: if the table still doesn't look
    # like single-gameweek data, say so loudly rather than silently inflating every score.
    _median_points = player_rankings['Points'].median()
    if pd.notna(_median_points) and _median_points > _ROTOWIRE_MAX_PLAUSIBLE_MEDIAN:
        _logger.warning(
            "Rotowire: median Points is %.1f for %s -- implausible for a single gameweek. "
            "This article may be a multi-GW or season-long table; check ROTOWIRE_URL discovery.",
            _median_points, url,
        )

    # Create 'Pos Rank' by summing the four position ranks
    player_rankings['Pos Rank'] = (
        player_rankings['FW Rank'] + player_rankings['MID Rank'] +
        player_rankings['DEF Rank'] + player_rankings['GK Rank']
    ).astype(int)

    # Drop individual position rank columns
    player_rankings.drop(columns=['FW Rank', 'MID Rank', 'DEF Rank', 'GK Rank'], inplace=True)

    # Create the 'Value' column by dividing 'Points' by 'Price'
    player_rankings['Value'] = player_rankings.apply(
        lambda row: row['Points'] / row['Price'] if row['Price'] > 0 else float('nan'), axis=1
    )

    # If a limit is provided, return only the top 'limit' players
    if limit:
        player_rankings = player_rankings.head(limit)

    # Format the DataFrame to remove the index and reset it with a starting value of 1
    player_rankings.reset_index(drop=True, inplace=True)
    player_rankings.index = player_rankings.index + 1

    _logger.debug("Rotowire: Successfully parsed %d players from %s", len(player_rankings), url)
    _record_club_coverage(player_rankings, limit)
    return player_rankings


def ffp_conditional_points(predicted, starting_predicted, start_pct):
    """FFP's *conditional* projection -- points if he starts.

    FFP publishes both bases and they differ by exactly the start probability
    (verified live at r=0.9998, MAE 0.0003). Which column you take is the whole
    ball game: taking ``Predicted`` and then applying start likelihood is the
    double discount that ran the FFP term ~44% low at a 60% median start rate,
    silently, because every value involved stayed plausible.

    Prefer ``StartingPredicted``; where FFP published only ``Predicted``, divide
    the start rate back out. A published 0 means "no prediction", not a
    prediction of zero.

    Args:
        predicted: FFP ``Predicted`` (unconditional), or None.
        starting_predicted: FFP ``StartingPredicted`` (conditional), or None.
        start_pct: start probability as a 0-1 fraction.

    Returns:
        A Series of conditional points, NaN where FFP said nothing.
    """
    # Callers reach this with ``df.get("FFP_Predicted")``, which returns **None**
    # for an absent column -- pd.to_numeric(None) is then a scalar and every
    # Series method below raises. That is the documented `DataFrame.get()` trap,
    # and it only fires on a degraded upstream, which is exactly when it must not.
    start_pct = _as_series(start_pct, index=None)
    index = start_pct.index
    conditional = _as_series(starting_predicted, index=index)
    unconditional = _as_series(predicted, index=index)

    recovered = unconditional / start_pct.clip(lower=FFP_START_RECOVERY_FLOOR)
    conditional = conditional.fillna(recovered.where(start_pct.gt(0), unconditional))
    return conditional.where(conditional.gt(0))


def _column(df: pd.DataFrame, col: str) -> pd.Series:
    """A numeric Series for ``col``, all-NaN when the column is absent.

    The same guard as ``analytics.numeric_col``, repeated here because this
    module must not import from analytics (Streamlit).
    """
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def _as_series(value, index) -> pd.Series:
    """A numeric Series for ``value``, all-NaN when the column was absent."""
    if value is None:
        return pd.Series(np.nan, index=index if index is not None else pd.RangeIndex(0),
                         dtype="float64")
    if not isinstance(value, pd.Series):
        value = pd.Series(value, index=index)
    return pd.to_numeric(value, errors="coerce")


# =============================================================================
# Source adapters
# =============================================================================
#
# Each returns a SourceResult keyed on Player_ID where it can resolve one, and
# on (Player, Team) where it cannot. Rotowire is the only source that publishes
# names alone; the engine resolves it through ReferenceMatcher.


#: Rotowire's article writes each fixture from both sides: "EVE v. LIV" (home)
#: and "LIV at EVE" (away).
_ARTICLE_MATCHUP_RE = re.compile(
    r"^\s*([A-Za-z]{2,4})\s+(v\.?|vs\.?|at|@)\s+([A-Za-z]{2,4})\s*$")

#: Share of the article's fixtures that must be the target gameweek's. A real
#: article scores 1.0 and last week's scores 0.0 (measured at GW13), so the line
#: only has to sit clear of both; it leaves room for a postponed fixture.
ARTICLE_GAMEWEEK_MIN_SHARE = 0.6


def article_fixture_pairs(df) -> set:
    """``{(home, away)}`` as FPL short codes, from an article's Matchup column."""
    from scripts.common.text_helpers import _to_short_team_code
    pairs = set()
    if df is None or getattr(df, "empty", True) or "Matchup" not in df.columns:
        return pairs
    for raw in df["Matchup"].dropna().astype(str).unique():
        m = _ARTICLE_MATCHUP_RE.match(raw)
        if not m:
            continue
        a = _to_short_team_code(m.group(1).upper()) or m.group(1).upper()
        b = _to_short_team_code(m.group(3).upper()) or m.group(3).upper()
        home_first = m.group(2).lower().startswith("v")
        pairs.add((a, b) if home_first else (b, a))
    return pairs


def rotowire_article_matches_gameweek(df, gameweek, fixture_pairs=None) -> Optional[bool]:
    """Does this article describe ``gameweek``'s fixtures? None if it cannot tell.

    A URL's gameweek number is a claim; the matchups are the evidence, and the
    same ordered-pair vote already proves the gameweek of FFP's feed and of both
    projected XIs. This is the backstop behind exact-gameweek discovery, for a
    hand-pinned ``ROTOWIRE_URL`` and for the snapshot collector, which must
    never archive one week's article as another's projection.

    **Unknown is not wrong**, the same rule as ``ffp_gameweek_matches``: no
    matchup column, nothing parseable, or an unreadable fixture list all return
    None and do not gate, since refusing to blend on "we could not tell" would
    remove Rotowire whenever the fixture endpoint hiccups.
    """
    if gameweek is None:
        return None
    pairs = article_fixture_pairs(df)
    if not pairs:
        return None
    if fixture_pairs is None:
        from scripts.common.rotowire_lineups import _gameweek_fixture_pairs
        fixture_pairs = _gameweek_fixture_pairs(int(gameweek))
    if not fixture_pairs:
        return None
    share = len(pairs & set(fixture_pairs)) / len(pairs)
    return share >= ARTICLE_GAMEWEEK_MIN_SHARE


def rotowire_source(url, limit=None, gameweek=None) -> SourceResult:
    """Rotowire's weekly rankings table.

    Basis is **conditional**: Rotowire projects what a player scores if he
    starts, and it only lists players it expects to start -- 20 clubs x 11.
    That coverage is itself the signal ``covers=starters_only`` records: a
    player absent from this table is not un-priced, he is not expected to
    start, which is why the engine applies a start prior rather than treating
    the gap as missing data.

    Rotowire publishes no start percentage at all, so ``Start_Pct`` is absent
    here and comes from FFP or the FPL bootstrap.

    Pass ``gameweek`` to have the article's own matchups checked against it:
    an article proven to describe another week is refused, and one proven to
    describe this week records it, so a snapshot says which week its Rotowire
    numbers are for.
    """
    if not url:
        return SourceResult("rotowire", None, BASIS_CONDITIONAL, COVERS_STARTERS,
                            note="No Rotowire article URL resolved for this gameweek.")
    df = fetch_rotowire_projections(url, limit=limit)
    if df is None or df.empty:
        return SourceResult("rotowire", None, BASIS_CONDITIONAL, COVERS_STARTERS,
                            note="Rotowire returned no rows (unreachable, or the "
                                 "article is not a single-gameweek table).")
    verdict = rotowire_article_matches_gameweek(df, gameweek)
    if verdict is False:
        return SourceResult(
            "rotowire", None, BASIS_CONDITIONAL, COVERS_STARTERS,
            note="Rotowire's article describes another gameweek's fixtures, "
                 "not GW%s; not used." % gameweek)
    out = df[["Player", "Team", "Position", "Points"]].copy()
    out = out.rename(columns={"Points": "Proj_Start"})
    out["Proj_Start"] = pd.to_numeric(out["Proj_Start"], errors="coerce")
    return SourceResult("rotowire", out, BASIS_CONDITIONAL, COVERS_STARTERS,
                        gameweek=int(gameweek) if verdict else None)


def fetch_ffp_table(timeout: int = ffp_feed.DEFAULT_TIMEOUT, gameweek=None):
    """FFP's table for ``gameweek``: live payload, then archive, then sheet.

    Returns ``(df, gameweek, updated, provenance, note)``. This is the pure body
    behind ``scraping.get_ffp_feed()`` -- that function wraps it in
    ``@st.cache_data`` and packs the result into an ``FFPFeed``. Kept in one
    place so the Actions collector and the app read FFP identically.

    **The archive step is what keeps FFP available for a whole gameweek.** FFP
    publishes GW N+1 as soon as GW N kicks off, so for most of every gameweek
    the live payload describes a week the app is not scoring, and the gameweek
    gate correctly discards it -- silently taking FFP off every page partway
    through the week. Measured 2026-09-05: the payload had rolled to a GW4-GW9
    window while the app was still scoring GW3, and because FFP was persisted
    nowhere, its GW3 numbers no longer existed anywhere.

    Every fetch therefore archives all six gameweeks of the payload before
    returning, and a request for a gameweek the live payload does not cover
    falls back to the archive. See :mod:`scripts.common.ffp_archive`.

    A failure is never reported as a success: on total failure ``df`` is None
    and ``provenance`` is ``"none"`` with the reason in ``note``.
    """
    from scripts.common import ffp_archive

    live_gw = None
    try:
        rows, gw, updated = ffp_feed.fetch_points_predictor()
        if rows:
            live_gw = gw
            code_to_id = ffp_feed.bootstrap_code_to_id(timeout=timeout)
            # Archive the whole window first, so the data is kept even when this
            # call ends up serving a different gameweek from the archive below.
            try:
                ffp_archive.archive_payload(rows, gw, updated, code_to_id)
            except Exception as e:                  # never let archiving break a read
                _logger.warning("FFP: could not archive payload: %s", e)

            if gameweek is None or gw == gameweek:
                df = ffp_feed.to_sheet_schema(rows, gw, code_to_id)
                if df is not None and not df.empty:
                    goal_rows, _, _ = ffp_feed.fetch_goal_assist()
                    cs_rows, _, _ = ffp_feed.fetch_clean_sheet()
                    df = ffp_feed.attach_odds_columns(df, goal_rows, cs_rows, gw)
                    return df, gw, updated, "site", ""
    except Exception as e:
        _logger.warning("FFP site feed failed, falling back to the sheet: %s", e)

    # The live payload is for another gameweek (or unreachable). Serve the
    # archived table for the one actually being scored.
    if gameweek is not None:
        archived, meta = ffp_archive.load_gameweek(gameweek)
        if archived is not None and not archived.empty:
            note = ""
            if meta.get("provenance") == ffp_archive.PROV_SHEET_OFFSET:
                note = ("recovered from FFP's spreadsheet, which publishes no "
                        "revision time")
            elif live_gw is not None:
                note = f"archived — FFP's live payload has moved on to GW{live_gw}"
            else:
                note = "archived — FFP's site was unreachable"
            # Back to a datetime: FFPFeed.updated is consumed by
            # format_last_updated(), which needs one. JSON only carries strings.
            return (archived, gameweek, ffp_archive.parse_updated(meta.get("updated")),
                    "archive", note)

    try:
        sheet = ffp_feed.fetch_sheet()
    except Exception as e:
        _logger.warning("FFP sheet fetch failed: %s", e)
        sheet = None

    if sheet is None or sheet.empty:
        return (None, None, None, "none",
                "Neither the Fantasy Football Pundit site nor its published "
                "spreadsheet could be read.")

    sheet_gw = ffp_feed.resolve_ffp_gameweek(sheet)
    if sheet_gw is not None:
        sheet = sheet.copy()
        sheet["FFP_GW"] = sheet_gw
    return (sheet, sheet_gw, None, "sheet",
            "Read from FFP's published spreadsheet; their site payload was "
            "unavailable.")


#: Columns a horizon row carries. The long schema's set; the archive is in the
#: sheet schema and so supplies all of them but ``Difficulty``.
HORIZON_COLUMNS = [
    "Name", "Web_Name", "Display_Name", "Team", "Position", "Fixture",
    "Price", "Ownership", "Start", "StartingPredicted", "Predicted",
    "FFP_GW", "Player_Code", "Player_ID", "Fixture_Count", "Difficulty",
]

#: FFP publishes the current gameweek plus ``ffp_feed._HORIZON`` ahead.
MAX_HORIZON_WEEKS = 6


def _horizon_rows_from_archive(archived, gameweek: int):
    """One archived sheet-schema table as horizon rows for its own gameweek.

    An archive file's *forward* columns are empty whenever its gameweek was the
    tail of the capture window, but its own-week ``Predicted`` /
    ``StartingPredicted`` / ``Start`` are always intact -- which is exactly what
    makes the archive a sound per-gameweek fill rather than a horizon source.
    """
    if archived is None or archived.empty:
        return None
    out = pd.DataFrame(index=archived.index)
    for col in HORIZON_COLUMNS:
        out[col] = archived[col] if col in archived.columns else float("nan")
    out["FFP_GW"] = int(gameweek)
    return out


def fetch_ffp_horizon(timeout: int = ffp_feed.DEFAULT_TIMEOUT, start_gw=None,
                      weeks: int = MAX_HORIZON_WEEKS):
    """FFP's forecasts for ``start_gw`` and the following ``weeks - 1`` gameweeks.

    Returns ``(df, start_gw, window_gw, updated, provenance, per_gw_provenance,
    note)``, where ``df`` is long -- one row per (player, gameweek) with
    ``FFP_GW`` the **absolute** gameweek. ``scraping.get_ffp_horizon()`` wraps
    this in ``@st.cache_data``; kept pure so the Actions collector could read it
    too.

    Every forecast here has been fetched on every page load for a year and
    thrown away: ``to_sheet_schema()`` keeps one gameweek of the payload's six
    and folds the rest into relative-offset columns that only
    ``blend_multi_gw_projections`` reads, and only as ``Next3GWs``.

    **Per-gameweek provenance, because the window rolls.** FFP publishes GW N+1
    the moment GW N kicks off, so for most of every gameweek the live payload
    does not cover the week the app is scoring. That week is filled from the
    archive instead, and ``per_gw_provenance`` records which weeks came from
    where so the page can say so -- an archived forecast presented as a live one
    is the failure ``_ffp_caption`` already had.

    The spreadsheet is deliberately **not** a fallback here. Its columns are
    offsets relative to a gameweek it cannot state reliably, and
    ``recover_from_sheet_offsets()`` drops every one of them by design. A
    horizon that cannot name its own gameweeks is worse than no horizon, so a
    total failure returns ``df=None`` and ``provenance="none"``.
    """
    from scripts.common import ffp_archive

    weeks = max(1, min(int(weeks or MAX_HORIZON_WEEKS), MAX_HORIZON_WEEKS))

    parts = []
    per_gw = {}
    window_gw = None
    updated = None
    live_gw = None

    try:
        rows, gw, live_updated = ffp_feed.fetch_points_predictor()
        if rows:
            live_gw = window_gw = gw
            updated = live_updated
            code_to_id = ffp_feed.bootstrap_code_to_id(timeout=timeout)
            # Archive the whole window first, exactly as fetch_ffp_table does,
            # so a week this call serves live is still there once FFP rolls past.
            try:
                ffp_archive.archive_payload(rows, gw, live_updated, code_to_id)
            except Exception as e:                  # never let archiving break a read
                _logger.warning("FFP: could not archive payload: %s", e)

            long = ffp_feed.to_long_schema(rows, code_to_id)
            if long is not None and not long.empty:
                if start_gw is None:
                    start_gw = int(long["FFP_GW"].min())
                targets = [start_gw + i for i in range(weeks) if start_gw + i <= 38]
                live = long[long["FFP_GW"].isin(targets)]
                if not live.empty:
                    for col in HORIZON_COLUMNS:
                        if col not in live.columns:
                            live = live.assign(**{col: float("nan")})
                    parts.append(live[HORIZON_COLUMNS])
                    for g in sorted(live["FFP_GW"].unique()):
                        per_gw[int(g)] = "site"
    except Exception as e:
        _logger.warning("FFP horizon: site payload failed: %s", e)

    if start_gw is None:
        # No live payload to take a window from, so there is nothing to anchor
        # on but the caller's own gameweek -- and it did not give one.
        return (None, None, None, None, "none", {},
                "Fantasy Football Pundit's site could not be read and no "
                "gameweek was given to read the archive for.")

    start_gw = int(start_gw)
    targets = [start_gw + i for i in range(weeks) if start_gw + i <= 38]

    for g in targets:
        if g in per_gw:
            continue
        try:
            archived, meta = ffp_archive.load_gameweek(g)
        except Exception as e:                      # load_gameweek is already
            _logger.warning("FFP horizon: archive read failed for GW%s: %s", g, e)
            continue                                # failure-tolerant; belt and braces
        block = _horizon_rows_from_archive(archived, g)
        if block is None:
            continue
        parts.append(block)
        per_gw[g] = "archive"
        if updated is None:
            updated = ffp_archive.parse_updated(meta.get("updated"))

    if not parts:
        return (None, start_gw, window_gw, None, "none", {},
                "No Fantasy Football Pundit forecasts could be read for "
                f"GW{start_gw} onwards, from their site or our archive.")

    df = pd.concat(parts, ignore_index=True).sort_values(
        ["FFP_GW", "Predicted"], ascending=[True, False]).reset_index(drop=True)

    kinds = set(per_gw.values())
    provenance = kinds.pop() if len(kinds) == 1 else "mixed"

    archived_gws = sorted(g for g, k in per_gw.items() if k == "archive")
    missing = [g for g in targets if g not in per_gw]
    bits = []
    if archived_gws:
        label = ", ".join("GW%d" % g for g in archived_gws)
        if live_gw is not None:
            bits.append(f"{label} from our archive — FFP's live window starts at GW{live_gw}")
        else:
            bits.append(f"{label} from our archive — FFP's site was unreachable")
    if missing:
        bits.append("no forecast for " + ", ".join("GW%d" % g for g in missing))
    return df, start_gw, window_gw, updated, provenance, per_gw, "; ".join(bits)


def ffp_source(ffp_df=None, gameweek=None, updated=None, note="") -> SourceResult:
    """Fantasy Football Pundit's points predictor.

    Basis is **conditional**, because we take ``StartingPredicted``. FFP
    publishes both bases and they differ by exactly the start probability
    (verified live at r=0.9998), so which column you take is the whole ball
    game -- taking ``Predicted`` and then applying start likelihood is the
    double-discount that ran the FFP term ~44% low. Where FFP has published only
    the unconditional column, the conditional one is recovered by dividing the
    start rate back out.

    Pass ``ffp_df`` to reuse an already-fetched frame (the app has one cached);
    omit it to fetch.
    """
    if ffp_df is None:
        ffp_df, gameweek, updated, provenance, note = fetch_ffp_table()
        if provenance == "none":
            return SourceResult("ffp", None, BASIS_CONDITIONAL, COVERS_ALL, note=note)

    if ffp_df is None or ffp_df.empty:
        return SourceResult("ffp", None, BASIS_CONDITIONAL, COVERS_ALL,
                            note=note or "FFP returned no rows.")

    out = pd.DataFrame(index=ffp_df.index)
    name_col = "Name" if "Name" in ffp_df.columns else "Player"
    # Every read here goes through a column-or-NaN helper. `df.get(missing)`
    # returns **None**, and pd.to_numeric(None) is a scalar -- so the natural
    # spelling either raises on the next Series method or, worse, broadcasts one
    # value to every row. An archived table recovered from the spreadsheet has no
    # Next3GWs at all, so this is the normal case, not a degraded one.
    out["Player"] = ffp_df[name_col] if name_col in ffp_df.columns else None
    out["Team"] = ffp_df["Team"] if "Team" in ffp_df.columns else None
    out["Position"] = ffp_df["Position"] if "Position" in ffp_df.columns else None
    if "Player_ID" in ffp_df.columns:
        out["Player_ID"] = pd.to_numeric(ffp_df["Player_ID"], errors="coerce")
    if "Display_Name" in ffp_df.columns:
        out["Display_Name"] = ffp_df["Display_Name"]

    start = _column(ffp_df, "Start") / 100.0
    out["Start_Pct"] = start.clip(0, 1)

    out["Proj_Start"] = ffp_conditional_points(
        ffp_df.get("Predicted"), ffp_df.get("StartingPredicted"), start
    )

    next3 = _column(ffp_df, "Next3GWs")
    out["Proj_Next3"] = next3.where(next3.gt(0))

    if gameweek is None and "FFP_GW" in ffp_df.columns:
        gws = pd.to_numeric(ffp_df["FFP_GW"], errors="coerce").dropna().unique()
        gameweek = int(gws[0]) if len(gws) == 1 else None

    return SourceResult("ffp", out, BASIS_CONDITIONAL, COVERS_ALL,
                        gameweek=gameweek, updated=updated, note=note)


def fpl_ep_source(bootstrap=None, gameweek=None, timeout: int = 20) -> SourceResult:
    """FPL's own expected points (``ep_next``) from the bootstrap.

    Basis is **unconditional** -- FPL's expected points already price in the
    chance of playing, which is why blending it against Rotowire without saying
    so was wrong. It was already in the app: ``classic/transfers.py`` wrote it
    into the Rotowire column when Rotowire had not published, so it silently
    took Rotowire's blend weight while being labelled Rotowire. Declaring it a
    source with its own basis and weight is the fix.

    It covers every player in the game, which makes it the natural accuracy
    baseline: a blend that cannot beat FPL's own number is worth knowing about.
    """
    if bootstrap is None:
        try:
            resp = requests.get(ffp_feed.BOOTSTRAP_URL, headers=_HEADERS, timeout=timeout)
            resp.raise_for_status()
            bootstrap = resp.json()
        except Exception as e:
            _logger.warning("FPL bootstrap fetch failed: %s", e)
            return SourceResult("fpl_ep", None, BASIS_UNCONDITIONAL, COVERS_ALL,
                                note=f"FPL bootstrap unreachable: {e}")

    elements = (bootstrap or {}).get("elements") or []
    if not elements:
        return SourceResult("fpl_ep", None, BASIS_UNCONDITIONAL, COVERS_ALL,
                            note="FPL bootstrap carried no elements.")

    # FPL publishes two expectations and they describe different gameweeks:
    # `ep_this` is the event flagged `is_current`, `ep_next` the one flagged
    # `is_next`. Taking `ep_next` unconditionally makes this source describe
    # GW+1 the moment a deadline passes, and the engine's gameweek gate then
    # (correctly) throws it away -- so the source silently vanishes for most of
    # every gameweek. Pick the column that matches the gameweek being asked for.
    current_gw = next_gw = None
    for ev in (bootstrap or {}).get("events") or []:
        if ev.get("is_current"):
            current_gw = int(ev.get("id"))
        if ev.get("is_next"):
            next_gw = int(ev.get("id"))

    if gameweek is not None and current_gw == int(gameweek):
        ep_field, source_gw = "ep_this", current_gw
    elif gameweek is not None and next_gw == int(gameweek):
        ep_field, source_gw = "ep_next", next_gw
    else:
        # Cannot tell which gameweek is wanted: default to `ep_next` and report
        # the gameweek it really describes, so the gate can judge it.
        ep_field, source_gw = "ep_next", next_gw

    pos_map = {1: "G", 2: "D", 3: "M", 4: "F"}
    rows = []
    for e in elements:
        rows.append({
            "Player_ID": int(e.get("id")),
            "Player_Code": e.get("code"),
            "Position": pos_map.get(e.get("element_type")),
            "Proj": pd.to_numeric(e.get(ep_field), errors="coerce"),
            "Chance_Of_Playing": e.get("chance_of_playing_next_round"),
        })
    out = pd.DataFrame(rows)
    out["Proj"] = pd.to_numeric(out["Proj"], errors="coerce")
    out["Proj"] = out["Proj"].where(out["Proj"].gt(0))
    # The bootstrap's own availability read, used as the Start_Pct fallback when
    # FFP has not published. A null here means "no news", i.e. fully available.
    chance = pd.to_numeric(out["Chance_Of_Playing"], errors="coerce") / 100.0
    out["Start_Pct"] = chance.clip(0, 1)
    out = out.drop(columns=["Chance_Of_Playing"])

    return SourceResult("fpl_ep", out, BASIS_UNCONDITIONAL, COVERS_ALL,
                        gameweek=source_gw,
                        note=f"FPL {ep_field} for GW{source_gw}" if source_gw else "")


# =============================================================================
# Match odds (The Odds API)
# =============================================================================

def fetch_match_odds(api_key: Optional[str] = None) -> Optional[pd.DataFrame]:
    """EPL match odds from The Odds API, as implied probabilities.

    Odds are averaged across bookmakers and converted to implied percentages.
    Note the three outcomes sum to more than 100 -- that excess is the
    bookmaker's margin, and it is deliberately left in rather than normalised
    away, because a caller modelling from these needs to decide for itself how
    to handle it.

    Returns None when no ``ODDS_API_KEY`` is configured, which is not an error:
    the key is optional and every consumer degrades to not showing odds.
    """
    import os
    key = api_key or os.getenv("ODDS_API_KEY", "")
    if not key:
        _logger.debug("No ODDS_API_KEY configured")
        return None

    base_url = "https://api.the-odds-api.com/v4/sports/soccer_epl"

    try:
        # Fetch h2h odds
        h2h_resp = requests.get(
            f"{base_url}/odds",
            params={"apiKey": key, "regions": "uk", "markets": "h2h", "oddsFormat": "decimal"},
            timeout=15
        )
        h2h_resp.raise_for_status()
        h2h_data = h2h_resp.json()

        if not h2h_data:
            return None

        matches = []
        for match in h2h_data:
            home = match.get("home_team", "")
            away = match.get("away_team", "")
            kickoff = match.get("commence_time", "")

            # Get average odds across bookmakers
            h2h_odds = {"home": [], "draw": [], "away": []}
            for bm in match.get("bookmakers", []):
                for market in bm.get("markets", []):
                    if market.get("key") == "h2h":
                        for outcome in market.get("outcomes", []):
                            name = outcome.get("name", "")
                            price = outcome.get("price", 0)
                            if name == home:
                                h2h_odds["home"].append(price)
                            elif name == away:
                                h2h_odds["away"].append(price)
                            elif name == "Draw":
                                h2h_odds["draw"].append(price)

            # Convert average odds to implied probability
            def odds_to_prob(odds_list):
                if not odds_list:
                    return None
                avg_odds = sum(odds_list) / len(odds_list)
                return round((1 / avg_odds) * 100, 1) if avg_odds > 0 else None

            matches.append({
                "Home Team": home,
                "Away Team": away,
                "Kickoff": kickoff[:16].replace("T", " ") if kickoff else "",
                "Home Win %": odds_to_prob(h2h_odds["home"]),
                "Draw %": odds_to_prob(h2h_odds["draw"]),
                "Away Win %": odds_to_prob(h2h_odds["away"]),
            })

        df = pd.DataFrame(matches)
        _logger.debug("Odds API: fetched %d matches", len(df))
        return df

    except requests.exceptions.RequestException as e:
        _logger.warning("Failed to fetch Odds API data: %s", str(e))
        return None
    except Exception as e:
        _logger.warning("Error processing Odds API data: %s", str(e))
        return None


# ---------------------------------------------------------------------------
# A club-week FFP has inflated
# ---------------------------------------------------------------------------
#: A club-week whose single-fixture forecasts sit this many times above the
#: same players' own forecasts in their other single-fixture weeks (club
#: median) is not a fixture effect. Measured on the GW16 horizon (120
#: club-weeks): the largest real swing was 1.50x (Ipswich GW20); FFP's
#: Newcastle GW21 was 1.97x on one listed fixture (v Fulham, H) -- every
#: Newcastle player doubled, a double gameweek that neither FFP's own fixture
#: count nor FPL's fixture list has.
CLUB_WEEK_OUTLIER_RATIO = 1.75

#: Players at a club needed to call a club-week inflated: one player's spike
#: is team news, not a data error.
CLUB_WEEK_MIN_PLAYERS = 5

#: Only regular starters are compared: a rotation player's forecast swings
#: with his start chance, which is not what this is looking for.
CLUB_WEEK_MIN_START = 60.0


def inflated_club_weeks(df: Optional[pd.DataFrame],
                        threshold: float = CLUB_WEEK_OUTLIER_RATIO) -> list:
    """``[{"team", "gw", "ratio", "n"}]``: club-weeks whose single-fixture
    forecasts are far above the same players' other weeks.

    Ratio per player: his conditional forecast (`StartingPredicted`) that week
    over his median across the horizon's single-fixture weeks; the club-week
    ratio is the median over its regular starters. A double gameweek
    (`Fixture_Count` > 1) is excluded on both sides: doubling there is real.
    """
    need = {"Team", "FFP_GW", "Player_ID", "StartingPredicted"}
    if df is None or df.empty or not need <= set(df.columns):
        return []
    d = df.copy()
    count = (pd.to_numeric(d["Fixture_Count"], errors="coerce").fillna(1)
             if "Fixture_Count" in d.columns else pd.Series(1, index=d.index))
    start = (pd.to_numeric(d["Start"], errors="coerce").fillna(0)
             if "Start" in d.columns else pd.Series(100.0, index=d.index))
    d["_sp"] = pd.to_numeric(d["StartingPredicted"], errors="coerce")
    d = d[(count == 1) & (start >= CLUB_WEEK_MIN_START) & d["_sp"].notna()]
    if d.empty:
        return []
    med = d.groupby("Player_ID")["_sp"].transform("median")
    d["_ratio"] = d["_sp"] / med.where(med > 0.3)
    d = d[d["_ratio"].notna()]
    out = []
    for (team, gw), grp in d.groupby(["Team", "FFP_GW"]):
        if len(grp) < CLUB_WEEK_MIN_PLAYERS:
            continue
        ratio = float(grp["_ratio"].median())
        if ratio >= threshold:
            out.append({"team": team, "gw": int(gw), "ratio": round(ratio, 2), "n": int(len(grp))})
    return out


def damp_inflated_club_weeks(df: Optional[pd.DataFrame],
                             threshold: float = CLUB_WEEK_OUTLIER_RATIO):
    """``(df, damped)``: the horizon with each inflated club-week scaled back
    to the club's players' own typical level (divided by its ratio), and the
    list from :func:`inflated_club_weeks`.

    Scaled rather than dropped: a dropped week reads as a blank and scores 0,
    which inverts the error. Both point columns are scaled, so the basis
    relation between them is kept. The archive keeps FFP's raw numbers; this
    runs on the read path only.
    """
    damped = inflated_club_weeks(df, threshold)
    if not damped:
        return df, []
    df = df.copy()
    for item in damped:
        rows = (df["Team"] == item["team"]) & (pd.to_numeric(df["FFP_GW"], errors="coerce") == item["gw"])
        for col in ("StartingPredicted", "Predicted"):
            if col in df.columns:
                df.loc[rows, col] = pd.to_numeric(df.loc[rows, col], errors="coerce") / item["ratio"]
    return df, damped
