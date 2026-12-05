"""
Injury duration helpers — shared across Draft and Classic.

The FPL bootstrap exposes three availability signals of decreasing reliability:
a free-text ``news`` string (often carrying an explicit return date), a coarse
``chance_of_playing_next_round`` percentage, and a single-letter ``status`` code.
``estimate_games_to_miss`` walks them in that order.

This module is pure (no Streamlit, no network) so it is safe to import from
tests and from GitHub Actions.
"""

import logging
import re
from datetime import datetime, timedelta

import pandas as pd

# Plain `logging`, not `error_helpers.get_logger`: that module imports Streamlit,
# and this one's docstring has always claimed purity -- `projection_engine` now
# imports it, and a test asserts the engine loads with Streamlit absent. The
# logger it pulled in was never used.
_logger = logging.getLogger("fpl_app.injury_helpers")

# Total gameweeks in a Premier League season.
TOTAL_GWS = 38

# Floor on the injury multiplier.  A long-term-injured elite asset is still a
# rostered asset who eventually returns — he is never worth literally zero.
INJURY_FLOOR = 0.10


def _naive(moment):
    """``moment`` with any timezone dropped, so it can be compared to a parsed date.

    Return dates are parsed naive, while callers hand us whatever they have --
    ``gameweek_deadlines()`` reads tz-aware UTC stamps off the bootstrap.
    Subtracting one from the other raises, and this is the only place the two
    meet.
    """
    return moment.replace(tzinfo=None) if moment.tzinfo is not None else moment


#: How far into the past a year-less return date is still read as *this* year.
#:
#: Two bounds set it. FPL keeps `news` fresh: across all 25 players carrying a
#: parseable return date on 2026-10-12, the furthest any elapsed date had been
#: left unrevised was **2 days** (Dasilva, "back 10 Oct") -- and both of that
#: day's elapsed dates had been rewritten to "Unknown return date" within 24
#: hours. The other bound is the long-lag case that must *not* read as elapsed,
#: a season-ending injury: "ACL - Expected back 20 May" read in October is 145
#: days past. Thirty days sits an order of magnitude above the observed
#: staleness and well clear of that.
NEWS_DATE_GRACE_DAYS = 30


def _resolve_year(parsed, now, grace_days=NEWS_DATE_GRACE_DAYS):
    """Put a year-less return date in the right calendar year.

    **An elapsed return date means he is back, not that he is back in a year.**
    The year used to be inferred by rolling any past date *forward*. Measured on
    2026-10-12, "Expected back 10 Oct" became 10 Oct **2027**, so
    :func:`gameweeks_until` counted all 33 remaining deadlines as missed: two
    live players were written off for the rest of the season -- Dasilva and
    Eccles -- while both were in fact available. It reaches the ``Proj_Next3``
    cap, ``Injury_Mult`` and Waiver Wire drop protection alike, and every number
    it produced was individually plausible.

    But the roll-forward was there for a real case, and simply preferring the
    *nearest* year breaks it: "ACL - Expected back 20 May" read in October is
    145 days past and means next May, not nothing. Both readings are needed, and
    what separates them is **how far past** the date is -- days means stale news
    about a player who is back, months means a date that always belonged to next
    year.

    So the year is chosen to land the date in a window that opens
    ``grace_days`` before ``now``: the earliest candidate year not before that.
    A wheel with its cut point in the recent past wraps correctly in both
    directions, which a cut point at ``now`` does not -- "back 28 Dec" read on 7
    January is the mirror of the October bug, and rolling *forward* there writes
    a returning player off for nearly a season.
    """
    earliest = now - timedelta(days=grace_days)
    best = None
    for year in range(earliest.year - 1, earliest.year + 3):
        try:
            candidate = parsed.replace(year=year)
        except ValueError:          # 29 Feb in a non-leap year
            continue
        if candidate >= earliest and (best is None or candidate < best):
            best = candidate
    return best if best is not None else parsed


def _news_duration(news, deadlines=None, now=None):
    """Gameweeks missed *as the news text states*, or ``None`` if it states none.

    Separate from the bucket fallbacks because **zero is an answer**. Once the
    count comes from the real calendar rather than from days/7, a player back
    before the next deadline correctly yields 0 — and a caller that reads 0 as
    "the news said nothing" then falls through to the status default and writes
    him off. Pau Torres, "Expected back 10 Oct" with the GW6 deadline on 10 Oct,
    is that exact case: nothing missed, four gameweeks assumed.
    """
    news_str = "" if pd.isna(news) else str(news).strip()
    if not news_str:
        return None

    # Injectable so the tests can pin a reference date. They assert against real
    # dates off the live calendar, and judging those against the wall clock is
    # what had two of them failing sixteen days after they were written -- the
    # same defect as the production one below, seen from the test side.
    now = _naive(now if now is not None else datetime.now())

    # 1. An explicit return date: "Expected back 11 Oct".
    # "Suspended until 17 Oct" is a date too. Without it the text fell through to
    # the status default -- 3 gameweeks for `s` -- where the calendar says he
    # misses one.
    back_match = re.search(
        r'(?:expected\s+back|suspended\s+until|return[s]?\s+)'
        r'\s*(\d{1,2}\s+\w+(?:\s+\d{4})?)',
        news_str, re.IGNORECASE
    )
    if back_match:
        date_str = back_match.group(1)
        for fmt in ('%d %b %Y', '%d %B %Y', '%d %b', '%d %B'):
            try:
                parsed = datetime.strptime(date_str, fmt)
            except ValueError:
                continue
            if parsed.year == 1900:         # no year in the format
                parsed = _resolve_year(parsed, now)
            # Count real deadlines where the caller supplied them; the seven-day
            # approximation is the fallback for callers with no fixture list, and
            # is wrong across a break.
            if deadlines:
                return gameweeks_until(parsed, deadlines)
            days_until = (parsed - now).days
            return max(0, (days_until + 6) // 7)

    # 2. A suspension length: "Suspended for 3 matches". A count of matches, so
    #    the calendar cannot help and must not interfere.
    susp_match = re.search(r'suspended\s+(?:for\s+)?(\d+)', news_str, re.IGNORECASE)
    if susp_match:
        return int(susp_match.group(1))

    return None


def gameweeks_until(target, deadlines) -> int:
    """How many gameweek deadlines fall before ``target``.

    **A gameweek is not a week.** The season carries international breaks — the
    live calendar has 14 days before GW6 and 14 more between GW10 and GW11 —
    so dividing days by seven overstates how many gameweeks an absence covers,
    and it overstates worst during a break, which is exactly when a
    three-gameweek horizon reaches furthest into the future. Measured against
    all 26 players carrying a parseable return date on 2026-09-26, the
    seven-day arithmetic overstated **26 of 26** by a mean of 2.0 gameweeks:
    twelve players due back on the GW6 deadline day itself, missing nothing,
    were counted as missing two.

    A deadline falling on the return date counts as *playable* — "expected back
    10 Oct" reads as available for the 10 Oct fixtures.
    """
    if not deadlines or target is None:
        return 0
    target_date = target.date() if hasattr(target, "date") else target
    missed = 0
    for deadline in deadlines:
        day = deadline.date() if hasattr(deadline, "date") else deadline
        if day < target_date:
            missed += 1
    return missed


#: Where an absence estimate came from, loosest last. The distinction is the
#: whole point of reporting it: "2 gameweeks, because the news says back on
#: 22 Nov" and "4 gameweeks, because the status is 'i'" are the same number and
#: very different claims, and only the first says anything about *which*
#: gameweeks. Reported from the app: a Waiver Wire card recommended a deputy
#: goalkeeper on the strength of a 4-gameweek absence that was the status
#: default for "Head injury - Unknown return date".
ABSENCE_FROM_NEWS = "news"          # a stated return date or suspension length
ABSENCE_FROM_CHANCE = "chance"      # a chance_of_playing bucket -- a guess
ABSENCE_FROM_STATUS = "status"      # the status code alone -- a coarser guess
ABSENCE_NONE = "none"               # fit, or nothing to go on

#: The sources that state a *duration* rather than infer one. Only these may be
#: used to assert which future gameweeks a player misses -- see
#: ``stated_games_to_miss`` and the deputy-minutes gate in ``projection_engine``.
ABSENCE_STATED_SOURCES = (ABSENCE_FROM_NEWS,)


#: Bootstrap ``news`` phrasings that mean "he has left", not "he is hurt".
#:
#: ``status`` is ``'u'`` for a loan, a permanent exit **and** a merely
#: unavailable player, so the code alone cannot tell a departure from an injury
#: -- and the difference matters: a chance bucket reported a transferred player
#: as "~5 GW", which reads as a man due back next month. The line being drawn is
#: membership of the league, which is why `transfer_risk` draws it too.
#:
#: Two copies of this predicate had grown up independently, in `injuries.py` and
#: `waiver_core.py`, and they disagreed: one matched ``loan`` anywhere while the
#: other required ``on loan``, and only one caught the bootstrap's bare "not
#: included in squad". Consolidated here because the returning-elite watch
#: depends on it being right: **7 of 18 raw candidate rows were departures**, and
#: every one of them reads as a plausible injury row.
#:
#: `transfer_risk._JOINED_RE` is deliberately *not* folded in. It looks similar
#: and does a different job -- it captures *which club* a player joined, bounded
#: on both sides so a headline's trailing clause is not swallowed. Replacing it
#: with a boolean predicate would throw the destination away, and the
#: destination is the whole transfer-risk model.
# ``loan`` is matched as a bare substring rather than a whole word, which is
# the broadest of the three patterns this replaces (``waiver_core``'s). It
# costs nothing: no English word contains "loan" but the loan family itself,
# and narrowing it to ``\\bloan\\b`` silently dropped "Loaned out".
# "departed" covers FPL's free-agent wording ("has departed the club as a
# free agent"), which read as an injury with a guessed ~5 GW absence.
_DEPARTURE_PATTERN = r"has joined|has left|departed|not included in squad|loan"
_DEPARTED_RE = re.compile(_DEPARTURE_PATTERN, re.IGNORECASE)


def is_departed(news) -> bool:
    """Does this ``news`` text say the player has left the league?

    Prose rather than ``status``, because ``'u'`` covers a departure and an
    ordinary absence alike. A missing or non-string value is not a departure --
    the safe direction, since a false positive *hides* a player who is merely
    injured.
    """
    if news is None:
        return False
    try:
        if pd.isna(news):
            return False
    except (TypeError, ValueError):
        pass
    return bool(_DEPARTED_RE.search(str(news)))


def departed_mask(news) -> pd.Series:
    """``is_departed`` over a Series, as a boolean Series aligned to its index."""
    s = pd.Series(news)
    return s.astype("string").fillna("").str.contains(
        _DEPARTURE_PATTERN, case=False, na=False, regex=True)


def absence_estimate(news, chance, status, deadlines=None, now=None):
    """``(gameweeks_missed, source)`` -- the estimate and where it came from.

    ``estimate_games_to_miss`` answers with a number and discards which of its
    four rungs produced it, and the rungs are not equally trustworthy: the first
    reads a duration the news states, the other three infer one from a code.
    CLAUDE.md records why that matters -- the buckets are a guess, so "25% chance"
    becomes "misses 3 games" on no evidence -- and ``stated_games_to_miss``
    already exists to keep those guesses out of claims about future gameweeks.

    This returns the provenance instead of throwing it away, so a caller can
    render it (the Injuries page) or gate on it (the deputy-minutes cap).
    The resolution order is ``estimate_games_to_miss``'s, unchanged.
    """
    from_news = _news_duration(news, deadlines, now=now)
    if from_news is not None:
        return from_news, ABSENCE_FROM_NEWS

    gws = estimate_games_to_miss(news, chance, status, deadlines=deadlines, now=now)
    if gws == 0:
        return 0, ABSENCE_NONE
    if not pd.isna(chance):
        try:
            float(chance)
            return gws, ABSENCE_FROM_CHANCE
        except (ValueError, TypeError):
            pass
    return gws, ABSENCE_FROM_STATUS


def news_stated_games_to_miss(news, deadlines=None, now=None):
    """Gameweeks missed **only** where the news text states a duration.

    Stricter than ``stated_games_to_miss``, which also accepts an out-of-squad
    status code. That is right for a *discount*, and wrong for asserting that a
    deputy stops starting in a particular week: "Unknown return date" means
    unknown, and a decay built on the status default would invent the very fact
    the text declines to give.
    """
    return _news_duration(news, deadlines, now=now)


def estimate_games_to_miss(news, chance, status, deadlines=None, now=None) -> int:
    """Estimate how many gameweeks a player will miss.

    Resolution order, most to least reliable:
      1. An explicit return date in ``news`` ("Expected back 15 Nov").
      2. A suspension length in ``news`` ("Suspended for 3 matches").
      3. ``chance_of_playing`` buckets.
      4. The ``status`` code.

    Returns 0 for a fully available player.

    Moved verbatim from ``scripts/draft/waiver_wire.py`` so Draft waiver logic and
    team-strength scoring share one implementation.
    """
    from_news = _news_duration(news, deadlines, now=now)
    if from_news is not None:
        return from_news

    # 3. Fallback from chance_of_playing
    if not pd.isna(chance):
        try:
            c = float(chance)
            # **100 means fit, and must return 0.** FPL states an explicit 100
            # once news is resolved -- live, 84 players carry `chance == 100`
            # with `status == 'a'` -- so without this the bucket below reported
            # them as missing a gameweek, and `team_strength` applied an injury
            # discount to a fully available squad. The `status` check that would
            # have returned 0 is never reached, because a stated chance wins
            # over it by design.
            if c >= 100:
                return 0
            if c >= 75:
                return 1
            if c >= 50:
                return 2
            if c >= 25:
                return 3
            return 5
        except (ValueError, TypeError):
            pass

    # 4. Fallback from status
    if not pd.isna(status):
        s = str(status).lower()
        if s == 'a':
            return 0
        if s == 'd':
            return 2
        if s in ('i', 'n'):
            return 4
        if s in ('s', 'u'):
            return 3

    return 0


#: Status codes meaning FPL has taken the player out of the squad, rather than
#: merely flagged a doubt. ``d`` is deliberately absent: a doubtful player may
#: well play, which is what makes him doubtful.
OUT_OF_SQUAD_STATUSES = ("i", "s", "u", "n")


def stated_games_to_miss(news, chance, status, deadlines=None, now=None):
    """Games missed where the *source states a duration*, else ``None``.

    :func:`estimate_games_to_miss` always answers, falling back through
    ``chance`` buckets to the ``status`` code, which is right for a discount --
    something is better than nothing. It is wrong for anything that treats the
    answer as a fact about *future* gameweeks, because the buckets are a guess:
    "25% chance" becomes "misses 3 games" on no evidence at all, and applied to
    a three-gameweek horizon that writes off a player who may be back next week.

    So this returns a number only where the duration is stated:

      * an explicit return date in ``news`` ("Expected back 11 Oct"),
      * a suspension length ("Suspended for 3 matches"),
      * a status that means *out of the squad* rather than doubtful.

    A doubtful player with no date gets ``None``: whether he plays *this* week
    is already priced by his start probability, and nothing is known about the
    two weeks after it.
    """
    # `_news_duration` answers None when the text states no duration, which is
    # what separates "no information" from "back before the next deadline". A
    # keyword match by hand would instead let "Unspecified injury - Unknown
    # return date" through on the word "return", and reading its 0 as "nothing
    # stated" would write off a player who misses nothing.
    from_news = _news_duration(news, deadlines, now=now)
    if from_news is not None:
        return from_news

    if not pd.isna(status) and str(status).lower() in OUT_OF_SQUAD_STATUSES:
        return estimate_games_to_miss(None, None, status)

    return None


def games_to_miss_series(news, chance, status, index, deadlines=None, now=None) -> pd.Series:
    """:func:`stated_games_to_miss` over aligned Series, 0 where nothing is stated.

    The scalar version runs regexes over free text, so it is only called for
    players carrying *some* availability signal -- a status that is not ``a`` or
    a stated chance below 100. Live that is 205 of 667 rows, and the rest are
    zero by definition rather than by computation.
    """
    # Callers pass whatever they have -- `blend_aligned` takes a bare list as
    # often as an Index -- so normalise before any positional indexing.
    index = pd.Index(index)
    news = _as_series(news, index)
    chance = pd.to_numeric(_as_series(chance, index), errors="coerce")
    status = _as_series(status, index).astype("object")

    flagged = (status.notna() & ~status.isin(["a", ""])) | (chance.notna() & chance.lt(100))
    flagged = flagged.reindex(index).fillna(False).astype(bool)

    out = pd.Series(0, index=index, dtype="int64")
    for idx in index[flagged.to_numpy()]:
        stated = stated_games_to_miss(news.get(idx), chance.get(idx), status.get(idx),
                                      deadlines=deadlines, now=now)
        if stated is not None:
            out.at[idx] = stated
    return out


def _as_series(value, index) -> pd.Series:
    """``value`` as a Series on ``index``; an all-NaN one when it is absent."""
    if value is None:
        return pd.Series([float("nan")] * len(index), index=index, dtype="object")
    if isinstance(value, pd.Series):
        return value.reindex(index)
    return pd.Series([value] * len(index), index=index)


def gameweeks_remaining(current_gw, total_gws: int = TOTAL_GWS) -> int:
    """Gameweeks left in the season *including* the current one.  Never below 1."""
    try:
        gw = int(current_gw)
    except (ValueError, TypeError):
        gw = 1
    return max(1, total_gws - gw + 1)


def injury_multiplier(gws_missed, current_gw, total_gws: int = TOTAL_GWS,
                      floor: float = INJURY_FLOOR) -> float:
    """Season-aware availability multiplier in ``[floor, 1.0]``.

    Scales by the *fraction of the remaining season* a player will miss, so the
    same absence costs more the later it lands:

        GW3,  5 GWs missed of 36 remaining -> 1 - 0.139 = 0.861
        GW20, 5 GWs missed of 19 remaining -> 1 - 0.263 = 0.737
        GW34, 5 GWs missed of  5 remaining -> floor

    A fully fit player (``gws_missed`` 0) always returns exactly 1.0.
    """
    try:
        missed = float(gws_missed)
    except (ValueError, TypeError):
        return 1.0

    if pd.isna(missed) or missed <= 0:
        return 1.0

    remaining = gameweeks_remaining(current_gw, total_gws)
    frac = min(1.0, missed / remaining)
    return max(floor, 1.0 - frac)
