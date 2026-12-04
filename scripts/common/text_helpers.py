"""
Text & String Normalization, Constants, and Position/Team Mapping.

Shared text-processing utilities, team name mappings, and position converters
used across the FPL Management App.
"""

import logging
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# CONSTANTS & CONFIGURATION
# =============================================================================

from datetime import datetime
from zoneinfo import ZoneInfo

_logger = logging.getLogger("fpl_app.text_helpers")

#: Team names already warned about, so an unmapped club logs once per process
#: rather than once per row. See _to_short_team_code().
_UNKNOWN_TEAMS_WARNED = set()

# Timezone
TZ_ET = ZoneInfo("America/New_York")

# Team name mappings (RotoWire full names -> FPL short codes).
# Intentionally append-only across seasons: teams relegated out of the Premier
# League stay listed (rather than being deleted) since they may be promoted
# back in a future season, and keeping them costs nothing — they simply won't
# appear in current-season fixtures/rosters.
#
# Promoted clubs must still be *added* each season. Missing one is not loud: a
# newly-promoted Leeds fell through to _to_short_team_code()'s naive 3-letter
# guess, which happened to be right ("LEE") but logged a warning on every row of
# every player table. tests/live/ now fails when a current club is absent.
TEAM_FULL_TO_SHORT = {
    # Rotowire's *lineups* page spells clubs out formally ("AFC Bournemouth",
    # "Brighton & Hove Albion") where every other source uses the short form.
    # An unmapped label is not cosmetic here: the Projected Lineups gameweek
    # filter resolves both sides through this map, and a club it cannot resolve
    # cannot be matched to a fixture.
    "AFC Bournemouth": "BOU",
    "Brighton & Hove Albion": "BHA", "Brighton and Hove Albion": "BHA",
    "Newcastle United": "NEW", "Newcastle Utd": "NEW",
    "Arsenal": "ARS", "Aston Villa": "AVL", "Bournemouth": "BOU",
    "Brentford": "BRE", "Brighton": "BHA", "Chelsea": "CHE",
    "Coventry": "COV", "Coventry City": "COV",
    "Crystal Palace": "CRY", "Everton": "EVE", "Fulham": "FUL",
    "Hull": "HUL", "Hull City": "HUL",
    "Ipswich": "IPS", "Ipswich Town": "IPS",
    "Leeds": "LEE", "Leeds United": "LEE", "Leeds Utd": "LEE",
    "Leicester": "LEI", "Liverpool": "LIV",
    "Man City": "MCI", "Man Utd": "MUN", "Newcastle": "NEW",
    "Nott'm Forest": "NFO", "Southampton": "SOU", "Spurs": "TOT",
    "Sunderland": "SUN",
    "West Ham": "WHU", "Wolves": "WOL",
    # Common variations
    "Manchester City": "MCI", "Manchester United": "MUN",
    "Manchester Utd": "MUN", "Nottingham Forest": "NFO",
    "Tottenham": "TOT", "Tottenham Hotspur": "TOT",
    # Fantasy Football Pundit's spelling. Missing it sent all 28 Forest rows
    # past the (name, team) tiers and into the loose fallbacks.
    "Notts Forest": "NFO",
    # premierleague.com's XI graphics are titled "Nottm Forest Matchweek 4 line
    # up" -- no apostrophe. An unmapped label there drops that club's graphic.
    "Nottm Forest": "NFO",
    # Sportsgambler's lineups page. "Nott'm Forest" here uses a *curly*
    # apostrophe (U+2019), not the straight one above, and Forest is the only
    # club in the league carrying one -- so an explicit key is cheaper and more
    # obvious than normalising punctuation inside every caller of this map.
    # An unmapped label on that page fails closed: the club gets no XI opinion
    # at all, so these two keys are worth 2 of 20 clubs' start signal.
    "Nott’m Forest": "NFO",
    "Man United": "MUN",
}

# Position mappings (various formats -> G/D/M/F)
POS_MAP_TO_RW = {
    "GK": "G", "GKP": "G", "G": "G", "Goalkeeper": "G",
    "DEF": "D", "D": "D", "Defender": "D",
    "MID": "M", "M": "M", "Midfielder": "M",
    "FWD": "F", "FW": "F", "F": "F", "Forward": "F",
}

# Player name aliases for difficult matches (FPL full name -> Rotowire display name)
# Brazilian players often have long full names but short display names
# Add new mappings here when you encounter incorrectly matched players
PLAYER_ALIASES = {
    "Carlos Henrique Casimiro": "Casemiro",
    "João Pedro Junqueira de Jesus": "Joao Pedro",
    "Pedro Porro Sauceda": "Pedro Porro",
}


# =============================================================================
# TEXT & STRING NORMALIZATION
# =============================================================================

def _clean_player_name(s: str) -> str:
    """Lowercase, remove accents and non-alphanumerics for robust matching keys."""
    s = _strip_accents(s).lower()
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_text(x: str) -> str:
    """Lowercase, strip accents, collapse spaces for fuzzy matching."""
    s = str(x).strip()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = " ".join(s.lower().split())
    return s


def _strip_accents(s: str) -> str:
    """Remove diacritics/accents and normalize whitespace."""
    if pd.isna(s):
        return ""
    s = unicodedata.normalize("NFKD", str(s))
    s = s.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip()


def clean_text(s: Any) -> str:
    """Clean and normalize text by collapsing whitespace."""
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_apostrophes(text):
    """
    Normalizes text by converting different apostrophe types to a standard straight apostrophe.

    Parameters:
    - text (str): The text to normalize.

    Returns:
    - str: The normalized text.
    """
    if text is None:
        return None
    # Normalize Unicode and replace curly apostrophes with straight apostrophes
    return unicodedata.normalize('NFKC', text).replace("\u2019", "'").strip().lower()


def normalize_name(name: str) -> str:
    """Remove diacritics, normalize spacing/case for matching."""
    if name is None:
        return ""
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_str = "".join([c for c in nfkd if not unicodedata.combining(c)])
    return re.sub(r"\s+", " ", ascii_str).strip()


def remove_duplicate_words(name):
    """Function to remove duplicate consecutive words."""
    return re.sub(r'\b(\w+)\s+\1\b', r'\1', name)


# =============================================================================
# POSITION & TEAM MAPPING
# =============================================================================

def _map_position_to_rw(pos_val):
    """Map any reasonable position variant to {'G','D','M','F'}."""
    if pd.isna(pos_val):
        return ""
    p = str(pos_val).strip()
    # direct mapping
    if p in POS_MAP_TO_RW:
        return POS_MAP_TO_RW[p]

    # If it's numeric (FPL element_type: 1..4)
    if p.isdigit():
        return {"1": "G", "2": "D", "3": "M", "4": "F"}.get(p, "")

    # Heuristics
    p_up = p.upper()
    for key, val in POS_MAP_TO_RW.items():
        if p_up.startswith(key):
            return val
    return p_up[:1]  # fallback: first letter


def _to_short_team_code(team_val, teams_df=None):
    """
    Convert a team value to a 3-letter short code.
    - If `teams_df` (FPL bootstrap teams) is provided, it should contain id + short_name.
    - If `team_val` already looks like a 3-letter code, keep it.
    - Else try mapping via TEAM_FULL_TO_SHORT.
    """
    if pd.isna(team_val):
        return ""
    s = str(team_val).strip()

    # Already like 'MCI'
    if re.fullmatch(r"[A-Z]{3}", s):
        return s

    # Try dictionary mapping (RotoWire-style team strings)
    if s in TEAM_FULL_TO_SHORT:
        return TEAM_FULL_TO_SHORT[s]

    # If it's a number and we have teams_df (FPL team id path)
    if teams_df is not None:
        try:
            tid = int(s)
            row = teams_df.loc[teams_df["id"] == tid]
            if not row.empty and "short_name" in row.columns:
                return str(row.iloc[0]["short_name"])
        except Exception:
            pass

    # Best effort: return uppercase 3-letter heuristic. This is a naive guess
    # (e.g. "Sheffield Utd" -> "SHE", not the real "SHU") — log it so a newly
    # promoted/renamed team that's missing from TEAM_FULL_TO_SHORT is visible
    # in logs rather than silently producing a wrong team code downstream.
    #
    # Warn once per unknown name per process. This runs per *row* of every player
    # table, so a single missing club used to emit the same line dozens of times
    # per page load and drown the log it was meant to draw attention to.
    guess = re.sub(r"[^A-Za-z]", "", s).upper()[:3]
    if s not in _UNKNOWN_TEAMS_WARNED:
        _UNKNOWN_TEAMS_WARNED.add(s)
        _logger.warning(
            "_to_short_team_code: %r not found in TEAM_FULL_TO_SHORT, guessing %r — "
            "add this team to TEAM_FULL_TO_SHORT if the guess is wrong.",
            s, guess,
        )
    return guess if len(guess) == 3 else s


def format_team_name(name):
    """
    Formats a team name by normalizing apostrophes and capitalizing each word.

    Parameters:
    - name (str): The team name to format.

    Returns:
    - str: The formatted team name.
    """
    if name is None:
        return None
    # Normalize Unicode and replace curly apostrophes with straight apostrophes
    normalized_name = unicodedata.normalize('NFKC', name).replace("\u2019", "'").strip()
    # Raise the first letter of each word and leave the rest as the manager
    # typed it: `str.capitalize()` lowercases everything after the first
    # letter, so "RIP Gary's Boys" read "Rip Gary's Boys" and
    # "BigBobbyGolazoFC" read "Bigbobbygolazofc".
    return ' '.join(word[:1].upper() + word[1:] for word in normalized_name.split())


def position_converter(element_type):
    """Converts element type to position name."""
    return {1: 'G', 2: 'D', 3: 'M', 4: 'F'}.get(element_type, 'Unknown')


def ordinal(n: int) -> str:
    """Formats an integer as an ordinal string, e.g. 1 -> '1st', 4 -> '4th'."""
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def to_display_name(first_name, second_name=None, web_name=None) -> str:
    """Build the app's standard display name for a player.

    **This is the preferred format for player names anywhere in the UI.**

    The FPL bootstrap stores a full legal name that nobody uses in conversation
    ("Bruno Borges Fernandes", "Rúben dos Santos Gato Alves Dias") and a
    `web_name` that is often too terse or abbreviated to stand alone
    ("B.Fernandes", "A.Becker", "Raya"). Neither is what a manager expects to
    read. This returns the common name instead: "Bruno Fernandes", "Alisson
    Becker", "David Raya".

    Rules, in order:
      1. Abbreviated web_name ("B.Fernandes") -> expand the initial from
         first_name: "Bruno Fernandes".
      1b. The initial is *trailing* instead ("Matheus N.", "Bruno G.",
         "Toth.A") -> expand it from the full name: "Matheus Nunes", "Bruno
         Guimaraes", "Alex Toth".
      2. web_name is already the whole name people use (it equals first_name,
         or first_name already contains it) -> use the longer of the two, so
         "Gabriel" stays "Gabriel" and "Thiago" becomes "Igor Thiago".
      3. web_name is a surname drawn from second_name -> "first_name web_name".
      4. Anything unexpected -> the full name when web_name is still
         abbreviated, else web_name.

    **An abbreviation must never be the thing we render.** Rule 1 took the last
    dot-segment as a surname without checking it was a word, and rule 4 then
    preferred web_name over the complete name it already had, so five live
    players came out abbreviated or simply wrong: Matheus Nunes as "Matheus
    N.", Bruno Guimaraes as "Bruno G.", and -- worse -- Alex Toth as **"Alex
    A"** and Junior Kroupi as **"Junior Jr"**, both printing an initial where a
    surname belongs. Reported as a search for "Nunes" returning nothing on the
    Projections Hub, which is the mildest reading of it: a name nobody can
    search is also a name nobody can recognise.

    Args:
        first_name: FPL `first_name`, or a full name if the others are omitted.
        second_name: FPL `second_name`.
        web_name: FPL `web_name`.

    Returns:
        The display name, or "" when there is nothing usable.
    """
    first = clean_text(first_name)
    second = clean_text(second_name)
    web = clean_text(web_name)

    full_name = " ".join(p for p in (first, second) if p).strip()
    if not web:
        return full_name
    if not first:
        return web

    # 1. "B.Fernandes" / "A. Becker" -> take the surname, keep the real first name.
    #
    #    The segment has to be a word the player actually has. Taking it on
    #    faith turned "Toth.A" into "Alex A" and "Kroupi.Jr" into "Junior Jr",
    #    printing an initial and a generational suffix as though either were a
    #    surname.
    if "." in web:
        surname = web.split(".")[-1].strip()
        initial = web.split(".")[0].strip()

        # The ordinary shape: the trailing segment really is the surname.
        # Checked against `second_name` specifically, not against the whole
        # name -- see 1a for why.
        if len(surname) > 1 and second and _name_contains(second, surname):
            return ("%s %s" % (first, surname)).strip()

        # 1a. "O.Dango" -- the initial is the *surname's* and the trailing
        #     segment is the forename, which is the reverse of every other
        #     abbreviation FPL publishes. Of the 31 players with a leading
        #     initial, 30 are `FirstInitial.Surname` ("J.Timber") and this is
        #     the only inversion -- so the discriminator is which field the
        #     trailing segment belongs to, not its position in `web_name`.
        #
        #     Checking the trailing segment against the *full* name instead of
        #     against `second_name` is what produced "Dango Dango": his own
        #     forename was accepted as his surname because the name does
        #     contain it. Reported from the app.
        if (len(surname) > 1 and len(initial) == 1 and second
                and _name_contains(first, surname)):
            initial_norm = _strip_accents(initial).lower()
            for word in second.split():
                if _strip_accents(word)[:1].lower() == initial_norm:
                    return ("%s %s" % (first, word)).strip()
            return ("%s %s" % (first, second.split()[-1])).strip()

        # Any other word the player actually has. Kept so a shape neither
        # branch above recognises still renders a real name rather than
        # falling through to the raw abbreviation.
        if len(surname) > 1 and _name_contains(full_name, surname):
            return ("%s %s" % (first, surname)).strip()

        # 1b. The abbreviation is at the *end* -- FPL shortens the surname for
        #     some players rather than the first name ("Matheus N.", "Bruno
        #     G."), and for a couple it reverses the order too ("Toth.A").
        expanded = _expand_trailing_initial(first, second, web)
        if expanded:
            return expanded

    first_norm = _strip_accents(first).lower()
    web_norm = _strip_accents(web).lower()

    # 2. web_name adds nothing to first_name (mononyms, and players whose
    #    surname already sits in the first_name field).
    if web_norm == first_norm or web_norm in first_norm.split():
        return first if len(first) >= len(web) else web

    # 3. The usual case: web_name is the surname.
    if not second or web_norm in _strip_accents(second).lower():
        return ("%s %s" % (first, web)).strip()

    # 4. Unrecognised shape. web_name is the safer of the two to show *unless*
    #    it is still an abbreviation, in which case the complete name is -- it
    #    is always readable, and always searchable.
    return full_name if _looks_abbreviated(web) else web


def _name_contains(full_name: str, word: str) -> bool:
    """Is ``word`` one of ``full_name``'s words, accents aside?"""
    target = _strip_accents(word).lower()
    return target in [_strip_accents(w).lower() for w in full_name.split()]


def _looks_abbreviated(web: str) -> bool:
    """Does this web_name still contain a shortened name part?

    A dot, or a bare single letter standing where a name should be. Both mean
    the complete name is the better thing to render.
    """
    if "." in web:
        return True
    return any(len(tok) == 1 and tok.isalpha() for tok in web.split())


def _expand_trailing_initial(first: str, second: str, web: str):
    """``("Matheus", "Nunes", "Matheus N.")`` -> ``"Matheus Nunes"``, or None.

    The initial is matched against the player's own name parts, preferring
    ``second_name`` -- a trailing initial is usually the surname -- and falling
    back to ``first_name``, which is where "Toth.A" finds its "Alex".

    The result is ordered by **legal-name position**, not by the order
    web_name happens to use, because some of these reverse it: "Toth.A" is
    surname-first and must still render "Alex Toth".
    """
    tokens = [t for t in re.split(r"[.\s]+", web) if t]
    if len(tokens) < 2:
        return None
    initial = tokens[-1]
    if len(initial) != 1 or not initial.isalpha():
        return None

    prefix = [t for t in tokens[:-1] if len(t) > 1]
    if not prefix:
        return None

    legal = (first or "").split() + (second or "").split()
    target = _strip_accents(initial).lower()
    taken = {_strip_accents(t).lower() for t in prefix}
    expansion = next(
        (w for w in ((second or "").split() + (first or "").split())
         if _strip_accents(w).lower().startswith(target)
         and _strip_accents(w).lower() not in taken),
        None,
    )
    if expansion is None:
        return None

    chosen = prefix + [expansion]
    order = {_strip_accents(w).lower(): i for i, w in enumerate(legal)}
    chosen.sort(key=lambda w: order.get(_strip_accents(w).lower(), -1))
    return " ".join(chosen)


def format_deadline_stamp(when) -> str:
    """A deadline as "Fri Oct 9, 6:00 AM ET" -- weekday **and** date.

    Both deadline cards used to render `%a %I:%M %p ET`, which gives "Fri 6:00 AM
    ET" and is read as *this* Friday. Measured 2026-09-26 that was wrong by
    thirteen days, and worse, GW6 and GW7 -- a week apart -- rendered identically,
    so the card could not distinguish the deadline you have from the one after it.

    `%-d` and `%-I` strip leading zeros but are glibc/BSD-only. The hack they were
    replaced with, `replace(" 0", " ", 1)` over the whole string, removes the
    first zero it finds *anywhere*: on "Fri Oct 09, 06:00" that is the day, and
    the card would read "Fri Oct 9, 06:00". So the components are assembled by
    hand.

    Returns "" for anything unusable, so a caller can branch on falsiness.
    """
    if when is None:
        return ""
    try:
        local = when.astimezone(TZ_ET)
    except (ValueError, TypeError, AttributeError):
        return ""
    day = "%s %s %d" % (local.strftime("%a"), local.strftime("%b"), local.day)
    clock = "%d:%02d %s" % (local.hour % 12 or 12, local.minute, local.strftime("%p"))
    return "%s, %s ET" % (day, clock)


def format_time_until(when, now=None) -> str:
    """How far away ``when`` is, as "in 13 days" / "tomorrow" / "in 6 hours".

    The forward-looking sibling of :func:`format_last_updated`'s "(3h ago)", and
    it exists for the same reason: a bare timestamp does not tell you at a glance
    what you need to know. A deadline card reading "Fri 6:00 AM ET" is read as
    *this* Friday, and during an international break it is not — GW6's waiver
    deadline was Friday 9 October, thirteen days out, while the card said only
    "Fri".

    Returns "" for anything unusable, so a caller can append it unconditionally.
    """
    if when is None:
        return ""
    try:
        local = when.astimezone(TZ_ET)
        reference = (now or datetime.now(TZ_ET)).astimezone(TZ_ET)
    except (ValueError, TypeError, AttributeError):
        return ""

    seconds = (local - reference).total_seconds()
    if seconds < 0:
        return "passed"
    minutes = seconds / 60.0
    if minutes < 60:
        return "in %d min" % max(1, int(round(minutes)))

    hours = minutes / 60.0
    # Calendar days, not 24-hour blocks: a deadline tomorrow at 06:00 is
    # "tomorrow" whether it is 20 hours away or 4.
    days = (local.date() - reference.date()).days
    if days == 0:
        return "in %d hour%s" % (int(round(hours)), "" if int(round(hours)) == 1 else "s")
    if days == 1:
        return "tomorrow"
    return "in %d days" % days


def format_last_updated(when, include_age: bool = True) -> str:
    """Render a source's publish time as "Aug 20, 2026 10:54 AM ET (3h ago)".

    The age is the point of this: a weekly projection table published before the
    last team-news cycle is worth materially less than one published after it,
    and the raw timestamp alone doesn't make that obvious at a glance.

    Args:
        when: Timezone-aware datetime, or None.
        include_age: Append the relative age in parentheses.

    Returns:
        Formatted string, or "Unknown" when `when` is None.
    """
    if when is None:
        return "Unknown"

    try:
        local = when.astimezone(TZ_ET)
    except (ValueError, TypeError):
        return "Unknown"

    stamp = local.strftime("%b %-d, %Y %-I:%M %p ET")
    if not include_age:
        return stamp

    age = relative_age(when)
    return "%s (%s)" % (stamp, age or "Unknown")


def relative_age(when) -> str:
    """Just the age -- "3h ago" -- without the timestamp in front of it.

    Factored out of `format_last_updated` rather than written beside it: the
    Projections Hub's source strip has room for an age and not for a full
    stamp, and two implementations of "how old is this" would eventually
    disagree about the boundary between hours and days. The full formatter
    still renders exactly what it always did.

    Returns "" for a missing or unreadable time, so a caller can fall back
    rather than print "Unknown" inside a one-line strip.
    """
    if when is None:
        return ""
    try:
        local = when.astimezone(TZ_ET)
    except (ValueError, TypeError):
        return ""

    delta = datetime.now(TZ_ET) - local
    minutes = delta.total_seconds() / 60.0
    if minutes < 0:
        return "just now"          # clock skew between us and the source
    if minutes < 60:
        return "%dm ago" % int(minutes)
    if minutes < 60 * 24:
        return "%dh ago" % int(minutes // 60)
    days = int(minutes // (60 * 24))
    return "1 day ago" if days == 1 else "%d days ago" % days


def canonical_normalize(name: str) -> str:
    """
    Single source of truth for name normalization.

    Converts player names to a canonical form for matching:
    - Manual substitution for special characters (ø, æ, ð, etc.)
    - NFKD unicode normalize (decomposes accented characters)
    - ASCII encode (strips accents)
    - Lowercase
    - Remove non-alphanumeric characters
    - Collapse whitespace

    Examples:
        "Raúl Jiménez" -> "raul jimenez"
        "Bruno Fernandes" -> "bruno fernandes"
        "Heung-Min Son" -> "heungmin son"
        "N'Golo Kanté" -> "ngolo kante"
        "Rasmus Højlund" -> "rasmus hojlund"
        "Ferdi Kadıoğlu" -> "ferdi kadioglu"

    Args:
        name: Player name to normalize

    Returns:
        Canonical normalized name string
    """
    if pd.isna(name) or name is None:
        return ""

    s = str(name).strip()

    # Manual substitution for special characters that don't decompose cleanly
    special_chars = {
        'ø': 'o', 'Ø': 'O',
        'æ': 'ae', 'Æ': 'AE',
        'œ': 'oe', 'Œ': 'OE',
        'ð': 'd', 'Ð': 'D',
        'þ': 'th', 'Þ': 'Th',
        'ł': 'l', 'Ł': 'L',
        'đ': 'd', 'Đ': 'D',
        'ß': 'ss',
        # Turkish dotless/dotted i. NFKD leaves 'ı' (U+0131) whole and the
        # ASCII encode then *drops* it, so "Kadıoğlu" became "kadoglu" and
        # never met a source writing "Kadioglu" -- which cost Brighton its
        # complete projected XI, and with it the per-club benching gate.
        'ı': 'i', 'İ': 'I',
    }
    for char, replacement in special_chars.items():
        s = s.replace(char, replacement)

    # NFKD decomposition separates accents from base characters
    s = unicodedata.normalize("NFKD", s)

    # Encode to ASCII (drops accent characters) then decode back
    s = s.encode("ascii", "ignore").decode("ascii")

    # Lowercase
    s = s.lower()

    # Remove non-alphanumeric except spaces
    s = re.sub(r"[^a-z0-9 ]", "", s)

    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()

    return s


def compact_html(html: str) -> str:
    """Flatten a multi-line HTML block onto one line before rendering it.

    A blank line **ends an HTML block** in Markdown: everything after it is
    parsed as fresh Markdown, and at four spaces of indentation that means an
    indented code block. So an optional fragment that renders to "" on a line of
    its own -- an ownership badge on a player who is neither template nor
    differential, a card with no hit verdict -- leaves a blank line mid-card and
    the closing ``</div>`` reaches the user as literal text.

    It is invisible until the data makes it visible: the same card renders
    correctly for a 25%-owned player and breaks for a 9%-owned one. Use this on
    any multi-line HTML passed to ``st.markdown(..., unsafe_allow_html=True)``.
    ``components.html()`` renders raw HTML in an iframe and needs no such care.

    Lines are joined with a space, so a CSS declaration split across source
    lines survives intact.
    """
    return " ".join(line.strip() for line in html.splitlines() if line.strip())


# ---------------------------------------------------------------------------
# Club colours for charts
# ---------------------------------------------------------------------------

#: Labels that appear in FPL's `team_name` but not in ``config.TEAM_COLORS``.
#: Measured against the live bootstrap, "Ipswich Town" was the only mismatch --
#: but the point of the map is that the next one costs a grey bar rather than a
#: KeyError.
_TEAM_COLOR_ALIASES = {
    "Ipswich Town": "Ipswich",
    "Manchester City": "Man City",
    "Manchester United": "Man Utd",
    "Man United": "Man Utd",
    "Tottenham": "Spurs",
    "Tottenham Hotspur": "Spurs",
    "Nottingham Forest": "Nott'm Forest",
    "Nottm Forest": "Nott'm Forest",
    "Newcastle United": "Newcastle",
    "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton",
    "AFC Bournemouth": "Bournemouth",
    "Leeds United": "Leeds",
    "West Ham United": "West Ham",
    "Sheffield United": "Sheffield Utd",
}

#: Fallback for a club with no colour on file. Deliberately a neutral grey
#: rather than a palette colour: an unmapped club should look unmapped, not like
#: somebody else.
TEAM_COLOR_FALLBACK = "#8A8F98"

#: Above this relative luminance a colour is too pale to tell from another pale
#: one on a dark chart. Two clubs ship a white primary (Fulham and Spurs), so
#: without a tie-break they render identically.
_PALE_LUMINANCE = 0.80


def _luminance(hex_color: str) -> float:
    """Rec. 601 relative luminance, 0-1. Good enough to ask "is this pale?"."""
    h = str(hex_color or "").lstrip("#")
    if len(h) != 6:
        return 0.5
    try:
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return 0.5
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def _mix(hex_color: str, amount: float, towards: int) -> str:
    """Mix a colour ``amount`` of the way towards 255 (white) or 0 (black)."""
    h = str(hex_color or "").lstrip("#")
    if len(h) != 6:
        return TEAM_COLOR_FALLBACK
    try:
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return TEAM_COLOR_FALLBACK
    f = lambda c: int(round(c + (towards - c) * amount))
    return "#%02X%02X%02X" % (f(r), f(g), f(b))


def _lighten(hex_color: str, amount: float = 0.55) -> str:
    """Mix towards white, so a near-black club colour reads on a dark chart.
    Spurs' navy secondary (#132257) is invisible as-is."""
    return _mix(hex_color, amount, 255)


def _darken(hex_color: str, amount: float = 0.32) -> str:
    """Mix towards black, to separate two clubs that publish the *same* hex."""
    return _mix(hex_color, amount, 0)


def team_color_map(team_names, dark_background: bool = True) -> dict:
    """``{team_name: hex}`` for a Plotly ``color_discrete_map``.

    Charts coloured a club's own colour are read at a glance -- Haaland's bar in
    Man City's sky blue says "City" before the label does, where Plotly's default
    categorical palette assigns whatever colour the club happened to sort into
    and reuses it for a different club on the next chart.

    Two rules, both because of the dark chart background:

    * **A colour is claimed once.** Several clubs collide: Bournemouth and Man
      Utd publish the *same* hex (#DA291C), and Fulham and Spurs both publish a
      white primary. Assignment walks the names in sorted order -- not
      first-seen, so the same clubs get the same colours on every chart and
      every rerun -- and the loser of a collision is shifted rather than
      replaced, because a club's identity is in its hue:

      - a **pale** primary falls back to a *lightened secondary* (Spurs' navy
        becomes a periwinkle; a tint of white would still read as white), and
      - any other primary is simply **darkened** (Man Utd stays red, a shade
        deeper than Bournemouth). Jumping to the secondary here sent United to
        grey, which is worse than a near-miss on the red.
    * **An unmapped club is grey**, not a palette colour. It should look
      unmapped rather than look like somebody else -- the same reasoning as the
      matchup filter failing closed.
    """
    import config

    palette = getattr(config, "TEAM_COLORS", {}) or {}
    out, used = {}, set()
    for name in sorted({str(n) for n in team_names if n is not None and str(n) != "nan"}):
        entry = palette.get(name) or palette.get(_TEAM_COLOR_ALIASES.get(name, ""))
        if not entry:
            out[name] = TEAM_COLOR_FALLBACK
            continue
        primary = str(entry.get("primary") or "")
        chosen = primary
        if not primary:
            chosen = TEAM_COLOR_FALLBACK
        elif primary.upper() in used:
            pale = dark_background and _luminance(primary) > _PALE_LUMINANCE
            chosen = (_lighten(str(entry.get("secondary") or primary)) if pale
                      else _darken(primary))
        out[name] = chosen
        used.add(chosen.upper())
    return out
