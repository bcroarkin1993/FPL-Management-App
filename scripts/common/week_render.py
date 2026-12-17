"""Rendering for a week checklist, shared by both formats.

Everything here reads only :class:`week_check.WeekItem`, so it is
format-agnostic by construction -- which is the point. The Draft strip and the
Classic strip are the same card, the same alert rows, the same navigation
buttons and the same per-row detail card; a second copy of them would drift
exactly as the two blends, the two lineup parsers and the two claim pipelines
in this codebase have.

What is *not* shared is what each format puts around them. Classic has a
confirm-XI button (it cannot see a pre-deadline lineup) and a connect-account
button; Draft has a check-for-claims button and neither of the others. Those
arrive as `leading` / `trailing` entries rather than being special-cased here,
so this module needs no knowledge of either format.

The view object is duck-typed deliberately: it needs `items` and `flagged`,
and nothing else. Both formats' view dataclasses satisfy that without
inheriting from anything.
"""


import pandas as pd


from scripts.common.text_helpers import (format_deadline_stamp,
                                         format_time_until)


#: What each row is called in the strip. Deliberately shorter than the row's
#: own verdict: the bar is scanned, the rows are read. Covers both formats --
#: the keys do not collide, and a key with no entry falls back to its title.
PILL_TEXT = {
    # shared
    "deadline": "Deadline",
    "opponent": "This week",
    "squad": "Squad",
    "availability": "Fitness",
    "fixtures": "Fixtures",
    "lineup": "Your XI",
    # classic
    "transfers": "Transfers",
    "chips": "Chips",
    "prices": "Prices",
    # draft
    "waivers": "Waivers",
    "claim": "Waiver claim",
    "trades": "Trades",
}

#: Classic's squad row means something different from Draft's -- there it is a
#: staleness disclosure, here a fact -- so the Classic page overrides it.
PILL_TEXT_CLASSIC = dict(PILL_TEXT, squad="Squad not current")


def deadline_stamp(items) -> str:
    """"GW11 · Fri Nov 21, 6:00 AM ET · in 3 days", off the deadline row.

    A bare timestamp does not say which deadline it is: two gameweeks a week
    apart render identically without the date, which is the failure
    `format_deadline_stamp` exists for.
    """
    row = next((i for i in items if i.key == "deadline"), None)
    when = (row.evidence or {}).get("deadline") if row else None
    if not when:
        return ""
    try:
        moment = pd.Timestamp(when).to_pydatetime()
    except (ValueError, TypeError):
        return ""
    return "GW%s &middot; %s &middot; %s" % (
        (row.evidence or {}).get("gameweek", ""),
        format_deadline_stamp(moment), format_time_until(moment))


