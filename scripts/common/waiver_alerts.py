# scripts/common/waiver_alerts.py  (GitHub Actions-friendly; no config.py imports including from utils.py)
#
# Supports both Draft and Classic FPL alerts:
#   - Draft waivers escalate while claims are recommended and not marked
#     entered, and stop once they are (waiver_nag, waiver_ack)
#   - Draft free agency: a pickup worth making, then only new ones
#   - Draft: FPL's published events[].waivers_time, else 25.5h before kickoff
#   - Draft trades: events[].trades_time under approval, else the waiver deadline
#   - Classic: FPL's published deadline_time, else 1.5h before kickoff
#   - Reminders catch up: see scripts/common/alert_state.py
# Also supports data source alerts:
#   - Rotowire: notifies when GW rankings article is published
#   - FFP: notifies when Fantasy Football Pundit updates for current GW

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import requests

from scripts.common import alert_state, waiver_ack, waiver_nag
from scripts.common.alert_config import last_alert_gw, load_settings, update_alert_state

TZ = ZoneInfo("America/New_York")

# Fallback offsets (hours before kickoff), used only when FPL's own timestamps
# cannot be read. The Draft bootstrap publishes `waivers_time` and `trades_time`
# on every event, and those are preferred — see published_deadlines(). Measured
# 2026-09-24: for all 38 events waivers_time == deadline - 24h and
# trades_time == deadline - 48h, which is 25.5h and 49.5h before the earliest
# kickoff, so these constants are currently exactly right. They are kept because
# `settings.transactions.waivers_before_deadline_hours_event` exists to shorten a
# specific gameweek's window, and arithmetic cannot see that.
DRAFT_OFFSET_HOURS = 25.5
CLASSIC_OFFSET_HOURS = 1.5

DRAFT_BOOTSTRAP_URL = "https://draft.premierleague.com/api/bootstrap-static"

# Where accepted trades need approval, trade offers close a full day before the
# waiver deadline to leave room for the approval window.
TRADE_APPROVAL_LEAD_HOURS = 24.0

# `league.trades` codes whose meaning is confirmed. Deliberately a local copy of the
# table in fpl_draft_api.py: that module imports Streamlit and this one must stay
# importable from GitHub Actions. Only administrator approval has ever been verified
# against a real league — see "Draft Transaction Rules" in CLAUDE.md.
TRADE_SETTING_ADMIN_APPROVAL = "a"
TRADE_SETTINGS_REQUIRING_APPROVAL = frozenset({TRADE_SETTING_ADMIN_APPROVAL})
TRADE_SETTINGS_DISABLED = frozenset()   # the "no trades" code has not been observed
#: Every code whose meaning is established. Anything outside this is as good as
#: unread — it must not fall through to the "no approval needed" branch and buy
#: itself a later deadline on a code we cannot interpret.
KNOWN_TRADE_SETTINGS = TRADE_SETTINGS_REQUIRING_APPROVAL | TRADE_SETTINGS_DISABLED


def _draft_events():
    """Every gameweek from the Draft bootstrap, or [] if it cannot be read.

    `events` is `{"current": ..., "next": ..., "data": [...]}` — the list lives
    under `data`, and reading the container as a list is the shape error this
    would otherwise fail on silently.
    """
    try:
        r = requests.get(DRAFT_BOOTSTRAP_URL, timeout=20)
        r.raise_for_status()
        events = r.json().get("events")
    except (requests.RequestException, ValueError, AttributeError) as e:
        print(f"[waiver_alerts] Could not read Draft bootstrap events ({e})")
        return []
    if isinstance(events, dict):
        events = events.get("data")
    return events if isinstance(events, list) else []


def _iso_to_et(value):
    """ISO-8601 UTC string to an ET datetime, or None."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(TZ)
    except (TypeError, ValueError):
        return None


def published_deadlines(gw, events=None):
    """FPL's own deadlines for a gameweek: `{deadline, waivers, trades}` in ET.

    The Draft bootstrap states all three outright, so the app does not have to
    infer them from kickoff times. That matters because the offsets are not a
    constant of the game: `settings.transactions.waivers_before_deadline_hours_event`
    shortens the waiver window for specific gameweeks — the article's "less when
    gameweeks are close together" — and no amount of arithmetic over the fixture
    list can see that.

    `trades_time` is published for every league regardless of its trade setting,
    and is the *approval-required* deadline (a full day before waivers). Which of
    the two applies to a given league is `trade_deadline_for()`'s decision.

    Returns None when the gameweek is absent or the bootstrap is unreachable —
    the caller then falls back to the kickoff offsets, and says so.
    """
    if gw is None:
        return None
    for event in (events if events is not None else _draft_events()):
        if not isinstance(event, dict):
            continue
        try:
            if int(event.get("id")) != int(gw):
                continue
        except (TypeError, ValueError):
            continue
        waivers = _iso_to_et(event.get("waivers_time"))
        if waivers is None:
            return None
        return {
            "deadline": _iso_to_et(event.get("deadline_time")),
            "waivers": waivers,
            "trades": _iso_to_et(event.get("trades_time")),
        }
    return None


def waiver_deadline_for(gw, kickoff_et, events=None):
    """(deadline_et, source) for the Draft waiver round. source is 'published'|'offset'.

    The source is returned rather than logged internally because a fallback that
    looks identical to the real thing is exactly how the hardcoded 25.5h went
    unquestioned for a season.
    """
    pub = published_deadlines(gw, events=events)
    if pub and pub.get("waivers"):
        return pub["waivers"], "published"
    if kickoff_et is None:
        return None, "unavailable"
    return kickoff_et - timedelta(hours=DRAFT_OFFSET_HOURS), "offset"


def resolve_trade_deadline(gw, kickoff_et, trades_code, now_et):
    """(gw, deadline, approval_assumed) for the next *reachable* trade deadline.

    Returns `(gw, None, False)` where trading is disabled.

    **Why this needs a look-ahead when the waiver alert does not.** main() resolves
    one gameweek — the current one until its last match finishes — and derives every
    deadline from that gameweek's earliest kickoff. Under approval, trades close
    49.5h before kickoff, and for a *midweek* gameweek all three alert windows
    (73.5h, 55.5h and 50.5h before kickoff) fall while the previous gameweek is still
    being played. So `gw` is still N, `kickoff_et` is GW N's kickoff in the past,
    every window reads as elapsed, and the alert silently never fires. Worked
    through for a Tuesday 15:00 kickoff: the windows land Sat 13:30, Sun 07:30 and
    Sun 12:30, with GW N running until Sunday evening.

    The Draft waiver alert survives the same arithmetic only by luck — its 25.5h
    deadline leaves the 6h and 1h windows after the rollover. The extra day of lead
    a trade deadline carries pushes all of its windows into the dead zone. 7 of 38
    gameweeks are midweek, so this is a seventh of the season, not an edge case.
    """
    events = _draft_events()
    deadline, assumed = trade_deadline_for(kickoff_et, trades_code, gw=gw, events=events)
    if deadline is None or deadline > now_et:
        return gw, deadline, assumed

    # This gameweek's trade window has already shut. The one that matters now is the
    # next gameweek's, which is what a manager would actually be planning for.
    # With published timestamps this is a lookup; only without them does it cost a
    # fixture fetch.
    next_kickoff = None
    if not published_deadlines(gw + 1, events=events):
        try:
            next_kickoff = _earliest_kickoff_et(gw + 1)
        except RuntimeError as e:
            print(f"[waiver_alerts:Trade] No fixtures for GW {gw + 1} ({e})")
            return gw, deadline, assumed

    next_deadline, next_assumed = trade_deadline_for(
        next_kickoff, trades_code, gw=gw + 1, events=events
    )
    if next_deadline is not None and next_deadline > now_et:
        print(f"[waiver_alerts:Trade] GW {gw} trade window has shut; "
              f"targeting GW {gw + 1}")
        return gw + 1, next_deadline, next_assumed
    return gw, deadline, assumed


def _resolve_draft_league_id():
    """Draft league id for the notifier: locked in-app setting first, then the env.

    The same precedence config.py applies, reimplemented here because this module is
    deliberately config-free for GitHub Actions. league_config is Streamlit-free and
    is already this module's transitive dependency via alert_config.

    Reading the env alone meant a user who configured their league on the League
    Setup page rather than in .env got "your league's trade setting could not be
    read" on every locally-run alert, with the setting sitting readable on disk.
    """
    try:
        from scripts.common.league_config import load_settings as load_league_settings
        draft = load_league_settings().get("draft", {})
        if draft.get("locked") and draft.get("league_id"):
            return str(draft["league_id"])
    except Exception as e:
        print(f"[waiver_alerts] Could not read local league settings ({e})")
    return os.getenv("FPL_DRAFT_LEAGUE_ID")


def _fetch_league_trades_setting(league_id):
    """Read `league.trades` for a Draft league, or None if it cannot be read.

    A plain requests call rather than fpl_draft_api.get_draft_transaction_window(),
    which is Streamlit-cached and would drag Streamlit into the Actions runtime.
    """
    if not league_id:
        return None
    try:
        r = requests.get(
            f"https://draft.premierleague.com/api/league/{league_id}/details",
            timeout=20,
        )
        r.raise_for_status()
        return (r.json().get("league") or {}).get("trades")
    except (requests.RequestException, ValueError, AttributeError) as e:
        print(f"[waiver_alerts] Could not read league trade setting ({e})")
        return None


def trade_deadline_for(kickoff_et, trades_code, gw=None, events=None):
    """(deadline, approval_assumed) for trade offers, or (None, _) if trades are off.

    Which of FPL's two published times applies is a property of the *league*:
    under approval, offers shut at `trades_time`; otherwise they shut with waivers
    at `waivers_time`. FPL publishes both for every gameweek, so pass `gw` and
    neither is computed. Without `gw` — or with the bootstrap unreachable — it
    falls back to the kickoff offsets, which give the same answer for every
    gameweek of this season.

    Returns `approval_assumed=True` when the league's setting could not be read and
    the earlier deadline was used anyway. That is the safe direction — an alert a day
    early is a mild annoyance, an alert after the window has shut is the failure this
    exists to prevent — but the message has to say it was an assumption rather than
    state a deadline this league never confirmed.
    """
    if trades_code in TRADE_SETTINGS_DISABLED:
        return None, False

    pub = published_deadlines(gw, events=events)
    if pub and pub.get("waivers"):
        waiver_deadline = pub["waivers"]
        approval_deadline = pub.get("trades") or (
            waiver_deadline - timedelta(hours=TRADE_APPROVAL_LEAD_HOURS)
        )
    elif kickoff_et is not None:
        waiver_deadline = kickoff_et - timedelta(hours=DRAFT_OFFSET_HOURS)
        approval_deadline = waiver_deadline - timedelta(hours=TRADE_APPROVAL_LEAD_HOURS)
    else:
        return None, False

    if trades_code in TRADE_SETTINGS_REQUIRING_APPROVAL:
        return approval_deadline, False
    if trades_code not in KNOWN_TRADE_SETTINGS:
        # Unread, or read but unrecognised — both are "we do not know this league".
        return approval_deadline, True
    # A recognised code that does not require approval: trades close with waivers.
    return waiver_deadline, False


def _get_current_gameweek():
    """Fetch current/next GW from the official Draft endpoint. Returns None if season has ended
    or the endpoint is unavailable/unparseable (e.g. during off-season maintenance windows)."""
    try:
        r = requests.get("https://draft.premierleague.com/api/game", timeout=20)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        print(f"[waiver_alerts] Could not fetch/parse current gameweek ({e}) — treating as off-season, skipping")
        return None
    gw = data["next_event"] if data.get("current_event_finished") else data["current_event"]
    return int(gw) if gw is not None else None


def _fixtures_for_event(gw: int):
    """Canonical fixtures endpoint; query by GW via params to avoid caching issues."""
    try:
        r = requests.get("https://fantasy.premierleague.com/api/fixtures/", params={"event": int(gw)}, timeout=20)
        r.raise_for_status()
        js = r.json()
    except (requests.RequestException, ValueError) as e:
        print(f"[waiver_alerts] Could not fetch/parse fixtures for GW {gw} ({e})")
        return []
    return js if isinstance(js, list) else []


def _earliest_kickoff_et(gw: int) -> datetime:
    """Earliest kickoff for a GW in ET."""
    times = []
    for fx in _fixtures_for_event(gw):
        k = fx.get("kickoff_time")
        if not k:
            continue
        dt_utc = datetime.fromisoformat(k.replace("Z", "+00:00"))
        times.append(dt_utc.astimezone(TZ))
    if not times:
        raise RuntimeError(f"No kickoff times found for GW {gw}")
    return min(times)


def get_next_transaction_deadline(offset_hours: float = 25.5, gw: int = None):
    """Returns (deadline_et, kickoff_et, gw) for the Draft waiver round.

    Prefers FPL's published `waivers_time` for the gameweek and falls back to
    `earliest kickoff - offset_hours`. The signature is unchanged because the
    Streamlit banner and fixture_helpers both call it positionally; `offset_hours`
    is now the fallback rather than the rule.
    """
    if gw is None:
        gw = _get_current_gameweek()
    kickoff_et = _earliest_kickoff_et(gw)
    pub = published_deadlines(gw)
    if pub and pub.get("waivers"):
        return pub["waivers"], kickoff_et, gw
    return kickoff_et - timedelta(hours=float(offset_hours)), kickoff_et, gw


_ALERT_STYLE = {
    "Draft": ("\U0001f514", "Draft transactions"),
    "Trade": ("\U0001f500", "Draft trade offers"),
    "Classic": ("\u23f0", "Classic transfers"),
}


def _post(webhook: str, content: str) -> bool:
    """Send to Discord; True only if Discord accepted it.

    A failed post must not be recorded as sent -- the next run retries it
    rather than treating an undelivered reminder as delivered."""
    try:
        r = requests.post(webhook, json={"content": content}, timeout=10)
    except requests.RequestException as e:
        print(f"[waiver_alerts] Discord post failed ({e})")
        return False
    status = getattr(r, "status_code", 204)
    if isinstance(status, int) and status >= 400:
        print(f"[waiver_alerts] Discord rejected the post (HTTP {status})")
        return False
    return True


def _check_and_send_alert(
    webhook: str,
    mention: str,
    deadline_et: datetime,
    gw: int,
    alert_type: str,
    now_et: datetime,
    alert_windows: list = None,
    note: str = "",
    state: dict = None,
    gap_hours: float = None,
    windows_to_mark: list = None,
    build_message=None,
) -> bool:
    """Send the reminder that is due for this deadline, if any.

    A window is due once the deadline is no further away than it and it has not
    been sent yet (`alert_state.due_window`). The old rule -- fire only within
    +-30 min of a window -- assumed a run every 15 minutes, and GitHub's runs
    3-8 hours apart missed the GW16 waiver deadline entirely. Now a late run
    still sends, quoting the time really left.

    `state` is the `.alert_state.json` dict; it is updated in place and the
    caller saves it. Without one, nothing is remembered between calls.

    `build_message(when, deadline_text)` replaces the standard text (the Draft
    waiver reminder lists the recommended claims). `windows_to_mark` defaults
    to `alert_windows`.

    Returns True if a reminder was sent.
    """
    if alert_windows is None:
        alert_windows = [24, 6, 1]
    if state is None:
        state = alert_state.empty_state()

    hours_left = (deadline_et - now_et).total_seconds() / 3600
    print(f"[waiver_alerts:{alert_type}] GW {gw} deadline: {deadline_et.strftime('%Y-%m-%d %H:%M %Z')}")
    print(f"[waiver_alerts:{alert_type}] Hours until deadline: {hours_left:.2f}")

    if hours_left < 0:
        print(f"[waiver_alerts:{alert_type}] Deadline has passed, skipping")
        return False

    sent = alert_state.sent_windows(state, alert_type, gw)
    window = alert_state.due_window(alert_windows, hours_left, sent)
    print(f"[waiver_alerts:{alert_type}] Windows {sorted(alert_windows, reverse=True)}, "
          f"already sent {sent}, due now: {window}")
    if window is None:
        return False

    ts = deadline_et.strftime("%a %b %d \u2022 %I:%M %p %Z")
    when = alert_state.describe_hours(hours_left)
    beat = alert_state.heartbeat_note(gap_hours, hours_left)
    if build_message is not None:
        msg = build_message(when, ts, beat)
    else:
        emoji, desc = _ALERT_STYLE.get(alert_type, _ALERT_STYLE["Classic"])
        msg = (f"{mention}{emoji} FPL **{alert_type}** deadline: {desc} for **GW {gw}** "
               f"are due in **{when}** (deadline **{ts}**).")
        if note:
            msg += f" {note}"
        if beat:
            msg += f"\n{beat}"

    if not _post(webhook, msg):
        return False
    alert_state.mark_sent(state, alert_type, gw,
                          alert_windows if windows_to_mark is None else windows_to_mark,
                          hours_left)
    print(f"[waiver_alerts:{alert_type}] Sent the {window:g}h reminder")
    return True


def _next_open_deadline(gw, deadline_for, now_et):
    """(gw, deadline) for the first of `gw`, `gw + 1` whose deadline is still ahead.

    The notifier's gameweek is the current one until its last match finishes,
    but the next gameweek's waivers close ~25h before its first kickoff -- for a
    midweek gameweek, while this one is still being played. Without looking one
    ahead every reminder for that deadline is computed against a deadline that
    has already passed. `deadline_for(g)` returns a datetime or None.
    """
    first = None
    for g in (gw, gw + 1):
        try:
            deadline = deadline_for(g)
        except RuntimeError as e:
            print(f"[waiver_alerts] No deadline for GW {g} ({e})")
            deadline = None
        if deadline is None:
            continue
        if first is None:
            first = (g, deadline)
        if deadline > now_et:
            return g, deadline
    return first if first else (gw, None)


def classic_deadline_for(gw, kickoff_et=None, events=None):
    """Classic transfer deadline: FPL's published `deadline_time`, else kickoff - 1.5h.

    Draft and Classic publish the same `deadline_time` (checked for GW16-19,
    2026-12-18), so the Draft bootstrap already read for waivers serves both."""
    pub = published_deadlines(gw, events=events)
    if pub and pub.get("deadline"):
        return pub["deadline"]
    if kickoff_et is None:
        kickoff_et = _earliest_kickoff_et(gw)
    return kickoff_et - timedelta(hours=CLASSIC_OFFSET_HOURS)


def _now_et() -> datetime:
    """Now in ET; `FPL_ALERTS_NOW` (ISO-8601) pins it for a dry run."""
    pinned = os.getenv("FPL_ALERTS_NOW")
    if pinned:
        return datetime.fromisoformat(pinned.replace("Z", "+00:00")).astimezone(TZ)
    return datetime.now(TZ)


def _check_data_source_alerts(webhook: str, mention: str, gw: int, settings: dict, kickoff_et: datetime) -> int:
    """
    Check if Rotowire/FFP data is available for the current GW and send alerts.

    Only sends alerts before the GW has started (before earliest kickoff).
    Each source is alerted at most once per GW via persistent state.

    Returns the number of alerts sent.
    """
    from scripts.common.data_source_checks import (
        is_rotowire_available_for_gw,
        is_ffp_available_for_gw,
    )

    now_et = datetime.now(TZ)

    # Never send data source alerts after the GW has started
    if now_et >= kickoff_et:
        print(f"[waiver_alerts:DataSource] GW {gw} has already started, skipping data source alerts")
        return 0

    ds_settings = settings.get("data_source_alerts", {})
    # Re-read state from disk to avoid stale in-memory values
    from scripts.common.alert_config import load_settings as _reload
    state = _reload().get("alert_state", {})
    alerts_sent = 0

    # Rotowire check
    if ds_settings.get("rotowire", {}).get("enabled", False):
        last_gw = last_alert_gw(state, "rotowire")
        if last_gw < gw:
            print(f"[waiver_alerts:Rotowire] Checking for GW {gw} data (last alert: GW {last_gw})")
            if is_rotowire_available_for_gw(gw):
                msg = f"{mention}\U0001f4ca **Rotowire** GW {gw} player rankings are now available!"
                requests.post(webhook, json={"content": msg}, timeout=10)
                update_alert_state("rotowire", gw)
                print(f"[waiver_alerts:Rotowire] Sent GW {gw} data alert")
                alerts_sent += 1
            else:
                print(f"[waiver_alerts:Rotowire] GW {gw} data not yet available")
        else:
            print(f"[waiver_alerts:Rotowire] Already alerted for GW {gw}")

    # FFP check
    if ds_settings.get("ffp", {}).get("enabled", False):
        last_gw = last_alert_gw(state, "ffp")
        if last_gw < gw:
            print(f"[waiver_alerts:FFP] Checking for GW {gw} data (last alert: GW {last_gw})")
            if is_ffp_available_for_gw(gw):
                msg = f"{mention}\U0001f4ca **Fantasy Football Pundit** GW {gw} projections are now available!"
                requests.post(webhook, json={"content": msg}, timeout=10)
                update_alert_state("ffp", gw)
                print(f"[waiver_alerts:FFP] Sent GW {gw} data alert")
                alerts_sent += 1
            else:
                print(f"[waiver_alerts:FFP] GW {gw} data not yet available")
        else:
            print(f"[waiver_alerts:FFP] Already alerted for GW {gw}")

    return alerts_sent


# ---------------------------------------------------------------------------
# Draft waiver reminders that scale with the claim engine's advice
# ---------------------------------------------------------------------------

#: How long a claim-search answer is reused between runs. The search costs
#: ~15s and a dozen scrapes; between reminder windows its answer barely moves.
#: A failure is reused for less time than a success (never cached as one).
CLAIM_SEARCH_TTL_HOURS = 3.0
CLAIM_SEARCH_FAILURE_TTL_HOURS = 1.0
#: Free agency is checked at most this often.
FREE_AGENT_CHECK_HOURS = 1.0


def _run_claim_search():
    """run_claim_search for the configured Draft team -- the same engine, inputs
    and plan as My Week. Never raises: a failure is a result with a `reason`.

    Imported lazily: it pulls in the whole projection stack, which a run with
    nothing due should not pay for."""
    try:
        import config
        from scripts.common.fpl_draft_api import get_current_gameweek
        from scripts.draft import week_service
        league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
        team_id = getattr(config, "FPL_DRAFT_TEAM_ID", None)
        if not league_id or not team_id:
            return {"checked": False, "reason": "FPL_DRAFT_LEAGUE_ID and FPL_DRAFT_TEAM_ID "
                                                "are not both set for the notifier"}
        result = week_service.run_claim_search(int(league_id), int(team_id),
                                               int(get_current_gameweek() or 1))
        # Counts and numbers only: the Actions logs of a public repo are public.
        gains = [round(float(dict(p).get("Gain") or 0.0), 1) for p in result.get("plan") or ()]
        print(f"[waiver_alerts] Claim search: pool={result.get('pool')} plan_gains={gains} "
              f"reason={result.get('reason')!r}")
        return result
    except Exception as e:   # the notifier must still send the reminder
        print(f"[waiver_alerts] Claim search failed ({e.__class__.__name__})")
        return {"checked": False, "reason": "the claim search raised an error"}


def _hours_since(stamp, now_et):
    try:
        return (now_et - datetime.fromisoformat(stamp)).total_seconds() / 3600
    except (TypeError, ValueError):
        return None


def _assessed_need(state, gw, now_et, min_gain, search_fn=None):
    """(need, claims, reason) for gameweek `gw`, reusing a recent answer.

    Cached in alert state (the Actions cache, never a commit) so that a run
    between two windows does not repeat a fifteen-second search."""
    cache = (state.get("claim_search") or {})
    age = _hours_since(cache.get("at"), now_et)
    ttl = (CLAIM_SEARCH_FAILURE_TTL_HOURS if cache.get("need") == waiver_nag.NEED_UNKNOWN
           else CLAIM_SEARCH_TTL_HOURS)
    if cache.get("gw") == gw and age is not None and 0 <= age < ttl:
        print(f"[waiver_alerts:Draft] Reusing the claim search from {age:.1f}h ago")
        return cache["need"], cache.get("claims") or [], cache.get("reason") or ""
    need, claims, reason = waiver_nag.assess_need((search_fn or _run_claim_search)(), min_gain)
    state["claim_search"] = {"gw": gw, "at": now_et.isoformat(), "need": need,
                             "claims": claims, "reason": reason}
    return need, claims, reason


def _draft_waiver_reminder(webhook, mention, gw, deadline, now_et, state, gap_hours,
                           base_windows, escalation_windows, min_gain, ack_value,
                           search_fn=None):
    """The Draft waiver reminder: escalating while claims are recommended and
    not marked entered; silent once they are. Returns True if one was sent."""
    if waiver_ack.is_acked(ack_value, gw):
        print(f"[waiver_alerts:Draft] GW {gw} claims are marked entered; no reminder")
        return False
    hours_left = (deadline - now_et).total_seconds() / 3600
    sent = alert_state.sent_windows(state, "Draft", gw)
    if alert_state.due_window(waiver_nag.candidate_windows(base_windows, escalation_windows),
                              hours_left, sent) is None:
        print(f"[waiver_alerts:Draft] GW {gw}: {hours_left:.2f}h left, nothing due "
              f"(sent {sent})")
        return False

    need, claims, reason = _assessed_need(state, gw, now_et, min_gain, search_fn)
    # Counts only: the Actions logs of a public repo are public.
    print(f"[waiver_alerts:Draft] need={need} claims={len(claims)}")
    windows = waiver_nag.windows_for(need, False, base_windows, escalation_windows)

    def build(when, ts, beat):
        return waiver_nag.waiver_message(mention=mention, gw=gw, when=when,
                                         deadline_text=ts, need=need, claims=claims,
                                         reason=reason, extra=beat)

    return _check_and_send_alert(webhook, mention, deadline, gw, "Draft", now_et, windows,
                                 state=state, gap_hours=gap_hours, build_message=build)


def next_waiver_deadline(events=None, now_et=None):
    """(gw, waivers deadline in ET) of the next Draft waiver round still open,
    from FPL's published `waivers_time`, or (None, None) if it cannot be read.

    The "Claims entered" button keys its acknowledgement on this gameweek; it is
    the gameweek the notifier's waiver reminder is about."""
    now_et = now_et or _now_et()
    best = None
    for event in (events if events is not None else _draft_events()):
        waivers = _iso_to_et((event or {}).get("waivers_time"))
        if waivers is None or waivers <= now_et:
            continue
        if best is None or waivers < best[1]:
            best = (int(event.get("id")), waivers)
    return best or (None, None)


def _next_gameweek_deadline(events, now_et):
    """(gw, deadline) of the first gameweek whose deadline is still ahead."""
    best = None
    for event in events or []:
        deadline = _iso_to_et((event or {}).get("deadline_time"))
        if deadline is None or deadline <= now_et:
            continue
        if best is None or deadline < best[1]:
            best = (int(event.get("id")), deadline)
    return best or (None, None)


def _transaction_mode():
    """'waivers' | 'free-agency' | None for the configured Draft league."""
    try:
        import config
        from scripts.common.fpl_draft_api import get_draft_transaction_window
        league_id = getattr(config, "FPL_DRAFT_LEAGUE_ID", None)
        if not league_id:
            return None
        return (get_draft_transaction_window(int(league_id)) or {}).get("mode")
    except Exception as e:
        print(f"[waiver_alerts:FreeAgent] Could not read the transaction mode "
              f"({e.__class__.__name__})")
        return None


def _free_agent_alert(webhook, mention, events, now_et, state, gap_hours, min_gain,
                      mode_fn=None, search_fn=None):
    """After waivers process, until the deadline: alert when a free agent is a
    real upgrade, then again only when a new one appears. Returns True if sent."""
    mode = (mode_fn or _transaction_mode)()
    if mode != "free-agency":
        print(f"[waiver_alerts:FreeAgent] Mode is {mode!r}; nothing to check")
        return False
    gw, deadline = _next_gameweek_deadline(events, now_et)
    if deadline is None:
        print("[waiver_alerts:FreeAgent] No deadline ahead")
        return False

    fa = state.setdefault("free_agents", {})
    if fa.get("gw") != gw:
        fa.clear()
        fa["gw"] = gw
    age = _hours_since(fa.get("checked_at"), now_et)
    if age is not None and 0 <= age < FREE_AGENT_CHECK_HOURS:
        print(f"[waiver_alerts:FreeAgent] Checked {age:.1f}h ago; next check later")
        return False
    fa["checked_at"] = now_et.isoformat()

    search = (search_fn or _run_claim_search)()
    if "plan" not in (search or {}):
        # Silence here would read as "nothing worth signing". Say so once a
        # gameweek, with the reason, rather than every hour.
        print("[waiver_alerts:FreeAgent] Claim search did not run")
        if fa.get("failure_noted"):
            return False
        reason = (search or {}).get("reason") or "the claim search could not run"
        msg = (f"{mention}\u26a0\ufe0f **Free-agent check failed for GW {gw}**: {reason} "
               f"Free agents are not being watched until this is fixed; check the Waiver "
               f"Wire ({waiver_nag.WAIVER_WIRE_URL}) yourself.")
        if _post(webhook, msg):
            fa["failure_noted"] = True
            return True
        return False
    previous = fa.get("signature") or []
    send, moves, new_adds, signature = waiver_nag.free_agent_decision(
        waiver_nag.plan_rows(search), previous, min_gain)
    print(f"[waiver_alerts:FreeAgent] GW {gw}: {len(moves)} qualifying, "
          f"{len(new_adds)} new")
    if not send:
        return False
    hours_left = (deadline - now_et).total_seconds() / 3600
    msg = waiver_nag.free_agent_message(
        mention=mention, gw=gw, when=alert_state.describe_hours(hours_left),
        deadline_text=deadline.strftime("%a %b %d \u2022 %I:%M %p %Z"),
        moves=moves, new_adds=new_adds, first=not previous,
        extra=alert_state.heartbeat_note(gap_hours, hours_left))
    if not _post(webhook, msg):
        return False
    fa["signature"] = signature
    return True


def main():
    # ---- Secrets / env (all provided via GitHub Actions) ----
    webhook = os.getenv("DISCORD_WEBHOOK_URL", "")

    if not webhook:
        print("[waiver_alerts] Missing DISCORD_WEBHOOK_URL")
        return

    # Load JSON config (with defaults for missing keys)
    settings = load_settings()

    # Resolve settings: JSON config first, env var fallback
    dl = settings.get("deadline_alerts", {})
    draft_cfg = dl.get("draft", {})
    classic_cfg = dl.get("classic", {})

    draft_enabled = draft_cfg.get("enabled", False) or os.getenv("FPL_DRAFT_ALERTS_ENABLED", "false").lower() in ("true", "1", "yes")
    draft_windows = draft_cfg.get("alert_windows", [24, 6, 1])
    escalation_windows = draft_cfg.get("escalation_windows",
                                       waiver_nag.DEFAULT_ESCALATION_WINDOWS)
    min_claim_gain = float(draft_cfg.get("min_claim_gain", waiver_nag.DEFAULT_MIN_CLAIM_GAIN))

    classic_enabled = classic_cfg.get("enabled", False) or os.getenv("FPL_CLASSIC_ALERTS_ENABLED", "false").lower() in ("true", "1", "yes")
    classic_windows = classic_cfg.get("alert_windows", [24, 6, 1])

    trade_cfg = dl.get("trade", {})
    trade_enabled = trade_cfg.get("enabled", False) or os.getenv("FPL_TRADE_ALERTS_ENABLED", "false").lower() in ("true", "1", "yes")
    trade_windows = trade_cfg.get("alert_windows", [24, 6, 1])

    fa_cfg = settings.get("free_agent_alerts", {})
    fa_enabled = fa_cfg.get("enabled", False) or os.getenv("FPL_FREE_AGENT_ALERTS_ENABLED", "false").lower() in ("true", "1", "yes")
    fa_min_gain = float(fa_cfg.get("min_gain", waiver_nag.DEFAULT_FREE_AGENT_MIN_GAIN))

    # Data source alert settings (JSON only, no env var fallback)
    ds_settings = settings.get("data_source_alerts", {})
    rotowire_enabled = ds_settings.get("rotowire", {}).get("enabled", False)
    ffp_enabled = ds_settings.get("ffp", {}).get("enabled", False)

    # Mention settings: JSON config first, env var fallback
    discord_cfg = settings.get("discord", {})
    mention_user = discord_cfg.get("mention_user_id", "") or os.getenv("DISCORD_MENTION_USER_ID", "")
    mention_role = discord_cfg.get("mention_role_id", "") or os.getenv("DISCORD_MENTION_ROLE_ID", "")
    mention = ""
    if mention_user:
        mention += f"<@{mention_user}> "
    if mention_role:
        mention += f"<@&{mention_role}> "

    any_enabled = (draft_enabled or classic_enabled or trade_enabled or fa_enabled
                   or rotowire_enabled or ffp_enabled)
    if not any_enabled:
        print("[waiver_alerts] All alerts are disabled")
        return

    # Gameweek override
    gw_env = os.getenv("FPL_CURRENT_GAMEWEEK")
    if gw_env and gw_env.isdigit():
        gw = int(gw_env)
    else:
        gw = _get_current_gameweek()
        if gw is None:
            print("[waiver_alerts] Season has ended (no active gameweek) — skipping all alerts")
            return

    try:
        kickoff_et = _earliest_kickoff_et(gw)
    except RuntimeError as e:
        print(f"[waiver_alerts] {e} — no fixtures scheduled yet, skipping all alerts")
        return
    now_et = _now_et()
    state = alert_state.load_state()
    gap_hours = alert_state.record_run(state, now_et)

    print(f"[waiver_alerts] GW={gw}")
    print(f"[waiver_alerts] Now: {now_et.strftime('%Y-%m-%d %H:%M %Z')}")
    print(f"[waiver_alerts] Previous run: "
          f"{'unknown' if gap_hours is None else f'{gap_hours:.2f}h ago'}")
    print(f"[waiver_alerts] Kickoff: {kickoff_et.strftime('%Y-%m-%d %H:%M %Z')}")
    print(f"[waiver_alerts] Draft alerts: {'enabled' if draft_enabled else 'disabled'} (windows={draft_windows})")
    print(f"[waiver_alerts] Classic alerts: {'enabled' if classic_enabled else 'disabled'} (windows={classic_windows})")
    print(f"[waiver_alerts] Trade alerts: {'enabled' if trade_enabled else 'disabled'} (windows={trade_windows})")
    print(f"[waiver_alerts] Free-agent alerts: {'enabled' if fa_enabled else 'disabled'} (min gain {fa_min_gain})")
    print(f"[waiver_alerts] Rotowire data alerts: {'enabled' if rotowire_enabled else 'disabled'}")
    print(f"[waiver_alerts] FFP data alerts: {'enabled' if ffp_enabled else 'disabled'}")

    alerts_sent = 0
    events = _draft_events() if (draft_enabled or classic_enabled or fa_enabled) else []

    def _kickoff(g):
        return kickoff_et if g == gw else _earliest_kickoff_et(g)

    # Draft waivers -- FPL's published waivers_time, else the kickoff offset.
    if draft_enabled:
        def _draft_deadline(g):
            if not published_deadlines(g, events=events):
                deadline, source = waiver_deadline_for(g, _kickoff(g), events=events)
            else:
                deadline, source = waiver_deadline_for(g, None, events=events)
            print(f"[waiver_alerts:Draft] GW {g} deadline source: {source}")
            return deadline
        draft_gw, draft_deadline = _next_open_deadline(gw, _draft_deadline, now_et)
        # More reminders while the claim engine recommends claims that are not
        # marked entered (waiver_nag); none once they are (WAIVER_ACK).
        if draft_deadline is not None and _draft_waiver_reminder(
            webhook, mention, draft_gw, draft_deadline, now_et, state, gap_hours,
            draft_windows, escalation_windows, min_claim_gain, os.getenv("WAIVER_ACK"),
        ):
            alerts_sent += 1

    # Classic transfers -- FPL's published deadline_time, else kickoff - 1.5h.
    if classic_enabled:
        classic_gw, classic_deadline = _next_open_deadline(
            gw, lambda g: classic_deadline_for(
                g, kickoff_et=None if published_deadlines(g, events=events) else _kickoff(g),
                events=events),
            now_et)
        if classic_deadline is not None and _check_and_send_alert(
            webhook, mention, classic_deadline, classic_gw, "Classic", now_et,
            classic_windows, state=state, gap_hours=gap_hours,
        ):
            alerts_sent += 1

    # Check the Draft trade deadline. Distinct from the Draft waiver deadline: where
    # the league requires approval, trade offers shut a full day earlier.
    if trade_enabled:
        trades_code = _fetch_league_trades_setting(_resolve_draft_league_id())
        trade_gw, trade_deadline, approval_assumed = resolve_trade_deadline(
            gw, kickoff_et, trades_code, now_et
        )
        if trade_deadline is None:
            print("[waiver_alerts:Trade] League has trading disabled, skipping")
        else:
            print(f"[waiver_alerts:Trade] league.trades={trades_code!r} "
                  f"approval_assumed={approval_assumed} target_gw={trade_gw}")
            note = (
                "_(Your league's trade setting could not be read, so this assumes "
                "approval is required — the earlier of the two possible deadlines.)_"
                if approval_assumed else ""
            )
            if _check_and_send_alert(webhook, mention, trade_deadline, trade_gw,
                                     "Trade", now_et, trade_windows, note=note,
                                     state=state, gap_hours=gap_hours):
                alerts_sent += 1

    # Free agency, between waivers processing and the deadline.
    if fa_enabled and _free_agent_alert(webhook, mention, events, now_et, state,
                                        gap_hours, fa_min_gain):
        alerts_sent += 1

    try:
        alert_state.save_state(state)
    except OSError as e:
        # Unsaved state means a reminder may repeat next run -- never that one is lost.
        print(f"[waiver_alerts] Could not save alert state ({e})")

    # Check data source alerts
    if rotowire_enabled or ffp_enabled:
        alerts_sent += _check_data_source_alerts(webhook, mention, gw, settings, kickoff_et)

    if alerts_sent == 0:
        print("[waiver_alerts] No alerts sent this run")
    else:
        print(f"[waiver_alerts] Sent {alerts_sent} alert(s)")


if __name__ == "__main__":
    main()
