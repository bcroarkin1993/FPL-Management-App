# scripts/common/waiver_nag.py
#
# How hard to remind about the Draft waiver deadline, and what to say.
#
# The GW16 deadline passed with claims worth making and none entered. The fix
# for the missing reminder itself is alert_state's catch-up windows; this is
# the other half: remind *more* when the claim engine recommends claims and the
# manager has not said they are in, and stay quiet once they are.
#
#   need       claims | none | unknown    from draft.week_service.run_claim_search
#   submitted  yes | unknown              the manager's "Claims entered" button
#                                         (waiver_ack); FPL's own list of pending
#                                         claims needs a login Actions cannot keep,
#                                         so "no" is never known, only "not marked"
#
# Pure: no network, no clock, no files. waiver_alerts.py does the fetching.

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

NEED_CLAIMS = "claims"
NEED_NONE = "none"
NEED_UNKNOWN = "unknown"

#: Hours before the waiver deadline, when claims are recommended and not marked entered.
DEFAULT_ESCALATION_WINDOWS = [24, 12, 6, 3, 1, 0.5]
#: The smallest gain (expected points over the window) that counts as a claim
#: worth making. The plan lists long shots with ~0 or negative gain too.
DEFAULT_MIN_CLAIM_GAIN = 0.5
#: Free agency: the smallest gain worth a Discord message.
DEFAULT_FREE_AGENT_MIN_GAIN = 1.5

WAIVER_WIRE_URL = "http://localhost:5180/draft/waivers"

_MAX_LISTED = 5


def plan_rows(search: Optional[dict]) -> List[Dict[str, Any]]:
    """The claim plan as plain dicts (run_claim_search freezes them as tuples)."""
    return [dict(p) for p in ((search or {}).get("plan") or ())]


def assess_need(search: Optional[dict], min_gain: float = DEFAULT_MIN_CLAIM_GAIN
                ) -> Tuple[str, List[Dict[str, Any]], str]:
    """(need, worthwhile claims, reason) from a run_claim_search result.

    A search that did not run is `unknown`, never `none`: "could not check" is
    not an all-clear (CLAUDE.md). A search that ran and found nothing above
    `min_gain` is `none`.
    """
    if not search or "plan" not in search:
        reason = (search or {}).get("reason") or "The claim search could not run."
        return NEED_UNKNOWN, [], reason
    worth = [p for p in plan_rows(search) if float(p.get("Gain") or 0.0) >= min_gain]
    return (NEED_CLAIMS if worth else NEED_NONE), worth, ""


def windows_for(need: str, acked: bool, base_windows: Sequence[float],
                escalation_windows: Sequence[float] = DEFAULT_ESCALATION_WINDOWS
                ) -> List[float]:
    """Reminder windows (hours before the waiver deadline) for this situation.

    Marked entered: nothing more to say. Claims recommended: the escalation
    schedule. Nothing worth claiming, or the search could not run: the
    ordinary schedule (the message says which).
    """
    if acked:
        return []
    if need == NEED_CLAIMS:
        return list(escalation_windows)
    return list(base_windows)


def candidate_windows(base_windows: Sequence[float],
                      escalation_windows: Sequence[float]) -> List[float]:
    """Every window any situation could use: if none of these is due, the
    claim search need not run at all."""
    return sorted({float(w) for w in list(base_windows) + list(escalation_windows)},
                  reverse=True)


def _gain(v) -> str:
    v = float(v or 0.0)
    return ("+" if v >= 0 else "") + f"{v:.1f}"


def _claim_line(i: int, p: Dict[str, Any]) -> str:
    kind = f", {p['Type']}" if p.get("Type") else ""
    return f"{i}. **{p.get('Add')}** for {p.get('Drop')} ({_gain(p.get('Gain'))} pts{kind})"


def waiver_message(*, mention: str, gw: int, when: str, deadline_text: str, need: str,
                   claims: Sequence[Dict[str, Any]], reason: str = "",
                   extra: str = "") -> str:
    """The Discord text for a waiver reminder."""
    # Led by the closing time, not the number: the round before GW N runs
    # while GW N-1 is "current", so "GW N waivers" reads as the wrong week.
    head = (f"{mention}\U0001f514 **Draft waivers close in {when}** ({deadline_text}), "
            f"the round before GW {gw}.")
    if need == NEED_CLAIMS:
        n = len(claims)
        lines = [head,
                 f"The claim search recommends **{n} claim{'s' if n != 1 else ''}**, "
                 f"and they are not marked entered:"]
        lines += [_claim_line(i, p) for i, p in enumerate(claims[:_MAX_LISTED], 1)]
        if n > _MAX_LISTED:
            lines.append(f"…and {n - _MAX_LISTED} more on the Waiver Wire.")
        lines.append(f"Entered them? Press **Claims entered ✓** on the Waiver Wire "
                     f"({WAIVER_WIRE_URL}) and these reminders stop.")
    elif need == NEED_NONE:
        lines = [head, "The claim search found no claim worth making, so this is "
                       "just the deadline."]
    else:
        lines = [head,
                 f"⚠️ The claim search could not run ({reason}), so it is "
                 f"unknown whether a claim is worth making. Check the Waiver Wire "
                 f"({WAIVER_WIRE_URL}) yourself."]
    if extra:
        lines.append(extra)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Free agency: after waivers process, until the gameweek deadline
# ---------------------------------------------------------------------------

def _pair(p: Dict[str, Any]) -> str:
    return f"{p.get('Add')}|{p.get('Drop')}"


def free_agent_decision(plan: Sequence[Dict[str, Any]], previous: Iterable[str],
                        min_gain: float = DEFAULT_FREE_AGENT_MIN_GAIN
                        ) -> Tuple[bool, List[Dict[str, Any]], List[str], List[str]]:
    """(send, qualifying moves, new adds, signature).

    Alert once when a pickup clears `min_gain`, then again only when a player
    *not previously alerted* joins the qualifying set -- news, a leaked XI, an
    injury to one of yours. An unchanged set, or one that only shrank, is
    silent. The signature is every add/drop pair alerted so far this gameweek,
    so a player who drops out and comes back is not news twice.

    Keyed on the display names the plan carries: the plan is one pipeline's
    output on consecutive runs, not a cross-source join.
    """
    seen = set(previous or ())
    seen_adds = {s.split("|", 1)[0] for s in seen}
    qualifying = [p for p in plan if float(p.get("Gain") or 0.0) >= min_gain]
    new_adds = [p.get("Add") for p in qualifying if p.get("Add") not in seen_adds]
    signature = sorted(seen | {_pair(p) for p in qualifying})
    return bool(new_adds), qualifying, new_adds, signature


def free_agent_message(*, mention: str, gw: int, when: str, deadline_text: str,
                       moves: Sequence[Dict[str, Any]], new_adds: Sequence[str],
                       first: bool, extra: str = "") -> str:
    head = (f"{mention}\U0001f6d2 **Free agency is open for GW {gw}**: signings close "
            f"in {when} ({deadline_text}).")
    intro = ("Worth signing now:" if first else
             "New since the last alert (news or a lineup change moved them):")
    lines = [head, intro]
    for i, p in enumerate(moves[:_MAX_LISTED], 1):
        tag = " \U0001f195" if (not first and p.get("Add") in new_adds) else ""
        lines.append(_claim_line(i, p) + tag)
    lines.append(f"Free agency is first come, first served: sign on the Waiver Wire "
                 f"({WAIVER_WIRE_URL}) or the FPL Draft site.")
    if extra:
        lines.append(extra)
    return "\n".join(lines)
