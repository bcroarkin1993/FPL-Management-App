"""The decision ledger on this season's real picks.

The ledger's "yours" is rebuilt from picks with this app's auto-sub and
armband rules. Against live data it must equal what FPL recorded every week;
if FPL changes a rule (or our copy drifts) this is where it shows.
"""

import pytest

import config
from scripts.common.data_validation import check_decision_ledger
from scripts.fpl import decisions_service
from tests.live.conftest import skip_if_unreachable


@pytest.fixture(scope="module")
def ledgers():
    if not (config.FPL_CLASSIC_TEAM_ID or config.FPL_DRAFT_TEAM_ID):
        pytest.skip("No team configured")
    return skip_if_unreachable(
        lambda: decisions_service.decisions(config.FPL_CLASSIC_TEAM_ID,
                                            config.FPL_DRAFT_TEAM_ID,
                                            config.FPL_DRAFT_LEAGUE_ID),
        "FPL API")


@pytest.mark.parametrize("fmt", ["classic", "draft"])
def test_ledger_is_plausible_and_matches_fpl(ledgers, fmt):
    led = ledgers.get(fmt)
    if not led:
        pytest.skip("%s not configured" % fmt)
    assert led["available"], led.get("reason")
    assert led["weeks"], "a configured team with finished gameweeks scored none"
    issues = check_decision_ledger(led["weeks"])
    assert not issues, "\n".join(i.message for i in issues)
    # Every finished week is either scored or named as skipped.
    assert led["skipped"] == [] or set(led["skipped"]).isdisjoint(w["gw"] for w in led["weeks"])


def test_live_trade_ideas_are_plausible():
    """The Draft trade search on the real league yields submittable trades."""
    import config
    from scripts.common.data_validation import check_trade_ideas
    from scripts.common.fpl_draft_api import (get_draft_transaction_window,
                                              get_league_element_states)
    from scripts.draft import week_service
    lg, me, gw = config.FPL_DRAFT_LEAGUE_ID, config.FPL_DRAFT_TEAM_ID, config.CURRENT_GAMEWEEK
    if not lg or not me:
        pytest.skip("No Draft league configured")
    try:
        window = get_draft_transaction_window(lg)
        states = get_league_element_states(lg)
    except Exception as exc:
        skip_if_unreachable(exc)
        raise
    ideas = week_service._trade_ideas(lg, me, gw, window, states)
    assert check_trade_ideas(ideas) == []
