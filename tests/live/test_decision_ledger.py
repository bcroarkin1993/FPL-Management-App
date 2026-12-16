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


def test_live_trade_analyzer_proposals_are_plausible():
    """The Trade Analyzer's XI-ranked proposals on the real league are
    submittable, best first, and never weaken the other side."""
    import config
    from scripts.common.data_validation import check_trade_ideas
    from scripts.common.fpl_draft_api import get_league_element_states
    from scripts.draft import trade_service
    lg, me, gw = config.FPL_DRAFT_LEAGUE_ID, config.FPL_DRAFT_TEAM_ID, config.CURRENT_GAMEWEEK
    if not lg or not me:
        pytest.skip("No Draft league configured")
    try:
        states = get_league_element_states(lg)
    except Exception as exc:
        skip_if_unreachable(exc)
        raise
    out = trade_service.xi_proposals(lg, int(me), gw, states, ["1-for-1", "2-for-2"])
    assert out["status"] == "ok", out.get("reason")
    props = out["proposals"]
    assert check_trade_ideas(props) == []
    gains = [p["my_gain"] for p in props]
    assert gains == sorted(gains, reverse=True)
    assert set(out["opponents"]) == {p["opp"] for p in props}


def test_live_h2h_pick_is_plausible():
    """The Classic H2H P(win) comparison on the real league is possible."""
    from scripts.classic import h2h_lineup, week_service
    from scripts.common.data_validation import check_h2h_pick
    picks = []
    real = h2h_lineup.best_for_h2h
    def spy(*a, **k):
        picks.append(real(*a, **k))
        return picks[-1]
    leagues = [lg["id"] for lg in (getattr(config, "FPL_CLASSIC_LEAGUE_IDS", None) or [])]
    if not leagues or not config.FPL_CLASSIC_TEAM_ID:
        pytest.skip("No Classic league configured")
    h2h_lineup.best_for_h2h = spy
    try:
        for lid in leagues:
            try:
                week_service.build_week(league_id=lid, scoring_type="H2H")
            except Exception as exc:
                skip_if_unreachable(exc)
                raise
    finally:
        h2h_lineup.best_for_h2h = real
    if not picks:
        pytest.skip("No H2H fixture this gameweek in the configured leagues")
    assert any(p is not None for p in picks), "the comparison never produced a result"
    for pick in picks:
        assert check_h2h_pick(pick) == []
