"""The XI is picked each week, so a bench player is worth only the weeks he
would start -- the reason an elite keeper gets a cheap backup and two
mid-price keepers earn a place only with complementary fixtures."""

import pandas as pd

from scripts.common.optimization import solve_squad_weekly

WEEKS = ["w0", "w1", "w2", "w3"]


def _outfield():
    """Thirteen interchangeable outfielders, three per club, so only the
    keepers decide anything."""
    rows = []
    for pos, n in (("D", 5), ("M", 5), ("F", 3)):
        for k in range(n):
            rows.append({"Name": f"{pos}{k}", "Position": pos, "Price": 5.0, "Team": f"{pos}{k}",
                         **{w: 4.0 for w in WEEKS}})
    return rows


def _gk(name, price, pts, team):
    return {"Name": name, "Position": "G", "Price": price, "Team": team, **dict(zip(WEEKS, pts))}


def _keepers(squad):
    return set(squad.loc[squad["Position"] == "G", "Name"])


def test_an_elite_keeper_gets_the_cheapest_backup_not_a_strong_one():
    pool = pd.DataFrame(_outfield() + [
        _gk("Elite", 6.0, [6, 6, 6, 6], "GA"),
        _gk("StrongBackup", 5.5, [5, 5, 5, 5], "GB"),
        _gk("Cheap", 4.0, [1, 1, 1, 1], "GC")])
    squad, totals = solve_squad_weekly(pool, 65 + 10.0, WEEKS, captain=False)
    assert _keepers(squad) == {"Elite", "Cheap"}
    assert totals["starter_score"] == 4 * (6 + 10 * 4.0)  # the keeper plus ten of the outfielders


def test_two_mid_price_keepers_with_opposite_fixtures_beat_an_elite_and_a_dud():
    pool = pd.DataFrame(_outfield() + [
        _gk("Elite", 6.0, [5, 5, 5, 5], "GA"),
        _gk("Cheap", 4.0, [1, 1, 1, 1], "GB"),
        _gk("OddWeeks", 5.0, [7, 2, 7, 2], "GC"),
        _gk("EvenWeeks", 5.0, [2, 7, 2, 7], "GD")])
    squad, totals = solve_squad_weekly(pool, 65 + 10.0, WEEKS, captain=False)
    assert _keepers(squad) == {"OddWeeks", "EvenWeeks"}
    gks = squad[squad["Position"] == "G"].set_index("Name")
    assert gks.at["OddWeeks", "Starts"] == [True, False, True, False]


def test_one_captain_a_week_and_it_doubles_the_best_starter():
    pool = pd.DataFrame(_outfield() + [_gk("A", 4.0, [3, 3, 3, 3], "GA"), _gk("B", 4.0, [1, 1, 1, 1], "GB")])
    pool.loc[pool["Name"] == "M0", WEEKS] = [9.0, 4.0, 4.0, 9.0]
    squad, totals = solve_squad_weekly(pool, 100.0, WEEKS, captain=True)
    assert [w["captain"] is not None for w in totals["weeks"]] == [True] * 4
    m0 = squad.index[squad["Name"] == "M0"][0]
    assert totals["weeks"][0]["captain"] == m0 and totals["weeks"][3]["captain"] == m0
    assert totals["captain_score"] == 9 + 4 + 4 + 9


def test_a_fixed_formation_holds_every_week():
    pool = pd.DataFrame(_outfield() + [_gk("A", 4.0, [3] * 4, "GA"), _gk("B", 4.0, [1] * 4, "GB")])
    squad, totals = solve_squad_weekly(pool, 100.0, WEEKS, formation="5-3-2", captain=False)
    for w in totals["weeks"]:
        assert list(squad.loc[w["xi"], "Position"].value_counts().reindex(["G", "D", "M", "F"])) == [1, 5, 3, 2]
