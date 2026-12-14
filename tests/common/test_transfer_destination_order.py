"""A headline naming several clubs must not be decided by a hash seed.

Reported: Alex Scott's destination read Liverpool on one run and Chelsea on
the next, from the same headlines. `parse_destination` walked club aliases
longest-first, and aliases of equal length ("chelsea", "arsenal", "man utd"
are all seven letters) came out of a set, whose order depends on the
process's hash seed -- so "Chelsea and Arsenal chase Alex Scott" went to
whichever the seed yielded first. The API does not pin the seed, so the
answer could change on every restart.
"""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.common import transfer_risk as tr
from scripts.common.transfer_risk import (WEIGHT_INTRA_PL, parse_destination,
                                          parse_destinations, score_headlines)

ROOT = Path(__file__).resolve().parents[2]

PL_TEAMS = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea",
    "Coventry City", "Crystal Palace", "Everton", "Fulham", "Hull City",
    "Ipswich Town", "Leeds", "Liverpool", "Man City", "Man Utd", "Newcastle",
    "Nott'm Forest", "Spurs", "Sunderland",
]
TODAY = date(2026, 12, 9)

# Real headlines from the reported case (golden recording, 9 Dec 2026).
SCOTT = [
    "Arsenal join Liverpool and Chelsea in race for Bournemouth's £100m Alex Scott",
    "Alex Scott told to reject £100m Chelsea transfer as Arsenal handed boost",
    "Liverpool overtake Chelsea in Alex Scott after transfer revelation",
    "Latest transfer news today: Chelsea plot swap deal to win Alex Scott race as Man Utd eye rival full-back",
    "Waddle urges Alex Scott to avoid Chelsea move as Liverpool, Arsenal and Man Utd close in",
    "Chelsea and Arsenal 'dealt Alex Scott transfer blow with Prem rival now leading race for £100million England star'",
]


def _headlines(titles):
    return [{"Headline": t, "Source": "Outlet %d" % i,
             "Published": "Tue, 08 Dec 2026 12:00:00 GMT"} for i, t in enumerate(titles)]


class TestEveryNamedClubIsADestination:
    def test_all_three_suitors_in_order_of_mention(self):
        got = parse_destinations(SCOTT[0], PL_TEAMS, exclude_team="Bournemouth")
        assert got == [("Arsenal", WEIGHT_INTRA_PL), ("Liverpool", WEIGHT_INTRA_PL),
                       ("Chelsea", WEIGHT_INTRA_PL)]

    def test_two_spellings_of_one_club_are_one_club(self):
        got = parse_destinations("Man Utd and Manchester United fans debate Scott",
                                 PL_TEAMS, exclude_team="Bournemouth")
        assert len(got) == 1

    def test_every_spelling_of_a_club_votes_for_one_label(self):
        """Reported alongside the tie: Hinshelwood's suitors included "Man
        Utd", "Man United" and "Manchester United" as three destinations."""
        labels = {parse_destinations(t, PL_TEAMS, exclude_team="Brighton")[0][0]
                  for t in ("Man Utd eye Hinshelwood", "Man United eye Hinshelwood",
                            "Manchester United eye Hinshelwood")}
        assert labels == {"Man Utd"}

    def test_a_name_inside_a_longer_one_is_not_a_second_club(self):
        """'Man City' must not also read as some club called 'City'."""
        got = parse_destinations("Man City close in on Scott", PL_TEAMS,
                                 exclude_team="Bournemouth")
        assert len(got) == 1

    def test_his_own_club_is_never_a_destination(self):
        got = parse_destinations(SCOTT[0], PL_TEAMS, exclude_team="Bournemouth")
        assert "Bournemouth" not in [c for c, _ in got]

    def test_a_decisive_shape_stays_one_destination(self):
        """A Saudi club outranks any Premier League mention, as before."""
        got = parse_destinations("Al-Hilal beat Chelsea to Watkins", PL_TEAMS,
                                 exclude_team="Aston Villa")
        assert len(got) == 1 and got[0][0] != "Chelsea"

    def test_the_single_answer_is_the_first_mentioned(self):
        club, _ = parse_destination(SCOTT[2], PL_TEAMS, exclude_team="Bournemouth")
        assert club == "Liverpool"


class TestTheVoteIsOrderFree:
    def test_one_headline_is_one_vote_shared_between_its_clubs(self):
        scored = score_headlines(_headlines(SCOTT[:1]), "Alex Scott", "Bournemouth",
                                 PL_TEAMS, today=TODAY)
        shares = [d["Share"] for d in scored.destinations]
        assert shares == pytest.approx([1 / 3] * 3, abs=1e-3)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_alias_iteration_order_does_not_change_the_answer(self, reverse):
        """Feed the aliases in both orders: the set order is what varied."""
        names, codes = tr.pl_aliases(PL_TEAMS)
        ordered = sorted(names, reverse=reverse)
        with patch.object(tr, "pl_aliases", return_value=(ordered, codes)):
            scored = score_headlines(_headlines(SCOTT), "Alex Scott", "Bournemouth",
                                     PL_TEAMS, today=TODAY)
        baseline = score_headlines(_headlines(SCOTT), "Alex Scott", "Bournemouth",
                                   PL_TEAMS, today=TODAY)
        assert scored.destination == baseline.destination
        assert scored.destinations == baseline.destinations

    def test_the_answer_survives_a_restart(self):
        """The reported failure, end to end: fresh interpreters with different
        hash seeds must agree."""
        script = (
            "import json, sys; from datetime import date\n"
            "sys.path.insert(0, %r)\n"
            "from scripts.common.transfer_risk import score_headlines\n"
            "from tests.common.test_transfer_destination_order import SCOTT, PL_TEAMS, _headlines\n"
            "s = score_headlines(_headlines(SCOTT), 'Alex Scott', 'Bournemouth', PL_TEAMS,"
            " today=date(2026, 12, 9))\n"
            "print(json.dumps([s.destination, s.destinations]))\n" % str(ROOT))
        outs = set()
        for seed in ("0", "1", "2", "3"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            res = subprocess.run([sys.executable, "-c", script], env=env, cwd=ROOT,
                                 capture_output=True, text=True, timeout=60)
            assert res.returncode == 0, res.stderr[-500:]
            outs.add(res.stdout.strip().splitlines()[-1])
        assert len(outs) == 1, "the destination depends on the hash seed:\n" + "\n".join(outs)

    def test_a_tie_breaks_alphabetically_not_by_arrival(self):
        one = score_headlines(_headlines(["Chelsea in talks to sign Alex Scott", "Arsenal in talks to sign Alex Scott"]),
                              "Alex Scott", "Bournemouth", PL_TEAMS, today=TODAY)
        two = score_headlines(_headlines(["Arsenal in talks to sign Alex Scott", "Chelsea in talks to sign Alex Scott"]),
                              "Alex Scott", "Bournemouth", PL_TEAMS, today=TODAY)
        assert one.destination == two.destination == "Arsenal"
