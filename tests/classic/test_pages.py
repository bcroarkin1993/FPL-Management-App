"""Classic logic that used to be tested beside its legacy page.

The page smoke tests went with the Streamlit app (Dec 2026); these test the
services React reads: season records, the Initial Squad scoring, colour
ratios and the transfer suggestions.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.common.data_validation import check_initial_squad


_SQUAD_SHAPE = [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]  # 2 GK, 5 DEF, 5 MID, 3 FWD


class TestSeasonRecords:
    """The four superlative cards under the charts.

    Each title is a claim about which row it came from, which is why they are
    worth testing: "Closest match" was wrong, because a draw is closer than any
    win and the row is the smallest *positive* margin by construction.
    """

    def _ws(self):
        return pd.DataFrame([
            {"Team": "Drawer", "Gameweek": 1, "Points": 70, "Opp_Points": 70},
            {"Team": "Narrow", "Gameweek": 2, "Points": 61, "Opp_Points": 60},
            {"Team": "Crusher", "Gameweek": 3, "Points": 90, "Opp_Points": 40},
            {"Team": "Blanker", "Gameweek": 4, "Points": 20, "Opp_Points": 55},
        ])

    def _by_title(self, ws=None):
        from scripts.classic.home_service import _season_records
        return {r[0]: r for r in _season_records(
            self._ws() if ws is None else ws)}

    def test_a_draw_is_not_the_closest_win(self):
        """The 0-margin draw is closer than the 1-point win and must not take
        the slot -- the reason the card is no longer called "closest match"."""
        record = self._by_title()["Closest win"]
        assert "Narrow" in record[2] and record[1] == "61-60"
        assert "Drawer" not in record[2]

    def test_the_extremes_are_the_extremes(self):
        by_title = self._by_title()
        assert by_title["Highest GW score"][1] == "90 pts"
        assert by_title["Lowest GW score"][1] == "20 pts"
        assert by_title["Biggest win"][1] == "90-40"

    def test_a_season_of_draws_has_no_win_cards(self):
        """Two cards rather than four, instead of naming a draw as a win."""
        draws = pd.DataFrame([
            {"Team": "A", "Gameweek": 1, "Points": 70, "Opp_Points": 70},
            {"Team": "B", "Gameweek": 1, "Points": 70, "Opp_Points": 70},
        ])
        titles = self._by_title(draws)
        assert "Closest win" not in titles and "Biggest win" not in titles
        assert "Highest GW score" in titles

    def test_no_matches_yet_is_no_records(self):
        from scripts.classic.home_service import _season_records
        assert _season_records(pd.DataFrame()) == []
        assert _season_records(None) == []

    def test_one_point_is_singular(self):
        assert self._by_title()["Closest win"][3] == "by 1 pt"


class TestInitialSquadOptimizerPage:

    def test_scoring_pipeline_builds_valid_squad(self):
        """Not a UI smoke test — exercises the real scoring + ILP pipeline end
        to end with a small synthetic player pool to catch integration bugs
        the mocked-empty-data UI smoke test above can't reach."""
        import numpy as np
        from scripts.classic.initial_squad_service import (
            CAPTAIN_BONUS_WEIGHT,
            DEFAULT_BENCH_WEIGHT,
            _build_full_player_pool,
            _apply_eligibility_filters,
            _compute_scores,
        )
        from scripts.common.optimization import solve_squad_ilp

        rng = np.random.default_rng(0)
        # Real-looking 3-letter codes: _to_short_team_code() passes those through
        # untouched, where "T1" trips its "unknown team, guessing" warning path.
        _CODES = ["ARS", "AVL", "BHA", "BOU", "BRE", "CHE", "CRY", "EVE"]
        teams = [{"id": i, "short_name": _CODES[i - 1]} for i in range(1, 9)]
        elements = []
        pid = 1
        for team in teams:
            for pos, count in [(1, 3), (2, 6), (3, 6), (4, 4)]:
                for _ in range(count):
                    elements.append({
                        "id": pid,
                        "web_name": f"P{pid}",
                        "first_name": "First",
                        "second_name": f"Last{pid}",
                        "team": team["id"],
                        "element_type": pos,
                        "now_cost": int(rng.uniform(40, 140)),
                        "chance_of_playing_next_round": 100,
                        "news": "",
                        "total_points": 0,
                        "form": 0.0,
                    })
                    pid += 1
        bootstrap = {"elements": elements, "teams": teams}

        gw1_df = pd.DataFrame([
            {
                "Player": f"First Last{e['id']}", "Team": next(t["short_name"] for t in teams if t["id"] == e["team"]),
                "Position": {1: "G", 2: "D", 3: "M", 4: "F"}[e["element_type"]],
                "Points": round(rng.uniform(0, 8), 2),
            }
            for e in elements[:150]
        ])
        season_df = pd.DataFrame([
            {
                "Player": f"First Last{e['id']}", "Team": next(t["short_name"] for t in teams if t["id"] == e["team"]),
                "Position": {1: "G", 2: "D", 3: "M", 4: "F"}[e["element_type"]],
                "Points": round(rng.uniform(20, 220), 1),
            }
            for e in elements
        ])
        fdr_avg = pd.Series({t["short_name"]: rng.uniform(1.5, 4.5) for t in teams})

        full_pool = _build_full_player_pool(bootstrap)
        scored = _compute_scores(
            full_pool, gw1_df, season_df, None, fdr_avg,
            current_gw=1, w_season=0.70, w_opening=0.30,
        )
        candidate = _apply_eligibility_filters(scored, exclude_injured=True, min_chance_of_playing=75)

        squad_df, totals = solve_squad_ilp(
            candidate, 100.0, score_col="ExpPts", formation="auto",
            bench_weight=DEFAULT_BENCH_WEIGHT,
            captain_score_col="CapPts", captain_bonus_weight=CAPTAIN_BONUS_WEIGHT,
        )

        assert squad_df is not None
        assert len(squad_df) == 15
        assert squad_df["Is_Starter"].sum() == 11
        assert squad_df["Price"].sum() <= 100.0 + 1e-6
        pos_counts = squad_df["Position"].value_counts().to_dict()
        assert pos_counts == {"D": 5, "M": 5, "F": 3, "G": 2}
        assert (squad_df["Team"].value_counts() <= 3).all()
        assert squad_df["Is_Captain"].sum() == 1
        assert not check_initial_squad(squad_df, 100.0)

    def test_premium_player_is_worth_its_price(self):
        """The regression test for the defect that made this page unusable.

        The objective used to be a weighted sum of positional *percentiles*.
        Percentile is scale-free and saturates, so under a budget it cannot
        trade points against pounds -- and worse, it inverts across positions.
        A forward at the very top of a 32-deep pool scores 31/32 = 0.969, while
        a midfielder at the top of a 48-deep pool scores 47/48 = 0.979. The
        cheaper midfielder therefore *outranks* the premium forward no matter
        how many more points the forward actually projects. That is exactly how
        the live page ended up refusing to buy the best asset in the game and
        banking the change instead.

        This pool reproduces that inversion: the star forward projects twice the
        points of anyone else but scores *below* a 4.5m midfielder on percentile,
        and prices are tight enough that the budget genuinely binds. Under the
        old percentile objective the solver leaves the star on the shelf; an
        expected-points objective must buy him and captain him.
        """
        import numpy as np
        from scripts.classic.initial_squad_service import (
            CAPTAIN_BONUS_WEIGHT,
            DEFAULT_BENCH_WEIGHT,
            _apply_eligibility_filters,
            _build_full_player_pool,
            _compute_scores,
        )
        from scripts.common.optimization import solve_squad_ilp

        rng = np.random.default_rng(7)
        _CODES = ["ARS", "AVL", "BHA", "BOU", "BRE", "CHE", "CRY", "EVE"]
        teams = [{"id": i, "short_name": _CODES[i - 1]} for i in range(1, 9)]
        elements, pid = [], 1
        for team in teams:
            for pos, count in [(1, 3), (2, 6), (3, 6), (4, 4)]:
                for _ in range(count):
                    elements.append({
                        "id": pid, "web_name": f"P{pid}", "first_name": "First",
                        "second_name": f"Last{pid}", "team": team["id"],
                        "element_type": pos,
                        # 6.0-7.8m: a baseline 15 costs ~100m, so the budget
                        # actually binds and the premium has to be paid for.
                        "now_cost": int(rng.uniform(60, 78)),
                        "chance_of_playing_next_round": 100, "news": "",
                        "total_points": 0, "form": 0.0,
                    })
                    pid += 1

        star = next(e for e in elements if e["element_type"] == 4)
        star["now_cost"] = 145
        # Top of the deeper midfield pool, priced as bench fodder -- the player
        # a percentile objective prefers over the star.
        ringer = next(e for e in elements if e["element_type"] == 3)
        ringer["now_cost"] = 45
        star_name = f"First Last{star['id']}"

        def _rows(season):
            out = []
            for e in elements:
                if e["id"] == star["id"]:
                    pts = 400.0
                elif e["id"] == ringer["id"]:
                    pts = 200.0
                else:
                    pts = round(rng.uniform(150, 175), 1)
                out.append({
                    "Player": f"First Last{e['id']}",
                    "Team": next(t["short_name"] for t in teams if t["id"] == e["team"]),
                    "Position": {1: "G", 2: "D", 3: "M", 4: "F"}[e["element_type"]],
                    "Points": pts if season else round(pts / 38, 2),
                })
            return pd.DataFrame(out)

        fdr_avg = pd.Series({t["short_name"]: 3.0 for t in teams})
        scored = _compute_scores(
            _build_full_player_pool({"elements": elements, "teams": teams}),
            _rows(season=False), _rows(season=True), None, fdr_avg,
            current_gw=1, w_season=0.70, w_opening=0.30,
        )
        candidate = _apply_eligibility_filters(scored, exclude_injured=True, min_chance_of_playing=75)

        # The inversion this test exists to defeat must actually be present,
        # otherwise the assertions below would pass for the wrong reason.
        star_row = candidate[candidate["Player"] == star_name].iloc[0]
        ringer_row = candidate[candidate["Player"] == f"First Last{ringer['id']}"].iloc[0]
        assert star_row["Player Score"] < ringer_row["Player Score"]
        assert star_row["ExpPts"] > ringer_row["ExpPts"] * 1.5

        squad_df, _ = solve_squad_ilp(
            candidate, 100.0, score_col="ExpPts", formation="auto",
            bench_weight=DEFAULT_BENCH_WEIGHT,
            captain_score_col="CapPts", captain_bonus_weight=CAPTAIN_BONUS_WEIGHT,
        )

        assert squad_df is not None
        assert star_name in squad_df["Player"].tolist(), (
            "the best player in the pool was priced out of the squad -- the "
            "percentile-scale regression is back"
        )
        assert bool(squad_df.loc[squad_df["Player"] == star_name, "Is_Starter"].iloc[0])
        assert bool(squad_df.loc[squad_df["Player"] == star_name, "Is_Captain"].iloc[0])
        # A scale-free objective also shows up as money left in the bank.
        assert squad_df["Price"].sum() >= 95.0


class TestUnrankedFloorAndDeadWeight:
    """Scoring players who appear in no ranking, and keeping them off the bench.

    Rotowire's Top 400 does not sample positions evenly: it lists roughly one
    goalkeeper per club, so only ~21 of 67 GKs are ranked and every one of them
    is a starter. A floor taken as a quantile *inside* the ranked distribution
    therefore paid backup keepers a starter's rate -- 2.65 against a backup
    defender's 0.40 -- which bought them onto the bench ahead of players who
    could actually score.
    """

    @staticmethod
    def _pool():
        # GK ranked coverage is deliberately sparse and elite, mirroring reality.
        rows = []
        for i, pts in enumerate([190.0, 180.0, 170.0]):
            rows.append({"Position": "G", "SeasonPG": pts / 38, "Points": 4.0})
        for i in range(6):
            rows.append({"Position": "G", "SeasonPG": np.nan, "Points": 0.0})
        for pts in [180.0, 120.0, 60.0, 30.0]:
            rows.append({"Position": "D", "SeasonPG": pts / 38, "Points": 3.0})
        rows.append({"Position": "D", "SeasonPG": np.nan, "Points": 0.0})
        return pd.DataFrame(rows)

    def _floored(self):
        from scripts.classic.initial_squad_service import UNRANKED_FLOOR_FRACTION
        pool = self._pool()
        out = pool.copy()
        for pos, group in pool.groupby("Position"):
            ranked = group["SeasonPG"].dropna()
            floor = float(ranked.min()) * UNRANKED_FLOOR_FRACTION
            out.loc[(out["Position"] == pos) & out["SeasonPG"].isna(), "SeasonPG"] = floor
        return out

    def test_unranked_scores_below_every_ranked_player_in_position(self):
        """Absence from a 400-deep list is evidence of being worse than all of it."""
        out = self._floored()
        for pos in ("G", "D"):
            at_pos = out[out["Position"] == pos]
            ranked_min = self._pool()[self._pool()["Position"] == pos]["SeasonPG"].min()
            assert at_pos["SeasonPG"].min() < ranked_min

    def test_floor_is_immune_to_sparse_elite_coverage(self):
        """The specific regression, stated as a property of the two formulas.

        When a position's ranked players are few and uniformly strong -- exactly
        the goalkeeper case -- a quantile taken *inside* that group lands on a
        starter-quality number. Anchoring to the group's minimum instead cannot,
        because it is bounded below by the weakest ranked player and then
        discounted further.
        """
        from scripts.classic.initial_squad_service import UNRANKED_FLOOR_FRACTION
        gk_ranked = self._pool().query("Position == 'G'")["SeasonPG"].dropna()

        old_floor = gk_ranked.quantile(0.10)      # what shipped before
        new_floor = gk_ranked.min() * UNRANKED_FLOOR_FRACTION

        assert new_floor < old_floor
        assert new_floor < gk_ranked.min(), (
            "an unranked keeper must score below every ranked keeper"
        )

    def test_dead_weight_is_flagged_only_when_invisible_to_both_sources(self):
        from scripts.classic.initial_squad_service import _drop_dead_weight
        # Enough live candidates that the solvability guard stays out of the way.
        pool = pd.DataFrame({
            "Display_Name": [f"live{i}" for i in range(12)] + ["dead"],
            "Position": ["D"] * 13,
            "No_Appeal": [False] * 12 + [True],
        })
        kept = _drop_dead_weight(pool)
        assert "dead" not in kept["Display_Name"].tolist()
        assert len(kept) == 12

    def test_thin_positions_keep_dead_weight_to_stay_solvable(self):
        """An unsolvable squad is worse than one weak bench slot."""
        from scripts.classic.initial_squad_service import _drop_dead_weight
        pool = pd.DataFrame({
            "Position": ["G"] * 5,
            "No_Appeal": [False, True, True, True, True],
        })
        assert len(_drop_dead_weight(pool)) == 5

    def test_missing_flag_column_is_a_no_op(self):
        from scripts.classic.initial_squad_service import _drop_dead_weight
        pool = pd.DataFrame({"Position": ["D", "M"]})
        assert len(_drop_dead_weight(pool)) == 2


class TestPositionalColorRatios:
    """Grading a squad's expected points within position, for the colour scale.

    A goalkeeper projecting 4.3 is the best in the game; a midfielder
    projecting 4.3 is ordinary. One shared scale cannot say both, so it says
    the wrong thing about whichever position projects lower.
    """

    POOL = pd.DataFrame({
        "Position": ["G"] * 3 + ["M"] * 3,
        "ExpPts": [0.6, 2.5, 4.3, 0.3, 3.2, 6.1],
    })

    def _ratios(self, rows):
        from scripts.classic.initial_squad_service import _positional_color_ratios
        return _positional_color_ratios(rows, self.POOL)

    def test_best_in_each_position_both_grade_top(self):
        rows = pd.DataFrame({"Position": ["G", "M"], "ExpPts": [4.3, 6.1]})
        assert self._ratios(rows) == [1.0, 1.0]

    def test_same_raw_value_grades_differently_by_position(self):
        """4.3 is the best keeper in the pool but a mid-tier midfielder."""
        rows = pd.DataFrame({"Position": ["G", "M"], "ExpPts": [4.3, 4.3]})
        gk, mid = self._ratios(rows)
        assert gk == 1.0
        assert mid < gk

    def test_worst_in_position_grades_bottom(self):
        rows = pd.DataFrame({"Position": ["G"], "ExpPts": [0.6]})
        assert self._ratios(rows) == [0.0]

    def test_values_outside_the_pool_range_are_clamped(self):
        rows = pd.DataFrame({"Position": ["G", "G"], "ExpPts": [99.0, -5.0]})
        assert self._ratios(rows) == [1.0, 0.0]

    def test_unknown_position_yields_nan_not_a_wrong_colour(self):
        rows = pd.DataFrame({"Position": ["F"], "ExpPts": [4.0]})
        assert pd.isna(self._ratios(rows)[0])

    @pytest.mark.parametrize("rows", [
        pd.DataFrame(),
        pd.DataFrame({"ExpPts": [4.0]}),           # no Position column
        pd.DataFrame({"Position": ["G"]}),          # no value column
    ])
    def test_unusable_input_returns_none_to_trigger_fallback(self, rows):
        assert self._ratios(rows) is None

    def test_flat_pool_returns_none(self):
        """No spread means no meaningful grading; fall back to the default."""
        from scripts.classic.initial_squad_service import _positional_color_ratios
        flat = pd.DataFrame({"Position": ["G", "G"], "ExpPts": [3.0, 3.0]})
        assert _positional_color_ratios(flat, flat) is None


class TestClassicSuggestionsDoNotReuseATarget:
    """You can only buy a player once.

    Same flaw as the Draft Waiver Wire had: the best affordable replacement at a
    position was offered against every weak squad player at that position, so
    the list read as a plan but was one transfer written several times.
    """

    def _squad(self):
        import pandas as pd
        n = 4
        return pd.DataFrame({
            "Player_ID": [1, 2, 3, 4],
            "Player": ["Weakest", "Middle", "Strongest", "Anchor"],
            "Full Name": ["Weakest", "Middle", "Strongest", "Anchor"],
            "Team": ["AVL", "MCI", "BRE", "ARS"],
            "Team_ID": [1, 2, 3, 4],
            "Position": ["D"] * n,
            "Keep Score": [0.05, 0.15, 0.25, 0.95],
            "now_cost": [40, 45, 50, 60],
            "selling_price": [40, 45, 50, 60],
            "squad_position": [1, 2, 3, 4],
            "total_points": [0, 5, 10, 60],
            "form": [0.0, 1.0, 2.0, 6.0],
            "chance_of_playing_next_round": [None] * n,
            "status": ["a"] * n,
            "news": [""] * n,
            "Projected_Points": [0.0, 1.0, 2.0, 6.0],
            "MultiGW_Proj": [0.0, 3.0, 6.0, 18.0],
            "ep_next": [0.5, 1.0, 2.0, 6.0],
            "selected_by_percent": [1.0, 2.0, 3.0, 40.0],
        })

    def _available(self):
        import pandas as pd
        n = 3
        return pd.DataFrame({
            "Player_ID": [10, 11, 12],
            "Player": ["Best Target", "Second Target", "Third Target"],
            "Full Name": ["Best Target", "Second Target", "Third Target"],
            "Team": ["CRY", "EVE", "FUL"],
            "Team_ID": [5, 6, 7],
            "Position": ["D"] * n,
            "Transfer Score": [0.90, 0.80, 0.70],
            "now_cost": [45, 45, 45],
            "total_points": [40, 35, 30],
            "form": [6.0, 5.0, 4.0],
            "chance_of_playing_next_round": [None] * n,
            "status": ["a"] * n,
            "news": [""] * n,
            "Projected_Points": [6.0, 5.0, 4.0],
            "MultiGW_Proj": [18.0, 15.0, 12.0],
            "ep_next": [6.0, 5.0, 4.0],
            "selected_by_percent": [10.0, 8.0, 6.0],
        })

    def _run(self):
        from scripts.classic.transfers_service import _build_transfer_suggestions
        return _build_transfer_suggestions(
            self._squad(), self._available(), bank=20, top_n=3, free_transfers=3
        )

    def test_no_target_is_suggested_twice(self):
        adds = [s["add_player"] for s in self._run()]
        assert len(adds) == len(set(adds)), f"duplicate targets: {adds}"

    def test_the_most_urgent_drop_gets_the_best_target(self):
        """drop_candidates is ordered by urgency, so first-come-first-served on
        that ordering is what puts the best replacement where it matters."""
        out = self._run()
        assert out, "expected at least one suggestion"
        assert out[0]["drop_player"] == "Weakest"
        assert out[0]["add_player"] == "Best Target"

    def test_a_later_drop_falls_through_to_its_runner_up(self):
        by_drop = {s["drop_player"]: s["add_player"] for s in self._run()}
        if "Middle" in by_drop:
            assert by_drop["Middle"] != "Best Target"


class TestClassicSuggestionSanityVeto:
    """Clearing the score threshold is not enough to be recommended.

    Transfer Score is a blend of percentiles and can rank the incoming player
    higher while every raw number a manager would look at says the opposite.
    Draft has vetoed that since its waiver engine was written; Classic did not,
    which is the worse way round -- a waiver claim is free and a Classic
    transfer can cost a -4 hit.
    """

    def _squad(self):
        import pandas as pd
        return pd.DataFrame({
            "Player_ID": [1, 2],
            "Player": ["Proven Starter", "Anchor"],
            "Full Name": ["Proven Starter", "Anchor"],
            "Team": ["AVL", "ARS"],
            "Team_ID": [1, 4],
            "Position": ["M", "M"],
            # Low Keep Score, so the threshold logic wants him gone...
            "Keep Score": [0.05, 0.95],
            "now_cost": [50, 60],
            "selling_price": [50, 60],
            "squad_position": [1, 2],
            # ...but every observable says he is the better player.
            "total_points": [70, 60],
            "form": [5.0, 6.0],
            "chance_of_playing_next_round": [None, None],
            "status": ["a", "a"],
            "news": ["", ""],
            "Projected_Points": [6.0, 6.0],
            "MultiGW_Proj": [18.0, 18.0],
            "ep_next": [6.0, 6.0],
            "selected_by_percent": [20.0, 40.0],
        })

    def _available(self, **over):
        import pandas as pd
        row = {
            "Player_ID": [10],
            "Player": ["Flattered Punt"],
            "Full Name": ["Flattered Punt"],
            "Team": ["CRY"],
            "Team_ID": [5],
            "Position": ["M"],
            "Transfer Score": [0.95],
            "now_cost": [45],
            "total_points": [4],
            "form": [0.5],
            "chance_of_playing_next_round": [None],
            "status": ["a"],
            "news": [""],
            "Projected_Points": [1.0],
            "MultiGW_Proj": [3.0],
            "ep_next": [1.0],
            "selected_by_percent": [3.0],
        }
        row.update({k: [v] for k, v in over.items()})
        return pd.DataFrame(row)

    def _run(self, available=None):
        from scripts.classic.transfers_service import _build_transfer_suggestions
        return _build_transfer_suggestions(
            self._squad(), available if available is not None else self._available(),
            bank=20, top_n=3, free_transfers=3)

    def test_a_suggestion_worse_on_every_observable_is_vetoed(self):
        adds = [s["add_player"] for s in self._run()]
        assert "Flattered Punt" not in adds, (
            "score gap alone recommended a player worse on projection, season "
            "points and the 3GW window: %s" % adds)

    def test_a_genuinely_better_target_still_gets_through(self):
        """The veto must only remove indefensible swaps, not all of them."""
        better = self._available(total_points=90, Projected_Points=8.0,
                                 MultiGW_Proj=24.0, form=7.0)
        assert [s["add_player"] for s in self._run(better)] == ["Flattered Punt"]

    def test_an_unavailable_drop_lifts_the_veto(self):
        """Replacing someone who cannot play is always defensible, even by a
        statistically worse player."""
        from scripts.classic.transfers_service import _build_transfer_suggestions
        squad = self._squad()
        squad.loc[0, "status"] = "i"
        squad.loc[0, "chance_of_playing_next_round"] = 0
        out = _build_transfer_suggestions(squad, self._available(), bank=20,
                                          top_n=3, free_transfers=3)
        assert [s["add_player"] for s in out] == ["Flattered Punt"]


