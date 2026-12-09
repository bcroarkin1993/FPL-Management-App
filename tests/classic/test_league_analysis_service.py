"""Classic League Analysis keeps two teams with one name apart."""

from scripts.classic import league_analysis_service as svc


def test_a_repeated_name_gains_its_manager():
    results = [{"entry": 1, "entry_name": "Change Name", "player_name": "Ann A"},
               {"entry": 2, "entry_name": "Change Name", "player_name": "Bob B"},
               {"entry": 3, "entry_name": "Squirrels", "player_name": "Cy C"}]
    names = svc.unique_team_names(results)
    assert names == {1: "Change Name (Ann A)", 2: "Change Name (Bob B)", 3: "Squirrels"}
    assert len(set(names.values())) == 3


def test_rank_movers_keep_every_team():
    hist = {1: {"current": [{"event": 1, "overall_rank": 100, "total_points": 50},
                            {"event": 2, "overall_rank": 90, "total_points": 100}]},
            2: {"current": [{"event": 1, "overall_rank": 200, "total_points": 40},
                            {"event": 2, "overall_rank": 300, "total_points": 80}]}}
    names = svc.unique_team_names([{"entry": 1, "entry_name": "X", "player_name": "A"},
                                   {"entry": 2, "entry_name": "X", "player_name": "B"}])
    assert len(svc.calculate_rank_changes(svc.build_rank_progression(hist, names))) == 2
