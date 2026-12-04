"""The Transfers service's write paths: the pending log and a stated
free-transfer count, both against an injected state, never the real file."""

from unittest.mock import patch

from scripts.classic import transfers_service as svc

ELS = {
    1: {"id": 1, "web_name": "Out", "first_name": "A", "second_name": "Out",
        "element_type": 3, "team": 1, "now_cost": 60},
    2: {"id": 2, "web_name": "In", "first_name": "B", "second_name": "In",
        "element_type": 3, "team": 2, "now_cost": 55},
    3: {"id": 3, "web_name": "Keeper", "first_name": "C", "second_name": "Keeper",
        "element_type": 1, "team": 3, "now_cost": 45},
}


def _ctx():
    return {"team_id": 9, "current_gw": 14, "bank": 5, "elements_by_id": ELS,
            "picks": [{"element": 1}], "extra_local": []}


def test_a_position_mismatch_is_refused_and_nothing_is_logged():
    state = {svc._PENDING_KEY: []}
    ok, msg = svc.log_transfer(_ctx(), 1, 3, _state=state)
    assert not ok and msg
    assert state[svc._PENDING_KEY] == []


def test_a_valid_transfer_is_logged_to_the_given_state_only():
    state = {svc._PENDING_KEY: []}
    with patch.object(svc, "_save_pending_file") as save:
        ok, _ = svc.log_transfer(_ctx(), 1, 2, _state=state)
    assert ok and not save.called
    assert [(t["element_out"], t["element_in"]) for t in state[svc._PENDING_KEY]] == [(1, 2)]


def test_a_stated_free_transfer_count_wins_until_cleared():
    state = {}
    svc.set_ft_override(9, 14, 3, state)
    info = svc.resolve_free_transfers({}, {}, 14, team_id=9, _state=state)
    assert (info["count"], info["source"]) == (3, "manual")
    svc.set_ft_override(9, 14, None, state)
    assert svc.resolve_free_transfers({}, {}, 14, team_id=9, _state=state)["source"] != "manual"


def test_names_are_common_names_not_web_names():
    el = {"first_name": "Bruno", "second_name": "Borges Fernandes", "web_name": "B.Fernandes"}
    assert svc._el_name(el, 1) == "Bruno Fernandes"
    assert svc._el_name({}, 7) == "7"


def test_the_blank_alert_prices_the_best_affordable_replacement():
    import pandas as pd
    squad = pd.DataFrame({"Player": ["Blank Man"], "Display_Name": ["Blank Man"], "Team": ["ARS"],
                          "Team_ID": [1], "Position": ["M"], "squad_position": [3],
                          "selling_price": [70], "now_cost": [70], "ep_next": [0.0]})
    available = pd.DataFrame({"Position": ["M", "M", "D"], "Team_ID": [2, 3, 2],
                              "now_cost": [75, 200, 50], "Proj": [5.5, 9.0, 8.0]})
    msg = svc.blank_alert({"current_gw": 20, "bank": 10},
                          {"squad_df": squad, "available": available, "blanking_team_ids": {1}})
    assert "~5.5 pts" in msg and "worth a **−4 hit**" in msg


def test_a_rounded_zero_is_not_a_cost():
    leg = {"net_cost": -3.8, "delta": -0.0448}
    text = svc._plan_leg_rationale(leg, 17.6)
    assert "0.0" not in text and text.startswith("Frees £3.8m")
