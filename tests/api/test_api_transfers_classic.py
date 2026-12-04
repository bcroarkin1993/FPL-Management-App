"""The Classic Transfers API: a refused log is a 422 with FPL's reason, a
free-transfer count must be in range, and no team is a 404."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app

SVC = "scripts.classic.transfers_service"
CTX = {"status": "ok", "team_id": 9, "current_gw": 14}


def test_no_team_is_a_404():
    with patch(f"{SVC}.squad_context", return_value={"status": "no_team"}):
        assert TestClient(app).get("/api/classic/transfers/page").status_code == 404


def test_a_refused_transfer_is_a_422_with_the_reason():
    with patch(f"{SVC}.squad_context", return_value=CTX), \
         patch(f"{SVC}.log_transfer", return_value=(False, "Positions differ")):
        r = TestClient(app).post("/api/classic/transfers/pending",
                                 json={"element_out": 1, "element_in": 2})
    assert r.status_code == 422 and "Positions" in r.json()["detail"]


def test_a_free_transfer_count_out_of_range_is_refused():
    with patch(f"{SVC}.squad_context", return_value=CTX), \
         patch(f"{SVC}.set_ft_override") as setter:
        r = TestClient(app).put("/api/classic/transfers/free-transfers", json={"count": 99})
        assert r.status_code == 422 and not setter.called
        assert TestClient(app).put("/api/classic/transfers/free-transfers",
                                   json={"count": None}).status_code == 200
