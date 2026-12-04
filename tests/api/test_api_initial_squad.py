"""The Initial Squad API: refusals carry their reason, a bad formation never
reaches the solver, and the colour ratio travels as a hidden column."""

from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from api.routers.initial_squad import _with_ratio

SVC = "scripts.classic.initial_squad_service"


def test_an_empty_pool_is_a_422_with_the_reason():
    with patch(f"{SVC}.build", return_value={"status": "empty_pool", "messages": []}):
        r = TestClient(app).get("/api/classic/initial-squad/build")
    assert r.status_code == 422 and "after filtering" in r.json()["detail"]


def test_an_unknown_formation_is_refused_before_solving():
    with patch(f"{SVC}.build") as solve:
        r = TestClient(app).get("/api/classic/initial-squad/build?formation=2-2-6")
    assert r.status_code == 422 and not solve.called


def test_the_ratio_is_a_hidden_column():
    t = _with_ratio(pd.DataFrame({"Player": ["A"], "Exp Pts/GW": [5.0]}), [0.8])
    assert t["columns"][-1] == "_ratio"
