"""The API golden figures: how a JSON response becomes flat, id-keyed figures.

These figures outlive the legacy app, so their keys must be as stable as the
render captures' were: rows keyed on an id when one is unique, never on a name
(two managers can share one), and a route that fails is a figure, not a crash.
"""

from scripts.golden.api_figures import PAGES, _Api, _row_key, flatten


def test_rows_key_on_a_unique_id_column():
    rows = [{"Player_Code": 7, "Player": "A", "Proj": 1.23456},
            {"Player_Code": 9, "Player": "B", "Proj": 2.0}]
    g = {}
    flatten(g, "p", rows)
    assert g["p.key"] == "Player_Code"
    assert g["p.order"] == [7, 9]
    assert g["p.7.Proj"] == 1.2346          # rounded like every other figure
    assert g["p.9.Player"] == "B"


def test_a_name_is_never_a_key_even_when_unique():
    rows = [{"Team": "Change Name", "Pts": 3}, {"Team": "Other", "Pts": 1}]
    assert _row_key(rows) is None
    g = {}
    flatten(g, "p", rows)
    assert g["p.0.Team"] == "Change Name" and g["p.1.Pts"] == 1


def test_a_duplicated_or_missing_id_falls_back_to_position():
    assert _row_key([{"entry": 1}, {"entry": 1}]) is None
    assert _row_key([{"entry": 1}, {"entry": None}]) is None
    assert _row_key([{"entry": 1}, {"element": 2}]) is None


def test_tables_keep_their_column_order():
    g = {}
    flatten(g, "t", {"columns": ["entry", "Pts"], "rows": [{"entry": 5, "Pts": 2}]})
    assert g["t.columns"] == ["entry", "Pts"]
    assert g["t.rows.5.Pts"] == 2


def test_nested_values_flatten_and_nan_safe_scalars_survive():
    g = {}
    flatten(g, "x", {"a": {"b": [1, 2]}, "c": None, "d": {}})
    assert g == {"x.a.b": [1, 2], "x.c": None, "x.d": {}}


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._body, self.text = code, body, str(body)

    def json(self):
        return self._body


class _Client:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.urls = resp, exc, []

    def request(self, method, url):
        self.urls.append((method, url))
        if self.exc:
            raise self.exc
        return self.resp


def test_status_and_body_are_frozen_and_query_is_encoded():
    g, c = {}, _Client(_Resp(200, {"v": 1}))
    body = _Api(g, c, "pg")("view", "/api/x", team="Chelsea", clubs=["ARS", "CHE"], skip=None)
    assert body == {"v": 1}
    assert c.urls == [("GET", "/api/x?team=Chelsea&clubs=ARS%2CCHE")]
    assert g == {"api.pg.view.status": 200, "api.pg.view.body.v": 1}


def test_a_failing_route_is_a_figure_not_a_crash():
    g = {}
    assert _Api(g, _Client(_Resp(503, {"detail": "down"})), "pg")("v", "/api/x") is None
    assert g["api.pg.v.status"] == 503 and g["api.pg.v.body.detail"] == "down"
    g = {}
    _Api(g, _Client(exc=RuntimeError("boom")), "pg")("v", "/api/x")
    assert g["api.pg.v.status"] == "error: RuntimeError: boom"


def test_no_writing_route_is_driven():
    """A replay must not write: settings, confirm-XI, dues, pending transfers,
    League Setup and the availability news scan stay out."""
    import inspect
    src = "\n".join(inspect.getsource(fn) for _, fn in PAGES if fn.__name__ != "<lambda>")
    for path in ("/save", "/reset", "confirm-xi", "/dues", "/season", "/pending",
                 "/free-transfers", "/api/setup/", "availability/scan", "/alerts/test"):
        assert path not in src, path


def test_a_composed_name_key_is_not_an_id_but_a_label_is():
    # The Draft Helper keys its board on "Name|Club|Pos"; My Week on labels.
    assert _row_key([{"key": "Bukayo Saka|ARS|M"}, {"key": "Gabriel|ARS|D"}]) is None
    assert _row_key([{"key": "deadline"}, {"key": "opponent"}]) == "key"


def test_the_hub_board_keys_on_its_code_column():
    assert _row_key([{"_code": 223094, "_pid": 411}, {"_code": 1, "_pid": 2}]) == "_code"
