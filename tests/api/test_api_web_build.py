"""The live copy serves the React build from the API (``FPL_WEB_DIST``).

Under ``./app`` Vite serves the web, so none of this runs there; these pin what
the live app (``deploy/live.sh``) depends on: client routes get ``index.html``,
an unknown API path stays a JSON 404, and nothing outside the build is served.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import create_app


@pytest.fixture
def dist(tmp_path):
    d = tmp_path / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text("<!doctype html><div id=root>INDEX</div>")
    (d / "assets" / "app-abc123.js").write_text("console.log('app')")
    (d / "favicon.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("outside the build")
    return d


@pytest.fixture
def client(dist, monkeypatch):
    monkeypatch.setenv("FPL_WEB_DIST", str(dist))
    with TestClient(create_app()) as c:
        yield c


def test_client_routes_get_index(client):
    for path in ("/", "/classic/transfers", "/projections/player/123"):
        r = client.get(path)
        assert r.status_code == 200 and "INDEX" in r.text, path


def test_assets_and_root_files_are_served(client):
    assert client.get("/assets/app-abc123.js").text == "console.log('app')"
    assert client.get("/favicon.svg").text == "<svg/>"


def test_api_still_answers_and_unknown_api_is_json_404(client):
    assert client.get("/api/ready").json() == {"ok": True}
    r = client.get("/api/no-such-route")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")


def test_nothing_outside_the_build_is_served(client):
    r = client.get("/../secret.txt")
    assert "outside the build" not in r.text
    r = client.get("/%2e%2e/secret.txt")
    assert "outside the build" not in r.text


def test_without_the_variable_no_web_is_served(monkeypatch):
    monkeypatch.delenv("FPL_WEB_DIST", raising=False)
    with TestClient(create_app()) as c:
        assert c.get("/").status_code == 404


def test_a_build_without_index_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_WEB_DIST", str(tmp_path))
    with pytest.raises(RuntimeError):
        create_app()


# ── offline shell (web/public/sw.js; docs/design/live-app.md) ────────────────

def test_service_worker_is_served_as_javascript_and_never_cached(dist, monkeypatch):
    (dist / "sw.js").write_text("self.addEventListener('fetch', () => {});")
    (dist / "sw-assets.json").write_text('{"build": "x", "assets": ["/assets/app-abc123.js"]}')
    monkeypatch.setenv("FPL_WEB_DIST", str(dist))
    with TestClient(create_app()) as c:
        r = c.get("/sw.js")
        assert r.status_code == 200 and "addEventListener" in r.text
        # A browser refuses to register a worker served as anything else.
        assert "javascript" in r.headers["content-type"]
        # no-store, so a changed worker is picked up on the next load.
        assert r.headers["cache-control"] == "no-store"
        assert c.get("/sw-assets.json").json()["assets"] == ["/assets/app-abc123.js"]


def test_the_real_build_lists_only_files_it_contains():
    """`vite build` writes sw-assets.json for the worker to precache: every
    listed file must exist, or the install fetches a 404 (index.html, really)."""
    import json
    from pathlib import Path

    dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    listing = dist / "sw-assets.json"
    if not listing.is_file():
        pytest.skip("web/dist not built (./app check builds it)")
    assets = json.loads(listing.read_text())["assets"]
    assert assets, "sw-assets.json lists no assets"
    assert any(a.endswith(".js") for a in assets)
    for a in assets:
        assert a.startswith("/assets/") and not a.endswith(".map"), a
        assert (dist / a.lstrip("/")).is_file(), a
    assert (dist / "sw.js").is_file()
