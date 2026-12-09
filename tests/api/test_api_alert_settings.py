"""The Alert Settings API never returns the webhook, writes only through the
service (whose path tests/conftest.py redirects), and keeps the notifier's
state through a save or a reset."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from api.app import app
from scripts.common import alert_config


def _client():
    return TestClient(app)


def test_the_page_says_whether_a_webhook_exists_but_never_what_it_is(monkeypatch):
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.com/api/webhooks/1/secret")
    r = _client().get("/api/alerts/page")
    assert r.status_code == 200
    assert r.json()["webhook_configured"] is True
    assert "secret" not in r.text


def test_save_keeps_the_notifiers_state_and_cleans_windows():
    alert_config.update_alert_state("ffp", 14)
    body = {"discord": {"mention_user_id": " 123 ", "mention_role_id": ""},
            "deadline_alerts": {"draft": {"enabled": True, "alert_windows": [1, 24, 24, 7]}},
            "data_source_alerts": {"ffp": {"enabled": True}}}
    d = _client().post("/api/alerts/save", json=body).json()
    assert d["deadline_alerts"]["draft"] == {"enabled": True, "alert_windows": [24, 1]}
    assert d["discord"]["mention_user_id"] == "123"
    assert d["alert_state"]["ffp"] == 14


def test_a_mention_that_is_not_an_id_is_refused_before_any_write():
    with patch("scripts.fpl.alert_settings_service.save_settings") as save:
        r = _client().post("/api/alerts/save", json={"discord": {"mention_user_id": "@me"}})
    assert r.status_code == 422 and not save.called


def test_reset_keeps_the_notifiers_state():
    alert_config.update_alert_state("rotowire", 15)
    d = _client().post("/api/alerts/reset").json()
    assert d["deadline_alerts"]["draft"]["enabled"] is False
    assert d["alert_state"]["rotowire"] == 15


def test_a_failed_check_is_reported_as_a_failure_not_as_unpublished():
    with patch("scripts.common.fpl_draft_api.get_current_gameweek", side_effect=RuntimeError("down")):
        d = _client().get("/api/alerts/check/ffp").json()
    assert d["available"] is None and "down" in d["error"]


def test_a_test_send_with_no_webhook_is_a_409_and_posts_nothing():
    with patch("scripts.fpl.alert_settings_service.requests.post") as post:
        r = _client().post("/api/alerts/test", json={"kind": "draft"})
    assert r.status_code == 409 and not post.called


def test_a_test_send_posts_the_message(monkeypatch):
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://hook.example/x")
    with patch("scripts.fpl.alert_settings_service.requests.post", return_value=MagicMock()) as post:
        r = _client().post("/api/alerts/test", json={"kind": "classic", "mention_user_id": "42",
                                                      "alert_windows": [1, 24]})
    assert r.json() == {"sent": True}
    content = post.call_args.kwargs["json"]["content"]
    assert content.startswith("<@42> ") and "[TEST]" in content and "24h, 1h" in content
