"""No test can write the developer's alert_settings.json or post to Discord."""

import os
from pathlib import Path

import pytest
import requests

from scripts.common import alert_config


def _real():
    return Path(alert_config.__file__).resolve().parents[2] / "alert_settings.json"


def test_the_alert_settings_path_is_a_scratch_file():
    assert alert_config._find_config_path() != _real()


def test_a_save_lands_in_the_scratch_copy():
    real = _real()
    before = real.read_bytes() if real.exists() else None
    alert_config.save_settings(dict(alert_config.DEFAULT_SETTINGS))
    assert (real.read_bytes() if real.exists() else None) == before


def test_the_real_webhook_is_not_loaded():
    import config  # noqa: F401  -- runs load_dotenv
    assert os.getenv("DISCORD_WEBHOOK_URL") == ""


def test_a_post_to_discord_is_refused_before_it_leaves():
    with pytest.raises(AssertionError, match="Discord"):
        requests.post("https://discord.com/api/webhooks/0/guard", json={"content": "x"}, timeout=1)


def test_the_credential_and_logs_are_scratch_files():
    from scripts.common import classic_squad, fpl_auth, lineup_confirm
    root = Path(fpl_auth.__file__).resolve().parents[2]
    assert fpl_auth.AUTH_FILE != root / ".fpl_auth.json"
    assert classic_squad.PENDING_FILE.parent != root
    assert lineup_confirm.CONFIRM_FILE.parent != root


def test_the_wrapped_archives_are_scratch_folders():
    from scripts.common import wrapped_archive
    root = Path(wrapped_archive.__file__).resolve().parents[2]
    assert wrapped_archive._archive_dir() != root / "archive" / "league_wrapped"
    assert wrapped_archive._team_archive_root() != root / "archive" / "team_wrapped"
