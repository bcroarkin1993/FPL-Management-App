"""No test can write the developer's league_settings.json."""

from pathlib import Path

from scripts.common import league_config


def test_the_settings_path_is_a_scratch_file():
    real = Path(league_config.__file__).resolve().parents[2] / "league_settings.json"
    assert league_config._find_config_path() != real


def test_a_save_lands_in_the_scratch_copy():
    before = real_bytes()
    league_config.save_settings({"draft": {"commish_seasons": {"guard": {}}}})
    assert real_bytes() == before


def real_bytes():
    real = Path(league_config.__file__).resolve().parents[2] / "league_settings.json"
    return real.read_bytes() if real.exists() else None
