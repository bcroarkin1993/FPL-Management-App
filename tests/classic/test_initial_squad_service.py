"""The Initial Squad pool: every input describes the opening week, injury
news is whole words, bench fodder must be available, and a feed for another
week is a note rather than an outage."""

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from scripts.classic import initial_squad_service as svc


def _pool():
    return pd.DataFrame({
        "Player": ["A", "B", "C", "D"], "Position": ["M", "M", "D", "D"],
        "Price": [8.0, 8.0, 4.0, 4.0], "chance_of_playing_next_round": [None, None, None, 0],
        "news": ["Has joined Southampton", "Knee injury - out", "", "Has joined PSG"],
        "status": ["a", "i", "a", "u"]})


def test_news_is_whole_words_and_fodder_must_be_available():
    kept = svc._apply_eligibility_filters(_pool(), exclude_dead_weight=False)
    assert kept["Player"].tolist() == ["A", "C"]


def test_a_feed_for_another_week_is_a_yellow_note_not_a_red_outage():
    row = svc._source_status_row("FFP", "x", 500, None, ok=True, note="published for GW2, not GW1")
    assert row["Status"].startswith("🟡")


def test_every_input_reads_the_opening_week_mid_season():
    calls = {}
    feed = SimpleNamespace(df=pd.DataFrame(), gameweek=2, updated=None,
                           is_stale=lambda gw: gw != 2)

    def grid(weeks=6, start_gw=None):
        calls.setdefault("fixtures", []).append(start_gw)
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)

    def ffp(gameweek=None):
        calls["ffp"] = gameweek
        return feed

    with patch.object(svc, "get_current_gameweek", return_value=14), \
         patch.object(svc, "get_classic_bootstrap_static", return_value={"elements": [], "teams": []}), \
         patch.object(svc, "get_rotowire_player_projections", return_value=pd.DataFrame()), \
         patch.object(svc, "get_rotowire_season_rankings", return_value=pd.DataFrame()), \
         patch.object(svc, "get_ffp_feed", side_effect=ffp), \
         patch.object(svc, "get_fixture_difficulty_grid", side_effect=grid):
        res = svc.build(season_url="x", gw1_url="y")
    assert calls["ffp"] == svc.OPENING_GW and calls["fixtures"] == [svc.OPENING_GW]
    assert "GW14" in res["messages"][0][1] and "Wildcard Optimizer" in res["messages"][0][1]
