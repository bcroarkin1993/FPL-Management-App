"""Classic Home's services compute and never render.

Both frontends call them: the legacy Streamlit page and the React app through
FastAPI. A `st.` call in one would either do nothing (under the API) or render
in the wrong place (under Streamlit), and an `import streamlit` would tie the
API to the framework being retired. Checked on each module's own source, since
`week_service` still reaches three page modules that import Streamlit until
their own waves extract them.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SERVICES = ["scripts/classic/home_service.py", "scripts/classic/week_service.py",
            "scripts/draft/home_service.py", "scripts/draft/week_service.py",
            "scripts/fpl/projections_service.py", "scripts/draft/waiver_service.py",
            "scripts/draft/trade_service.py",
            "scripts/draft/draft_helper_service.py",
            "scripts/draft/fixture_service.py",
            "scripts/classic/fixture_service.py",
            "scripts/classic/transfers_service.py",
            "scripts/classic/free_hit_service.py",
            "scripts/classic/wildcard_service.py",
            "scripts/classic/chip_service.py",
            "scripts/classic/initial_squad_service.py",
            "scripts/fpl/fixtures_service.py",
            "scripts/fpl/player_stats_service.py",
            "scripts/fpl/lineups_service.py",
            "scripts/fpl/availability_service.py", "scripts/fpl/price_changes_service.py",
            "scripts/fpl/gameweek_review_service.py",
            "scripts/draft/team_analysis_service.py", "scripts/classic/team_analysis_service.py",
            "scripts/draft/league_analysis_service.py",
            "scripts/classic/league_analysis_service.py",
            "scripts/draft/commish_service.py",
            "scripts/fpl/alert_settings_service.py",
            "scripts/fpl/league_setup_service.py",
            "scripts/fpl/app_home_service.py",
            "scripts/draft/wrapped_service.py"]


@pytest.mark.parametrize("path", SERVICES)
def test_no_streamlit_in_the_service_itself(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            offenders += [a.name for a in node.names if a.name.startswith("streamlit")]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("streamlit") or node.module.endswith("lazy_streamlit"):
                offenders.append(node.module)
        elif isinstance(node, ast.Name) and node.id == "st":
            offenders.append("st (line %d)" % node.lineno)
    assert offenders == [], offenders


def test_two_teams_with_one_name_stay_two_lines():
    """Two "Change Name" squads were drawn as one line and pooled as one
    manager in the sigma sample, because histories were keyed on the name."""
    import pandas as pd
    from scripts.classic.home_service import unique_team_labels

    df = pd.DataFrame({"entry_id": [1, 2, 3],
                       "Team": ["Change Name", "Change Name", "Narlos"],
                       "Manager": ["Edries Omar", "Dirty Jackman", "Carlos"]})
    labels = unique_team_labels(df)
    assert labels == {1: "Change Name (Edries Omar)",
                      2: "Change Name (Dirty Jackman)", 3: "Narlos"}
    assert len(set(labels.values())) == 3
