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
SERVICES = ["scripts/classic/home_service.py", "scripts/classic/week_service.py"]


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
