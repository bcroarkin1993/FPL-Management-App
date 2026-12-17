"""Nothing in the app imports Streamlit.

The legacy Streamlit app was removed in Dec 2026, and Streamlit with it. A
module-level `import streamlit` anywhere would break every module that imports
it, transitively (`styled_tables` once took `utils` and `player_pool` down with
it), so a per-file grep is not enough: these tests import every module under
`scripts/` and `api/` in a fresh interpreter with Streamlit made unimportable,
and an AST pass names any file that still mentions it, lazy imports included.
"""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[2]
#: Where an import of Streamlit is looked for (tests included: a test that
#: imports it would need it installed).
TREES = ("api", "scripts", "tests")

_BLOCKED_RUN = textwrap.dedent(r'''
    import importlib, json, pkgutil, sys

    class Block:
        def find_spec(self, name, path=None, target=None):
            if name == "streamlit" or name.startswith("streamlit."):
                raise ImportError("streamlit is blocked in this test")

    sys.meta_path.insert(0, Block())
    import api, scripts

    failures = {}
    for pkg, prefix in ((scripts, "scripts."), (api, "api.")):
        for info in pkgutil.walk_packages(pkg.__path__, prefix):
            try:
                importlib.import_module(info.name)
            except Exception as exc:
                failures[info.name] = "%s: %s" % (type(exc).__name__, exc)
    PROBE
    print(json.dumps(failures))
''')


def _run_blocked(probe: str = "") -> dict:
    code = _BLOCKED_RUN.replace("PROBE", probe)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                         capture_output=True, text=True, timeout=240,
                         env={"PATH": "", "PYTHONPATH": str(ROOT),
                              "FPL_CURRENT_GAMEWEEK": "10",
                              "ROTOWIRE_URL": "https://example.com/x"})
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_every_module_imports_without_streamlit():
    failures = _run_blocked()
    assert failures == {}, (
        "These modules fail to import with Streamlit absent (cache with "
        "`scripts.common.memo`; see which import pulls it in):\n"
        + json.dumps(failures, indent=1))


def test_memoised_api_functions_run_without_streamlit():
    # Importing is half of it: calling a `@memo` function must not reach for
    # Streamlit either.
    probe = textwrap.dedent('''
        from scripts.common.memo import memo
        calls = []

        @memo(ttl=60)
        def f(x):
            calls.append(x)
            return {"x": x}

        assert f(1) == {"x": 1} and f(1) == {"x": 1} and calls == [1]
        assert "streamlit" not in sys.modules, "memo imported streamlit"
    ''')
    assert _run_blocked(probe) == {}


def _py_files():
    yield ROOT / "config.py"
    for tree in TREES:
        for path in sorted((ROOT / tree).rglob("*.py")):
            if "__pycache__" not in path.parts:
                yield path


def test_nothing_imports_streamlit():
    """Any import, at any level: a lazy one inside a function breaks only when
    that function runs, which is the hardest way to find out."""
    offenders = []
    for path in _py_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n == "streamlit" or n.startswith("streamlit.") for n in names):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == [], offenders


def test_no_st_cache_data_decorator():
    # `@memo` is the cache. `@st.cache_data` would need Streamlit back.
    offenders = []
    for path in _py_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    target = dec.func if isinstance(dec, ast.Call) else dec
                    if (isinstance(target, ast.Attribute)
                            and target.attr in ("cache_data", "cache_resource")):
                        offenders.append(f"{path.relative_to(ROOT)}:{node.name}")
    assert offenders == [], offenders
