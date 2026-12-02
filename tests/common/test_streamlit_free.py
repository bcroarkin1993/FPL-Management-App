"""`scripts/common/` must import, and compute, with Streamlit absent.

That is Phase 1 of the React migration: the FastAPI layer calls the same shared
modules the legacy app does, and at cutover Streamlit is uninstalled. A single
module-level `import streamlit` breaks that for every module that imports it,
transitively. `styled_tables` alone once took `utils` and `player_pool` down
with it, so a per-file grep is not enough. These tests import the real
modules in a fresh interpreter with Streamlit made unimportable.
"""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMON = ROOT / "scripts" / "common"

_BLOCKED_RUN = textwrap.dedent(r'''
    import importlib, json, pkgutil, sys

    class Block:
        def find_spec(self, name, path=None, target=None):
            if name == "streamlit" or name.startswith("streamlit."):
                raise ImportError("streamlit is blocked in this test")

    sys.meta_path.insert(0, Block())
    import scripts.common as common

    failures = {}
    for info in pkgutil.iter_modules(common.__path__, "scripts.common."):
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


def test_every_shared_module_imports_without_streamlit():
    failures = _run_blocked()
    assert failures == {}, (
        "These scripts/common modules need Streamlit to import. Render through "
        "`from scripts.common.lazy_streamlit import st`, cache with "
        "`scripts.common.memo`, and see which import pulls it in transitively:\n"
        + json.dumps(failures, indent=1))


def test_memoised_api_functions_run_without_streamlit():
    # Importing is half of it: calling a `@memo` function must not reach for
    # Streamlit either. `memo` itself only asks whether a run exists.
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


def test_no_module_level_streamlit_import_in_common():
    # The structural half of the same rule, which names the file directly.
    offenders = []
    for path in sorted(COMMON.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:                      # module level only
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n == "streamlit" or n.startswith("streamlit.") for n in names):
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], offenders


def test_no_st_cache_data_decorator_in_common():
    # `@memo` is the shared layer's cache. A new `@st.cache_data` would tie that
    # function, and everything calling it, to Streamlit again.
    offenders = []
    for path in sorted(COMMON.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    target = dec.func if isinstance(dec, ast.Call) else dec
                    if (isinstance(target, ast.Attribute)
                            and target.attr in ("cache_data", "cache_resource")):
                        offenders.append(f"{path.name}:{node.name}")
    assert offenders == [], offenders


def test_the_lazy_proxy_can_be_patched_attribute_by_attribute():
    # Page tests patch `<module>.st.markdown`; the proxy must accept that and
    # fall back to Streamlit once the patch is undone.
    from unittest import mock

    import streamlit
    from scripts.common import styled_tables

    with mock.patch("scripts.common.styled_tables.st.markdown") as fake:
        styled_tables.st.markdown("x")
        fake.assert_called_once_with("x")
    assert styled_tables.st.markdown is streamlit.markdown
