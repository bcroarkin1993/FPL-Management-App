"""Nothing the new app runs may import a legacy Streamlit page.

The legacy app is removed after GW17 (see docs/design/react-migration.md). Every
page module that defines a ``show_*_page`` goes with it, so anything outside that
set reaching into one -- a router borrowing a constant, a service borrowing a
helper -- breaks on deletion day. Two did: `api/routers/waivers.py` read the
hold/view options from `draft.waiver_wire`, and `common/season_odds.py` and
`draft/trade_service.py` borrowed functions the pages re-exported.

Static, so a lazy import inside a function counts too. Each module imports
directly, so checking direct imports of every non-legacy module covers the
transitive case.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Modules that may import legacy pages because they are deleted with them:
#: the legacy entry point, and the golden harness's render captures.
DELETED_WITH_LEGACY = {"main", "scripts.golden.figures"}


def _modules():
    for base in ("api", "scripts"):
        for path in (ROOT / base).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            yield ".".join(path.relative_to(ROOT).with_suffix("").parts), path


def _legacy_pages():
    out = set()
    for mod, path in _modules():
        tree = ast.parse(path.read_text())
        if any(isinstance(n, ast.FunctionDef) and n.name.startswith("show_")
               and n.name.endswith("_page") for n in tree.body):
            out.add(mod)
    return out


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module, node.lineno
            for a in node.names:
                yield f"{node.module}.{a.name}", node.lineno


def test_the_legacy_set_is_found():
    legacy = _legacy_pages()
    # A guard whose set came back empty would pass vacuously.
    assert {"scripts.draft.waiver_wire", "scripts.fpl.player_projections",
            "scripts.classic.transfers"} <= legacy
    assert len(legacy) >= 25


def test_no_surviving_module_imports_a_legacy_page():
    legacy = _legacy_pages()
    offenders = []
    for mod, path in _modules():
        if mod in legacy or mod in DELETED_WITH_LEGACY:
            continue
        for name, line in _imports(path):
            if name in legacy:
                offenders.append(f"{path.relative_to(ROOT)}:{line} imports {name}")
    assert not offenders, (
        "These modules outlive the legacy app but import a legacy page "
        "(move what they need into a service):\n  " + "\n  ".join(offenders))
