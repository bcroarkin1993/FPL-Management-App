"""Nothing the new app runs may import legacy Streamlit code.

The legacy app is removed after GW17 (see docs/design/react-migration.md). Two
kinds of code go with it:

- **Legacy modules**: every page module that defines a ``show_*_page``, and
  every other module under ``scripts/{classic,draft,fpl}`` that imports
  Streamlit (the My Week strips, Gameweek Fixtures' club section, Projected
  Lineups).
- **Render functions inside ``scripts/common``**, listed in `RENDER` below. The
  modules that hold them also hold logic the API uses, so the functions are
  deleted in place rather than moved, and `RENDER` is that deletion's checklist.

Anything outside that set reaching into it breaks on deletion day. Three things
did when this guard was written:
- `api/routers/waivers.py` read its hold and view options from `draft.waiver_wire`.
- `common/season_odds.py` and `draft/trade_service.py` borrowed functions the
  pages re-exported.
- `draft/waiver_core.py` re-exported `render_styled_table` and `render_ffp_status`.

Static, so a lazy import inside a function counts too.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Modules that may import legacy code because they are deleted with it: the
#: legacy entry point, and the golden harness's render captures.
DELETED_WITH_LEGACY = {"main", "scripts.golden.figures"}

#: Every render function in scripts/common, by module. Phase B deletes exactly
#: these (and `lazy_streamlit`, and `memo`'s Streamlit branch).
RENDER = {
    "styled_tables": {"render_styled_table"},
    "luck_analysis": {"format_streak_html", "render_luck_adjusted_table",
                      "render_standings_table"},
    "season_odds": {"_render", "render_odds", "render_draft_season_odds",
                    "render_classic_h2h_season_odds", "render_classic_points_season_odds"},
    "error_helpers": {"show_api_error", "page_error_boundary"},
    "fixture_helpers": {"style_fixture_difficulty", "render_key_differentials"},
    "scraping": {"render_ffp_status"},
    "week_render": {"ActionButton", "alert_row", "week_card_html", "item_card",
                    "render_actions", "render_checks"},
    "bench_analysis": {"_stat_card", "render_bench_analysis",
                       "render_league_bench_analysis"},
    "team_analysis_helpers": {"render_best_clubs_section", "render_season_best_11",
                              "render_team_mvp", "render_season_highlights"},
}

_ST_USE = re.compile(r"\bst\.|session_state|components\.html")


def _modules():
    for base in ("api", "scripts"):
        for path in (ROOT / base).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            yield ".".join(path.relative_to(ROOT).with_suffix("").parts), path


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module, node.lineno
            for a in node.names:
                yield f"{node.module}.{a.name}", node.lineno


def _imports_streamlit(path):
    return any(name == "streamlit" or name.startswith("streamlit.")
               or name == "scripts.common.lazy_streamlit.st"
               for name, _ in _imports(path))


def _legacy_modules():
    out = set()
    for mod, path in _modules():
        tree = ast.parse(path.read_text())
        if any(isinstance(n, ast.FunctionDef) and n.name.startswith("show_")
               and n.name.endswith("_page") for n in tree.body):
            out.add(mod)
        elif mod.split(".")[:2] in (["scripts", "classic"], ["scripts", "draft"],
                                    ["scripts", "fpl"]) and _imports_streamlit(path):
            out.add(mod)
    return out


def _body_without_docstring(fn):
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(
            getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    return "\n".join(ast.unparse(n) for n in body)


def test_the_legacy_set_is_found():
    legacy = _legacy_modules()
    # A guard whose set came back empty would pass vacuously.
    assert {"scripts.draft.waiver_wire", "scripts.fpl.player_projections",
            "scripts.classic.transfers", "scripts.classic.my_week",
            "scripts.fpl.fixtures"} <= legacy
    assert len(legacy) >= 30


def _used_outside(path, name, allowed):
    """Is ``name`` referenced anywhere in ``path`` outside the functions in
    ``allowed`` (and outside import statements)?"""
    tree = ast.parse(path.read_text())
    inside = set()
    for fn in tree.body:
        if isinstance(fn, (ast.FunctionDef, ast.ClassDef)) and fn.name in allowed:
            inside |= {id(n) for n in ast.walk(fn)}
    return any(isinstance(n, ast.Name) and n.id == name and id(n) not in inside
               for n in ast.walk(tree))


def test_no_surviving_module_imports_legacy_code():
    legacy = _legacy_modules()
    render = {}
    for m, names in RENDER.items():
        for n in names:
            render[f"scripts.common.{m}.{n}"] = n
            # `utils` star-imports these modules, so the names exist there too.
            render[f"scripts.common.utils.{n}"] = n
    offenders = []
    for mod, path in _modules():
        if mod in legacy or mod in DELETED_WITH_LEGACY or mod == "scripts.common.utils":
            continue
        own = mod.rsplit(".", 1)[-1] if mod.startswith("scripts.common.") else None
        for name, line in _imports(path):
            if name in legacy:
                offenders.append(f"{path.relative_to(ROOT)}:{line} imports {name}")
            elif name in render:
                # A mixed common module may import a render helper for its own
                # render functions only; it goes when they do.
                if own in RENDER and not _used_outside(path, render[name], RENDER[own]):
                    continue
                offenders.append(f"{path.relative_to(ROOT)}:{line} imports {name}")
    assert not offenders, (
        "These modules outlive the legacy app but import legacy code "
        "(move what they need into a service):\n  " + "\n  ".join(offenders))


def test_every_render_function_in_common_is_listed():
    """A new function that draws through Streamlit must join `RENDER`, or the
    deletion's checklist is silently short."""
    unlisted = []
    for module, names in RENDER.items():
        tree = ast.parse((ROOT / "scripts" / "common" / f"{module}.py").read_text())
        for fn in tree.body:
            if isinstance(fn, (ast.FunctionDef, ast.ClassDef)) and fn.name not in names \
                    and _ST_USE.search(_body_without_docstring(fn)):
                unlisted.append(f"{module}.{fn.name}")
    assert not unlisted, f"Streamlit-drawing functions missing from RENDER: {unlisted}"


def test_every_listed_render_function_exists():
    """The checklist names real functions (an edit that renames one updates it)."""
    missing = []
    for module, names in RENDER.items():
        tree = ast.parse((ROOT / "scripts" / "common" / f"{module}.py").read_text())
        defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        missing += [f"{module}.{n}" for n in sorted(names - defined)]
    assert not missing, missing
