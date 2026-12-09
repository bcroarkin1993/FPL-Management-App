"""The legacy app's "open this page in the new app" links must all land.

main.NEW_APP_ROUTES is the legacy side; web/src/lib/pages.ts (the React
sidebar) and web/src/App.tsx (its routes) are the new side. A page renamed or
moved on either side fails here rather than leaving a dead link."""

import re
from pathlib import Path

import main

WEB = Path(main.__file__).resolve().parent / "web" / "src"


def _norm(s: str) -> str:
    return " ".join(s.split())


def _pages_ts():
    text = (WEB / "lib" / "pages.ts").read_text()
    out = {}
    for block in re.split(r'\n  \{\n    key:', text)[1:]:
        section = re.search(r'label: "([^"]+)"', block).group(1)
        out[_norm(section)] = {_norm(f"{icon} {label}"): path for icon, label, path in
                               re.findall(r'\{ icon: "([^"]+)", label: "([^"]+)", path: "([^"]+)" \}', block)}
    return out


def test_every_legacy_page_has_a_new_route():
    for section, pages in main.SECTIONS.items():
        for page in pages:
            assert page in main.NEW_APP_ROUTES.get(section, {}), f"{section} / {page} has no new-app route"


def test_the_routes_agree_with_the_react_sidebar():
    ts = _pages_ts()
    for section, pages in main.NEW_APP_ROUTES.items():
        for page, path in pages.items():
            assert ts[_norm(section)][_norm(page)] == path, f"{section} / {page}"


def test_every_route_exists_in_the_react_router():
    app = (WEB / "App.tsx").read_text()
    routes = set(re.findall(r'<Route path="([^"]+)"', app))
    for pages in main.NEW_APP_ROUTES.values():
        for path in pages.values():
            assert path in routes, path
