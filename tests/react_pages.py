"""The React app's page table, read from `web/src/lib/pages.ts`.

`route_for` mirrors `routeFor` there: a week-check row's `section` / `page`
labels become a link through it, so a label that does not resolve is a row
whose Open link silently disappears. Tests that once checked these labels
against the legacy `main.SECTIONS` check them here instead.
"""

import re
from pathlib import Path

PAGES_TS = Path(__file__).resolve().parents[1] / "web" / "src" / "lib" / "pages.ts"


def _norm(s: str) -> str:
    return " ".join(s.split())


def react_sections() -> dict:
    """``{section label: {"<icon> <label>": path}}``, labels whitespace-normalised."""
    text = PAGES_TS.read_text()
    out = {}
    for block in re.split(r'\n  \{\n    key:', text)[1:]:
        section = re.search(r'label: "([^"]+)"', block).group(1)
        out[_norm(section)] = {
            _norm(f"{icon} {label}"): path for icon, label, path in re.findall(
                r'\{ icon: "([^"]+)", label: "([^"]+)", path: "([^"]+)" \}', block)}
    return out


def route_for(section_label: str, page_label: str):
    return react_sections().get(_norm(section_label), {}).get(_norm(page_label))
