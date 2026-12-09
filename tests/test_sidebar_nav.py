"""The grouped sidebar must reach every page, once.

web/src/lib/pages.ts keeps SECTIONS (the registry that mirrors the legacy
app) and builds the sidebar from separate groups. A page added to one and
not the other would be unreachable from the menu, or listed twice."""

import re
from collections import Counter
from pathlib import Path

PAGES_TS = Path(__file__).resolve().parents[1] / "web" / "src" / "lib" / "pages.ts"
PATH = r'path: "([^"]+)"'


def _split():
    text = PAGES_TS.read_text()
    registry = text[text.index("export const SECTIONS"):text.index("export function routeFor")]
    sidebar = text[text.index("// ------------------------------------------------------------------ sidebar"):]
    sidebar = sidebar[:sidebar.index("export function navFor")]
    return re.findall(PATH, registry), re.findall(PATH, sidebar)


def test_every_page_is_in_the_sidebar_exactly_once():
    registry, sidebar = _split()
    counts = Counter(sidebar)
    assert sorted(set(registry)) == sorted(counts), (set(registry) ^ set(counts))
    assert all(n == 1 for n in counts.values()), [p for p, n in counts.items() if n > 1]
