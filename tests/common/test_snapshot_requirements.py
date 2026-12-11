"""The snapshot workflow installs requirements-snapshot.txt, not the whole app.

GW14's pre-deadline snapshot was lost when a pin conflict among the API's
packages failed every collector run for 36 hours. The slim file removes those
packages from the job, so two things must hold: its pins never drift from
requirements.txt, and it covers every third-party package the collector imports.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Import name -> distribution name, where they differ.
_DIST = {"bs4": "beautifulsoup4", "dotenv": "python-dotenv"}


def _pins(path):
    out = {}
    for line in (ROOT / path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, version = line.partition("==")
            assert version, f"{path}: {line!r} is not pinned"
            out[name.lower()] = version
    return out


def test_slim_pins_match_the_main_requirements():
    full, slim = _pins("requirements.txt"), _pins("requirements-snapshot.txt")
    for name, version in slim.items():
        assert full.get(name) == version, (
            f"requirements-snapshot.txt pins {name}=={version}, "
            f"requirements.txt has {full.get(name)}")


def test_workflow_installs_the_slim_file():
    wf = (ROOT / ".github/workflows/projection-snapshots.yml").read_text()
    assert "pip install -r requirements-snapshot.txt" in wf
    assert "pip install -r requirements.txt" not in wf


def test_slim_file_covers_every_collector_import():
    # A fresh interpreter, so modules other tests loaded cannot hide one.
    code = (
        "import sys, json; sys.path.insert(0, %r)\n"
        "import scripts.common.projection_snapshot\n"
        "import scripts.common.ffp_archive, scripts.common.data_validation\n"
        "print(json.dumps([m.__file__ for m in list(sys.modules.values())"
        " if getattr(m, '__file__', None)]))" % str(ROOT)
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True,
                         text=True, check=True).stdout
    import json
    files = [Path(f) for f in json.loads(out)]
    ours = [f for f in files if ROOT in f.parents and "venv" not in f.parts]
    third_party = set()
    for f in ours:
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                if top not in sys.stdlib_module_names and top not in ("scripts", "config"):
                    third_party.add(top)
    slim = _pins("requirements-snapshot.txt")
    missing = sorted(t for t in third_party if _DIST.get(t, t).lower() not in slim)
    assert not missing, f"collector imports {missing}, absent from requirements-snapshot.txt"
