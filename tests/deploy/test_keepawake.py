"""deploy/keepawake.sh: disable sleep on AC power only, and fail safe.

Run against a fake `pmset` (KEEPAWAKE_PMSET), so it needs no root and never
touches this Mac's power settings. See docs/design/live-app.md.
"""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "keepawake.sh"

FAKE = r"""#!/bin/bash
D="$(dirname "$0")"
if [[ "$1 $2" == "-g ps" ]]; then cat "$D/ps"; exit; fi
if [[ "$1" == "-g" && $# -eq 1 ]]; then
  [[ -f "$D/sd" ]] && printf ' SleepDisabled\t\t%s\n' "$(cat "$D/sd")"
  echo " sleep 10"; exit
fi
if [[ "$1 $2" == "-a disablesleep" ]]; then
  [[ -f "$D/fail" ]] && exit 1
  echo "$3" > "$D/sd"; echo "$3" >> "$D/writes"; exit
fi
exit 2
"""

AC = "Now drawing from 'AC Power'\n"
BATTERY = "Now drawing from 'Battery Power'\n"


@pytest.fixture
def fake(tmp_path):
    p = tmp_path / "pmset"
    p.write_text(FAKE)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def once(fake, source):
    (fake / "ps").write_text(source)
    env = {**os.environ, "KEEPAWAKE_PMSET": str(fake / "pmset")}
    out = subprocess.run(["bash", str(SCRIPT), "--once"], env=env,
                         capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    state = (fake / "sd").read_text().strip() if (fake / "sd").exists() else None
    return state, out.stdout


def writes(fake):
    return (fake / "writes").read_text().split() if (fake / "writes").exists() else []


def test_ac_disables_sleep_and_battery_restores_it(fake):
    assert once(fake, AC)[0] == "1"
    assert once(fake, BATTERY)[0] == "0"
    assert once(fake, AC)[0] == "1"


def test_writes_only_on_a_change(fake):
    once(fake, AC)
    once(fake, AC)
    once(fake, AC)
    assert writes(fake) == ["1"]


def test_an_unreadable_power_source_lets_the_mac_sleep(fake):
    once(fake, AC)
    state, log = once(fake, "something unexpected\n")
    assert state == "0" and "power=unknown" in log


def test_a_failed_pmset_is_logged_not_hidden(fake):
    (fake / "fail").touch()
    state, log = once(fake, AC)
    assert state is None and "FAILED" in log
