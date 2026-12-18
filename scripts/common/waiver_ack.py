# scripts/common/waiver_ack.py
#
# "I've entered my waiver claims" -- the switch that stops the Draft waiver
# reminders for a gameweek.
#
# WHY A MANUAL SWITCH
# -------------------
# FPL does list a manager's pending claims (`api/draft/entry/{id}/transactions`,
# key `waivers`), but only behind the Premier League's OIDC login: an 8-hour
# access token and a rotating refresh token, on a site behind bot protection.
# The notifier runs in GitHub Actions and cannot keep such a credential alive
# (checked 2026-12-18; see docs/design/alerts.md). So the manager says so: the
# app's "Claims entered" button writes a repository Actions variable, and the
# notifier reads it as `WAIVER_ACK`.
#
# WHY A REPOSITORY VARIABLE
# -------------------------
# The app runs on the manager's machine and the notifier runs in Actions; the
# variable is the one place both can reach that is not a commit to this public
# repo. Its value is only "<season>:<gameweek>", e.g. "2026/27:17".

import os
import re
import shutil
import subprocess
from typing import Optional, Tuple

import requests

from scripts.common.alert_config import current_season

VARIABLE = "WAIVER_ACK"
_API = "https://api.github.com"
_TIMEOUT = 10


def ack_value(gameweek: int, season: Optional[str] = None) -> str:
    return f"{season or current_season()}:{int(gameweek)}"


def is_acked(value: Optional[str], gameweek: int, season: Optional[str] = None) -> bool:
    """True only for an acknowledgement of exactly this season's `gameweek`.

    Last week's (or last season's GW N) acknowledgement must not silence this
    week's reminders, so anything else -- including an unreadable value -- is
    not an acknowledgement."""
    return bool(value) and value.strip() == ack_value(gameweek, season)


# ---------------------------------------------------------------------------
# Talking to GitHub (the app side)
# ---------------------------------------------------------------------------

def _repo() -> Optional[str]:
    """owner/name of this repo: FPL_ALERTS_REPO, else the `origin` remote."""
    env = os.getenv("FPL_ALERTS_REPO") or os.getenv("GITHUB_REPOSITORY")
    if env:
        return env.strip()
    try:
        url = subprocess.run(
            ["git", "remote", "get-url", "origin"], capture_output=True, text=True,
            timeout=5, cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", url)
    return m.group(1) if m else None


def _token() -> Tuple[Optional[str], str]:
    """(token, where it came from). GITHUB_ALERTS_TOKEN, else the gh CLI's login."""
    token = os.getenv("GITHUB_ALERTS_TOKEN")
    if token:
        return token.strip(), "GITHUB_ALERTS_TOKEN"
    if shutil.which("gh"):
        try:
            out = subprocess.run(["gh", "auth", "token"], capture_output=True,
                                 text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip(), "gh CLI"
        except (OSError, subprocess.SubprocessError):
            pass
    return None, ""


_NOT_CONFIGURED = ("No GitHub credential to record this with. Add GITHUB_ALERTS_TOKEN "
                   "to .env (a fine-grained token for this repo with Variables: Read "
                   "and write), or log in with the gh CLI.")


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}


def _context():
    repo = _repo()
    token, _source = _token()
    if not repo:
        return None, None, "Could not tell which GitHub repo the notifier runs in (set FPL_ALERTS_REPO)."
    if not token:
        return None, None, _NOT_CONFIGURED
    return repo, token, ""


def _explain(resp) -> str:
    if resp.status_code in (401, 403):
        return ("GitHub refused the credential (HTTP %d). It needs Variables: Read and "
                "write on this repo." % resp.status_code)
    return "GitHub answered HTTP %d." % resp.status_code


def read_ack() -> Tuple[Optional[str], str]:
    """(value or None, error). A missing variable is (None, ""), not an error."""
    repo, token, err = _context()
    if err:
        return None, err
    try:
        r = requests.get(f"{_API}/repos/{repo}/actions/variables/{VARIABLE}",
                         headers=_headers(token), timeout=_TIMEOUT)
    except requests.RequestException as e:
        return None, f"Could not reach GitHub ({e.__class__.__name__})."
    if r.status_code == 404:
        return None, ""
    if r.status_code != 200:
        return None, _explain(r)
    return (r.json() or {}).get("value"), ""


def write_ack(gameweek: int, season: Optional[str] = None) -> Tuple[bool, str]:
    """Record the acknowledgement. (ok, error)."""
    repo, token, err = _context()
    if err:
        return False, err
    body = {"name": VARIABLE, "value": ack_value(gameweek, season)}
    url = f"{_API}/repos/{repo}/actions/variables"
    try:
        r = requests.patch(f"{url}/{VARIABLE}", json=body, headers=_headers(token),
                           timeout=_TIMEOUT)
        if r.status_code == 404:   # first ever acknowledgement: create it
            r = requests.post(url, json=body, headers=_headers(token), timeout=_TIMEOUT)
    except requests.RequestException as e:
        return False, f"Could not reach GitHub ({e.__class__.__name__})."
    if r.status_code in (201, 204):
        return True, ""
    return False, _explain(r)


def clear_ack() -> Tuple[bool, str]:
    """Undo. (ok, error); an already-absent variable is ok."""
    repo, token, err = _context()
    if err:
        return False, err
    try:
        r = requests.delete(f"{_API}/repos/{repo}/actions/variables/{VARIABLE}",
                            headers=_headers(token), timeout=_TIMEOUT)
    except requests.RequestException as e:
        return False, f"Could not reach GitHub ({e.__class__.__name__})."
    if r.status_code in (204, 404):
        return True, ""
    return False, _explain(r)
