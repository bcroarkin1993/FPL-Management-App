"""Gameweek Fixtures, computed: the fixture range, the per-club and per-match
tables, the average-difficulty summary, the day-by-day schedule and the next
deadlines, as data.

``scripts/fpl/fixtures.py`` renders from this module, as does the React app
through ``api/routers/fixtures.py``; the golden harness freezes the legacy
page as it renders (``figures.fixtures_figures``).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

import config
from scripts.common.cache import cached_api_call

try:
    from zoneinfo import ZoneInfo
    _TZ = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - zoneinfo ships with 3.9+
    _TZ = None


# ---------- FPL helpers ----------
def teams_reference() -> Tuple[pd.DataFrame, dict, dict]:
    data = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=30).json()
    teams_df = pd.DataFrame(data.get("teams", []))[["id", "name", "short_name"]].rename(
        columns={"name": "Team", "short_name": "Short"}
    )
    id_to_team = dict(zip(teams_df["id"], teams_df["Team"]))
    id_to_short = dict(zip(teams_df["id"], teams_df["Short"]))
    return teams_df, id_to_team, id_to_short


def to_est_dt(utc_iso: str):
    if not utc_iso:
        return None
    try:
        dt_utc = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
        return dt_utc.astimezone(_TZ) if _TZ else dt_utc
    except Exception:
        return None


def fetch_fixtures_range(start_gw: int, end_gw: int) -> pd.DataFrame:
    current_gw = config.CURRENT_GAMEWEEK
    all_rows = []
    for gw in range(start_gw, end_gw + 1):
        # Permanent cache for finished GWs; short TTL for current/future
        is_finished = gw < current_gw
        cache_ttl = None if is_finished else 300

        def _fetch(g=gw):
            url = f"https://fantasy.premierleague.com/api/fixtures/?event={g}"
            return requests.get(url, timeout=30).json()

        rows = cached_api_call(f"fixtures:{gw}", _fetch, ttl=cache_ttl)
        if rows:
            for r in rows:
                r["event"] = r.get("event", gw)
            all_rows.extend(rows)
    df = pd.DataFrame(all_rows)
    if df.empty:
        return df
    df["KickoffDT"] = df.get("kickoff_time", pd.Series([None] * len(df))).apply(to_est_dt)
    return df


def _flatten_fixtures(fixtures_raw):
    """A flat list of match dicts from a list, or a {gw: [matches]} dict."""
    if isinstance(fixtures_raw, dict):
        flat = []
        for gw, matches in fixtures_raw.items():
            if not isinstance(matches, list):
                continue
            for m in matches:
                if isinstance(m, dict):
                    mm = dict(m)
                    try:
                        mm["_gw"] = int(gw)
                    except Exception:
                        mm["_gw"] = m.get("event")
                    flat.append(mm)
        return flat
    elif isinstance(fixtures_raw, list):
        return [m for m in fixtures_raw if isinstance(m, dict)]
    return []


def next_upcoming_kickoff_utc(fixtures_raw):
    """The earliest upcoming kickoff (UTC), or None."""
    matches = _flatten_fixtures(fixtures_raw)
    now = datetime.now(timezone.utc)
    upcoming_times = []
    for m in matches:
        if m.get("finished") is True:
            continue
        ko = m.get("kickoff_time")
        if not ko:
            continue
        try:
            ko_dt = datetime.fromisoformat(ko.replace("Z", "+00:00"))
        except Exception:
            continue
        if ko_dt > now:
            upcoming_times.append(ko_dt)
    return min(upcoming_times) if upcoming_times else None


def compute_deadline_et(kickoff_utc: datetime) -> datetime:
    """Deadline is 25h30m before the first match kickoff, in ET."""
    deadline_utc = kickoff_utc - timedelta(hours=25, minutes=30)
    return deadline_utc.astimezone(_TZ)


def compute_primary_alert_et(deadline_et: datetime, kickoff_et: datetime) -> datetime:
    """Friday kickoff: Thursday 10:00 ET. Early Saturday: Thursday 18:00 ET.
    Otherwise six hours before the deadline, rounded to the half hour."""
    if kickoff_et.weekday() == 4:
        return deadline_et.replace(hour=10, minute=0, second=0, microsecond=0)
    if kickoff_et.weekday() == 5 and kickoff_et.hour <= 9:
        thursday = (deadline_et - timedelta(days=1)).date()
        return datetime.combine(thursday, datetime.min.time(), tzinfo=deadline_et.tzinfo).replace(hour=18)
    cand = deadline_et - timedelta(hours=6)
    minute = 0 if cand.minute < 30 else 30
    return cand.replace(minute=minute, second=0, microsecond=0)


def fmt_et(dt: datetime) -> str:
    return dt.strftime("%a %b %d, %I:%M %p ET")


def alerts_view(fixtures_raw) -> Optional[Dict[str, str]]:
    """The next kickoff and the deadlines derived from it; None if no
    upcoming fixture is found."""
    next_ko_utc = next_upcoming_kickoff_utc(fixtures_raw)
    if not next_ko_utc:
        return None
    kickoff_et = next_ko_utc.astimezone(_TZ)
    deadline_et = compute_deadline_et(next_ko_utc)
    primary_et = compute_primary_alert_et(deadline_et, kickoff_et)
    return {"kickoff": fmt_et(kickoff_et), "deadline": fmt_et(deadline_et),
            "last30": fmt_et(deadline_et - timedelta(minutes=30)), "primary": fmt_et(primary_et)}


# ---------- tables ----------
MATCH_COLUMNS = ["Gameweek", "Date (EST)", "Time (EST)", "Home Team", "Away Team", "Home FDR", "Away FDR"]


def match_table(fixtures_df: pd.DataFrame, team_filter=None) -> pd.DataFrame:
    _, id_to_team, _ = teams_reference()
    if fixtures_df.empty:
        out = pd.DataFrame(columns=MATCH_COLUMNS)
    else:
        df = fixtures_df.copy().dropna(subset=["KickoffDT"]).sort_values("KickoffDT")

        def fmt_date(dt): return dt.strftime("%Y-%m-%d") if isinstance(dt, datetime) else ""
        def fmt_time(dt): return dt.strftime("%I:%M %p") if isinstance(dt, datetime) else ""

        rows = []
        for _, r in df.iterrows():
            dt = r["KickoffDT"]
            rows.append({
                "Gameweek": int(r.get("event")),
                "Date (EST)": fmt_date(dt),
                "Time (EST)": fmt_time(dt),
                "Home Team": id_to_team.get(r.get("team_h"), f"Team {r.get('team_h')}"),
                "Away Team": id_to_team.get(r.get("team_a"), f"Team {r.get('team_a')}"),
                "Home FDR": pd.to_numeric(r.get("team_h_difficulty"), errors="coerce"),
                "Away FDR": pd.to_numeric(r.get("team_a_difficulty"), errors="coerce"),
            })
        out = pd.DataFrame(rows)
    if team_filter:
        out = out[out["Home Team"].isin(team_filter) | out["Away Team"].isin(team_filter)]
    out["Home FDR"] = pd.to_numeric(out["Home FDR"], errors="coerce")
    out["Away FDR"] = pd.to_numeric(out["Away FDR"], errors="coerce")
    return out.reset_index(drop=True)


def club_fixtures_long(fixtures_df: pd.DataFrame) -> pd.DataFrame:
    _, id_to_team, _ = teams_reference()
    if fixtures_df.empty:
        return pd.DataFrame(columns=["Gameweek", "Club", "Opponent", "Venue", "Date (EST)",
                                     "Time (EST)", "FDR", "KickoffDT"])
    rows = []
    for _, r in fixtures_df.iterrows():
        dt = r.get("KickoffDT")
        date_str = dt.strftime("%Y-%m-%d") if isinstance(dt, datetime) else ""
        time_str = dt.strftime("%I:%M %p") if isinstance(dt, datetime) else ""
        rows += [
            {"Gameweek": int(r["event"]), "Club": id_to_team.get(r["team_h"]),
             "Opponent": id_to_team.get(r["team_a"]), "Venue": "H", "Date (EST)": date_str,
             "Time (EST)": time_str, "FDR": pd.to_numeric(r.get("team_h_difficulty"), errors="coerce"),
             "KickoffDT": dt},
            {"Gameweek": int(r["event"]), "Club": id_to_team.get(r["team_a"]),
             "Opponent": id_to_team.get(r["team_h"]), "Venue": "A", "Date (EST)": date_str,
             "Time (EST)": time_str, "FDR": pd.to_numeric(r.get("team_a_difficulty"), errors="coerce"),
             "KickoffDT": dt},
        ]
    df = pd.DataFrame(rows)
    return df.sort_values(["KickoffDT", "Club"]).reset_index(drop=True)


def clubs_available(club_long: pd.DataFrame) -> List[str]:
    return sorted(club_long["Club"].dropna().unique().tolist())


def team_table(club_long: pd.DataFrame, team: str) -> pd.DataFrame:
    """One club's fixtures in the window, by kickoff."""
    t = (club_long[club_long["Club"] == team]
         [["Gameweek", "Date (EST)", "Time (EST)", "Opponent", "Venue", "FDR", "KickoffDT"]]
         .sort_values("KickoffDT").drop(columns=["KickoffDT"]).reset_index(drop=True))
    t["FDR"] = pd.to_numeric(t["FDR"], errors="coerce")
    return t


def fdr_summary(club_long: pd.DataFrame, team_filter=None) -> pd.DataFrame:
    """Average difficulty per club over the window, easiest first."""
    if team_filter:
        club_long = club_long[club_long["Club"].isin(team_filter)]
    s = (club_long.dropna(subset=["FDR"]).groupby("Club", as_index=False)
         .agg(Avg_FDR=("FDR", "mean"), Matches=("FDR", "count")))
    s["Avg_FDR"] = pd.to_numeric(s["Avg_FDR"], errors="coerce").round(1)
    return s.sort_values("Avg_FDR", ascending=True).reset_index(drop=True)


def schedule(fixtures_df: pd.DataFrame, team_filter=None) -> List[Dict[str, Any]]:
    """The window day by day: ``[{gw, days: [{header, matches: [{home, away,
    score, time}]}]}]``, ``score`` None before kick-off."""
    teams_df, id_to_team, _ = teams_reference()
    if fixtures_df.empty:
        return []
    if team_filter:
        ids = teams_df[teams_df["Team"].isin(team_filter)]["id"]
        fixtures_df = fixtures_df[fixtures_df["team_h"].isin(ids) | fixtures_df["team_a"].isin(ids)]
    df = fixtures_df.dropna(subset=["KickoffDT"]).copy()
    if df.empty:
        return []
    df = df.sort_values(["event", "KickoffDT"])
    out = []
    for gw, chunk in df.groupby("event", sort=False):
        chunk = chunk.copy()
        chunk["DayKey"] = chunk["KickoffDT"].dt.date
        day_keys = list(dict.fromkeys(chunk.sort_values("KickoffDT")["DayKey"].tolist()))
        days = []
        for day in day_keys:
            block = chunk[chunk["DayKey"] == day].sort_values("KickoffDT")
            if block.empty:
                continue
            matches = []
            for _, r in block.iterrows():
                scored = pd.notna(r.get("team_h_score")) and pd.notna(r.get("team_a_score"))
                matches.append({
                    "home": id_to_team.get(r["team_h"], f"Team {r['team_h']}"),
                    "away": id_to_team.get(r["team_a"], f"Team {r['team_a']}"),
                    "score": f"{int(r['team_h_score'])} - {int(r['team_a_score'])}" if scored else None,
                    "time": r["KickoffDT"].strftime("%I:%M %p"),
                })
            days.append({"header": pd.Timestamp(day).strftime("%A %d %B %Y"), "matches": matches})
        out.append({"gw": int(gw), "days": days})
    return out
