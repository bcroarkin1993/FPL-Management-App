"""Classic League Analysis: the data behind the page, with no rendering.

The legacy Streamlit page (``scripts/classic/league_analysis.py``) and the API
both call this, so the two frontends cannot disagree about the league.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

import config
from scripts.common.bench_analysis import compute_classic_league_bench_data
from scripts.common.chips import CHIP_LABELS
from scripts.common.classic_squad import resolve_classic_squad
from scripts.common.data_validation import check_mini_league_ownership, format_issues
from scripts.common.error_helpers import get_logger
from scripts.common.memo import memo
from scripts.common.mini_league import (
    DEFAULT_DIFFERENTIAL_MAX_OWN,
    compute_league_ownership,
    differentials,
    projected_team_totals,
    template_gaps,
    template_score,
)
from scripts.common.player_pool import blended_pool
from scripts.common.utils import (
    get_classic_bootstrap_static,
    get_classic_team_history,
    get_classic_team_position_data,
    get_current_gameweek,
    get_league_standings,
)

_logger = get_logger("fpl_app.classic_league_analysis")

#: The page analyses at most this many teams by default; a bigger league
#: gets a control to raise it.
DEFAULT_TEAM_LIMIT = 15
MAX_TEAM_LIMIT = 30


def unique_team_names(results: list) -> Dict[int, str]:
    """``{entry: name}`` with every name distinct.

    The tabs group by name, and two managers who never renamed their squad
    both read "Change Name": in league 668226 that merged them into one row of
    Biggest Movers (15 teams, 14 rows) and one line on the rank chart. A
    repeated name gains its manager's name.
    """
    counts: Dict[str, int] = {}
    for r in results:
        counts[r.get("entry_name", "")] = counts.get(r.get("entry_name", ""), 0) + 1
    names = {}
    for r in results:
        entry = r.get("entry")
        if not entry:
            continue
        name = r.get("entry_name") or f"Team {entry}"
        if counts.get(r.get("entry_name", ""), 0) > 1:
            name = f"{name} ({r.get('player_name') or entry})"
        names[entry] = name
    return names


def league(league_id, limit: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Standings and each analysed team's history. ``limit`` caps the teams
    for a large league (default ``DEFAULT_TEAM_LIMIT`` above 10)."""
    data = get_league_standings(league_id)
    if not data:
        return None
    results = data.get("standings", {}).get("results", [])
    team_ids = [r.get("entry") for r in results if r.get("entry")]
    names = unique_team_names(results)
    total = len(team_ids)
    if total > 10:
        limit = max(5, min(limit or min(total, DEFAULT_TEAM_LIMIT), min(total, MAX_TEAM_LIMIT)))
        team_ids = team_ids[:limit]
        names = {k: v for k, v in names.items() if k in team_ids}
    return {"name": data.get("league", {}).get("name", "Classic League"), "results": results,
            "team_ids": team_ids, "team_names": names, "total_teams": total,
            "histories": fetch_team_histories_for_league(team_ids) if team_ids else {}}


def get_league_display_options() -> list:
    """Build list of league options for the dropdown."""
    leagues = config.FPL_CLASSIC_LEAGUE_IDS or []
    options = []

    for league in leagues:
        league_id = league["id"]
        if league.get("name"):
            name = league["name"]
        else:
            data = get_league_standings(league_id)
            if data and "league" in data:
                name = data["league"].get("name", f"League {league_id}")
            else:
                name = f"League {league_id}"

        options.append({
            "id": league_id,
            "name": name,
            "display": f"{name} ({league_id})"
        })

    return options


@memo(ttl=600)
def fetch_team_histories_for_league(team_ids: List[int]) -> Dict[int, dict]:
    """Fetch history data for multiple teams."""
    histories = {}
    for team_id in team_ids:
        history = get_classic_team_history(team_id)
        if history:
            histories[team_id] = history
    return histories


def analyze_chip_usage(team_histories: Dict[int, dict], team_names: Dict[int, str]) -> pd.DataFrame:
    """Chip usage across the league, one row per manager.

    **Every use is listed, because all four chips now have two.** This wrote
    ``team_chips[display_name] = f"GW{chip_gw}"``, so a manager who had played
    both Wildcards showed only the second one's gameweek -- the first silently
    overwritten, and the row reading as though a chip were still half-owned.
    ``Total Used`` was always right, which is what kept it hidden.

    `bootstrap-static.chips` publishes eight chips for this season: all four
    names, twice, for GW1/2-19 and GW20-38.
    """
    chip_data = []

    for team_id, history in team_histories.items():
        team_name = team_names.get(team_id, f"Team {team_id}")
        chips_used = (history or {}).get("chips", []) or []

        # Accumulate per chip rather than assigning, so a second use appends.
        played = {label: [] for label in CHIP_LABELS.values()}
        total = 0
        for chip in chips_used:
            label = CHIP_LABELS.get(chip.get("name", ""))
            if label is None:
                continue
            played[label].append(chip.get("event", "?"))
            total += 1

        row = {"Team": team_name}
        for label, events in played.items():
            row[label] = ", ".join(f"GW{e}" for e in sorted(
                events, key=lambda e: (e is None, e))) if events else "-"
        row["Total Used"] = total
        chip_data.append(row)

    df = pd.DataFrame(chip_data)
    return df.sort_values("Total Used", ascending=False)


def build_rank_progression(team_histories: Dict[int, dict], team_names: Dict[int, str]) -> pd.DataFrame:
    """Build rank progression data over gameweeks."""
    all_data = []

    for team_id, history in team_histories.items():
        team_name = team_names.get(team_id, f"Team {team_id}")
        current = history.get("current", [])

        for gw_data in current:
            gw = gw_data.get("event")
            overall_rank = gw_data.get("overall_rank")
            total_pts = gw_data.get("total_points", 0)

            if gw and overall_rank:
                all_data.append({
                    "Team": team_name,
                    "Gameweek": gw,
                    "Overall_Rank": overall_rank,
                    "Total_Points": total_pts
                })

    return pd.DataFrame(all_data)


def calculate_rank_changes(rank_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate rank changes from start to current."""
    if rank_df.empty:
        return pd.DataFrame()

    # Get first and last gameweek for each team
    first_gw = rank_df.groupby("Team").first().reset_index()
    last_gw = rank_df.groupby("Team").last().reset_index()

    changes = first_gw[["Team"]].copy()
    changes["Start_Rank"] = first_gw["Overall_Rank"]
    changes["Current_Rank"] = last_gw["Overall_Rank"]
    changes["Rank_Change"] = changes["Start_Rank"] - changes["Current_Rank"]
    changes["Start_GW"] = first_gw["Gameweek"]
    changes["Current_GW"] = last_gw["Gameweek"]

    return changes.sort_values("Rank_Change", ascending=False)


def calculate_points_behind_leader(team_histories: Dict[int, dict], team_names: Dict[int, str]) -> pd.DataFrame:
    """Calculate points behind the leader over time."""
    # Build points progression
    all_data = []

    for team_id, history in team_histories.items():
        team_name = team_names.get(team_id, f"Team {team_id}")
        current = history.get("current", [])

        for gw_data in current:
            gw = gw_data.get("event")
            total_pts = gw_data.get("total_points", 0)

            if gw:
                all_data.append({
                    "Team": team_name,
                    "Gameweek": gw,
                    "Total_Points": total_pts
                })

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data)

    # Calculate leader's points each gameweek
    leader_pts = df.groupby("Gameweek")["Total_Points"].max().to_dict()

    # Calculate points behind
    df["Leader_Points"] = df["Gameweek"].map(leader_pts)
    df["Points_Behind"] = df["Leader_Points"] - df["Total_Points"]

    return df


def analyze_team_values(team_histories: Dict[int, dict], team_names: Dict[int, str]) -> pd.DataFrame:
    """Analyze team values across the league."""
    value_data = []

    for team_id, history in team_histories.items():
        team_name = team_names.get(team_id, f"Team {team_id}")
        current = history.get("current", [])

        if current:
            # Get latest gameweek data
            latest = current[-1]
            value = latest.get("value", 0) / 10  # Convert to millions
            bank = latest.get("bank", 0) / 10

            # Get starting value (GW1)
            start_value = current[0].get("value", 1000) / 10 if current else 100.0

            value_data.append({
                "Team": team_name,
                "Squad Value": value,
                "Bank": bank,
                "Total Value": value + bank,
                "Value Gain": (value + bank) - start_value
            })

    df = pd.DataFrame(value_data)
    return df.sort_values("Total Value", ascending=False)


def analyze_gameweek_performance(team_histories: Dict[int, dict], team_names: Dict[int, str]) -> pd.DataFrame:
    """Analyze gameweek-by-gameweek performance."""
    all_data = []

    for team_id, history in team_histories.items():
        team_name = team_names.get(team_id, f"Team {team_id}")
        current = history.get("current", [])

        gw_points = [gw.get("points", 0) for gw in current if gw.get("event")]

        if gw_points:
            all_data.append({
                "Team": team_name,
                "Games": len(gw_points),
                "Total_Points": sum(gw_points),
                "Avg_Points": round(sum(gw_points) / len(gw_points), 1),
                "Best_GW": max(gw_points),
                "Worst_GW": min(gw_points),
                "Std_Dev": round(pd.Series(gw_points).std(), 1) if len(gw_points) > 1 else 0
            })

    df = pd.DataFrame(all_data)
    return df.sort_values("Total_Points", ascending=False)


def get_weekly_scores(team_histories: Dict[int, dict], team_names: Dict[int, str]) -> pd.DataFrame:
    """Get weekly scores for all teams."""
    all_data = []

    for team_id, history in team_histories.items():
        team_name = team_names.get(team_id, f"Team {team_id}")
        current = history.get("current", [])

        for gw_data in current:
            gw = gw_data.get("event")
            pts = gw_data.get("points", 0)

            if gw:
                all_data.append({
                    "Team": team_name,
                    "Gameweek": gw,
                    "Points": pts
                })

    return pd.DataFrame(all_data)




def chip_events(team_histories: Dict[int, dict], team_names: Dict[int, str]) -> pd.DataFrame:
    """One row per chip played: team, chip and gameweek."""
    rows = []
    for team_id, history in team_histories.items():
        for chip in history.get("chips", []):
            if chip.get("event"):
                rows.append({"Team": team_names.get(team_id, f"Team {team_id}"),
                             "Chip": CHIP_LABELS.get(chip.get("name", ""), chip.get("name", "")),
                             "Gameweek": chip["event"]})
    return pd.DataFrame(rows)


def latest_played_gw(team_histories: Dict[int, dict]) -> Optional[int]:
    gws = [h.get("current", [])[-1].get("event") for h in team_histories.values() if h.get("current")]
    gws = [g for g in gws if g]
    return max(gws) if gws else None


def points_by_position(team_ids, team_names, latest_gw) -> pd.DataFrame:
    rows = []
    for tid in team_ids:
        pos = get_classic_team_position_data(tid, latest_gw)["positions"]
        rows.append({"Team": team_names.get(tid, f"Team {tid}"), **{k: pos[k] for k in ("GK", "DEF", "MID", "FWD")},
                     "Total": sum(pos.values())})
    df = pd.DataFrame(rows)
    return df.sort_values("Total", ascending=False).reset_index(drop=True) if not df.empty else df


def league_bench(team_ids, team_names, current_gw) -> list:
    import json
    return compute_classic_league_bench_data(
        tuple(team_ids), json.dumps({str(k): v for k, v in team_names.items()}), current_gw) or []


_RIVAL_SQUAD_TTL = 900
_OWN_SQUAD_TTL = 60


def _squad_entry(res) -> dict:
    """The fields the tab needs out of a SquadResolution."""
    return {
        "picks": res.picks,
        "is_stale": bool(res.is_stale),
        "source_gw": res.source_gw,
        "source": res.source,
        "provenance": res.provenance,
    }


@memo(ttl=_RIVAL_SQUAD_TTL, show_spinner=False)
def _fetch_rival_squads(team_ids: tuple, current_gw: int) -> dict:
    """Resolve the other managers' squads.

    Cached, and keyed on plain ints only -- the bootstrap is fetched *inside* so
    a large dict never has to be hashed into the cache key.

    ``allow_auth=False`` is passed explicitly rather than relying on
    ``resolve_classic_squad``'s "is this the user's own team" default. The
    default would already be False for every rival, but stating it is what makes
    the long TTL above provably safe, and it keeps a credential from ever being
    spent on someone else's behalf.

    A team that cannot be resolved is *omitted* rather than given an empty
    squad, so the count reaching ``check_mini_league_ownership()`` is the real
    one and a shortfall is reported rather than silently changing every
    percentage's denominator.
    """
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        return {}

    resolved = {}
    for team_id in team_ids:
        try:
            res = resolve_classic_squad(int(team_id), bootstrap, current_gw,
                                        allow_auth=False)
        except Exception:
            _logger.warning("Could not resolve squad for team %s", team_id, exc_info=True)
            continue
        if not res.ok:
            _logger.info("No squad for team %s: %s", team_id, res.provenance)
            continue
        resolved[int(team_id)] = _squad_entry(res)
    return resolved


@memo(ttl=_OWN_SQUAD_TTL, show_spinner=False)
def _fetch_own_squad(team_id: int, current_gw: int) -> dict:
    """Resolve the user's own squad, on a short TTL.

    Separate from the rival loop because this one may come back live from
    ``my-team``, which must never be cached for long: it changes the moment the
    manager makes a transfer. ``allow_auth`` is left at its default, which
    resolves to True for the user's own configured team -- so with credentials
    set, your own row is live while the rivals' are last-deadline, and the tab
    says so.
    """
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap or not team_id:
        return {}
    try:
        res = resolve_classic_squad(int(team_id), bootstrap, current_gw)
    except Exception:
        _logger.warning("Could not resolve own squad %s", team_id, exc_info=True)
        return {}
    return {int(team_id): _squad_entry(res)} if res.ok else {}


def _resolve_league_squads(team_ids, current_gw, my_team_id) -> dict:
    """Every analysed squad, own team included even when outside the subset.

    The user's team can be configured but not a member of the selected league,
    or truncated out by the team slider -- in which case "Yours" would be
    uniformly empty, which reads as "you own nothing" rather than "we do not
    know who you are".
    """
    mine = int(my_team_id) if my_team_id else None
    rivals = tuple(int(t) for t in team_ids if mine is None or int(t) != mine)
    squads = dict(_fetch_rival_squads(rivals, current_gw))
    if mine is not None:
        squads.update(_fetch_own_squad(mine, current_gw))
    return squads


def _ownership_display(df: pd.DataFrame, n_squads: int) -> pd.DataFrame:
    """The ownership frame as the columns a human reads."""
    out = pd.DataFrame({
        "Player": df["Display_Name"],
        "Pos": df["Position"],
        "Club": df["Team"],
        "Owned By": df["Owners"].astype(int).astype(str) + f"/{n_squads}",
        "Own %": df["Own_Pct"],
        "EO %": df["EO_Pct"],
        "Capt": df["Captains"].astype(int),
        "Yours": df["Mine"].map({True: "✓", False: ""}),
        "Proj": df["Proj"],
        "Next 3": df["Proj_Next3"],
    })
    return out.reset_index(drop=True)




def rival_tracker(team_ids, team_names, current_gw, my_team_id=None) -> Dict[str, Any]:
    """Ownership across the league's squads, differentials and template gaps,
    and each squad's projected total. Rival squads are last deadline's."""
    my_team_id = my_team_id if my_team_id is not None else config.FPL_CLASSIC_TEAM_ID
    squad_meta = _resolve_league_squads(team_ids, current_gw, my_team_id)
    squads = {tid: meta["picks"] for tid, meta in squad_meta.items()}
    pool = blended_pool(current_gw, config.ROTOWIRE_URL)
    ownership = compute_league_ownership(squads, pool, my_team_id)
    totals = projected_team_totals(squads, pool, team_names, my_team_id)
    issues = check_mini_league_ownership(ownership, squads, len(team_ids))
    if issues:
        # Logged rather than raised: a degraded answer on this tab must not
        # take down a page whose other seven tabs are fine.
        _logger.warning("Rival Tracker plausibility: %s", format_issues(issues))
    proj_range = None
    if pool is not None and not pool.empty and "Proj" in pool.columns:
        proj_max = pd.to_numeric(pool["Proj"], errors="coerce").max()
        if pd.notna(proj_max) and proj_max > 0:
            proj_range = (0.0, float(proj_max))
    return {"ownership": ownership, "totals": totals, "n_squads": len(squads),
            "squad_meta": squad_meta, "proj_range": proj_range}


def rival_summary(ownership: pd.DataFrame, squad_meta: dict, n_squads: int) -> Dict[str, Any]:
    """The tab's headline figures: template score, differentials, the biggest
    gap and best differential, and how many squads are last-deadline."""
    stale = [m for m in (squad_meta or {}).values() if m.get("is_stale")]
    gws = sorted({m.get("source_gw") for m in stale if m.get("source_gw")})
    if ownership is None or ownership.empty:
        return {"have_mine": False, "template": None, "differentials": pd.DataFrame(), "gaps": pd.DataFrame(),
                "stale": len(stale), "stale_gw": gws[0] if len(gws) == 1 else None}
    return {"have_mine": bool(ownership["Mine"].any()), "template": template_score(ownership),
            "differentials": differentials(ownership), "gaps": template_gaps(ownership),
            "stale": len(stale), "stale_gw": gws[0] if len(gws) == 1 else None,
            "max_own": DEFAULT_DIFFERENTIAL_MAX_OWN}
