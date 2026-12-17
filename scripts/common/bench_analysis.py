"""
Bench Analysis — shared computation + rendering for Draft and Classic Team Analysis.

Computes per-GW bench points, optimal hindsight lineups, and points lost
due to suboptimal lineup decisions. Renders summary cards, a bar chart,
and a per-GW breakdown table.

Also provides league-wide bench analysis functions for League Analysis pages.
"""


from scripts.common.memo import memo
from scripts.common import charts
from scripts.common.error_helpers import get_logger
from scripts.common.fpl_classic_api import (
    get_classic_bootstrap_static,
    get_classic_team_picks,
    _get_classic_gw_live_points,
)
from scripts.common.fpl_draft_api import (
    get_fpl_player_mapping,
    get_draft_league_details,
    _get_draft_gw_live_points,
    _get_draft_entry_full_picks_for_gw,
)

_logger = get_logger("fpl_app.bench_analysis")

# Position constraints for a valid 11-player lineup
_POS_MIN = {"GK": 1, "DEF": 3, "MID": 3, "FWD": 1}  # total = 8
_POS_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}


# =============================================================================
# OPTIMAL LINEUP ALGORITHM
# =============================================================================

def find_optimal_gw_lineup(players):
    """
    Given a list of up to 15 player dicts, return the best 11 respecting
    formation rules (1 GK, 3-5 DEF, 3-5 MID, 1-3 FWD).

    Each player dict must have keys: 'element_id', 'position' (GK/DEF/MID/FWD), 'points'.

    Returns a list of the 11 selected player dicts.
    """
    if not players:
        return []

    # Group players by position
    by_pos = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in players:
        pos = p.get("position", "")
        if pos in by_pos:
            by_pos[pos].append(p)

    # Sort each position group by points descending (tie-break by element_id for determinism)
    for pos in by_pos:
        by_pos[pos].sort(key=lambda x: (-x.get("points", 0), x.get("element_id", 0)))

    # Step 1: Pick required minimums
    selected = []
    remaining = {}
    for pos, minimum in _POS_MIN.items():
        picked = by_pos[pos][:minimum]
        selected.extend(picked)
        remaining[pos] = by_pos[pos][minimum:]

    # Step 2: Fill remaining 3 slots from best available, respecting maximums
    slots_left = 11 - len(selected)
    pos_counts = {pos: _POS_MIN[pos] for pos in _POS_MIN}

    # Pool all remaining candidates
    candidates = []
    for pos, pool in remaining.items():
        for p in pool:
            candidates.append(p)
    candidates.sort(key=lambda x: (-x.get("points", 0), x.get("element_id", 0)))

    for p in candidates:
        if slots_left <= 0:
            break
        pos = p.get("position", "")
        if pos in pos_counts and pos_counts[pos] < _POS_MAX.get(pos, 0):
            selected.append(p)
            pos_counts[pos] += 1
            slots_left -= 1

    return selected


def _find_optimal_keeping_captain(all_players, captain):
    """
    Find optimal 11 with the captain forced in.

    Fills the remaining 10 slots from non-captain players,
    respecting formation rules after accounting for the captain's position.
    """
    others = [p for p in all_players if p["element_id"] != captain["element_id"]]
    captain_pos = captain["position"]

    by_pos = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in others:
        if p.get("position", "") in by_pos:
            by_pos[p["position"]].append(p)
    for pos in by_pos:
        by_pos[pos].sort(key=lambda x: (-x.get("points", 0), x.get("element_id", 0)))

    # Captain fills one slot — reduce minimum for their position
    adj_min = dict(_POS_MIN)
    adj_min[captain_pos] = max(0, adj_min[captain_pos] - 1)

    selected = [captain]
    remaining = {}
    for pos, minimum in adj_min.items():
        picked = by_pos[pos][:minimum]
        selected.extend(picked)
        remaining[pos] = by_pos[pos][minimum:]

    slots_left = 11 - len(selected)
    pos_counts = {pos: adj_min[pos] for pos in adj_min}
    pos_counts[captain_pos] += 1  # captain already counted

    candidates = []
    for pool in remaining.values():
        candidates.extend(pool)
    candidates.sort(key=lambda x: (-x.get("points", 0), x.get("element_id", 0)))

    for p in candidates:
        if slots_left <= 0:
            break
        pos = p.get("position", "")
        if pos in pos_counts and pos_counts[pos] < _POS_MAX.get(pos, 0):
            selected.append(p)
            pos_counts[pos] += 1
            slots_left -= 1

    return selected


# =============================================================================
# CLASSIC BENCH DATA
# =============================================================================

@memo(ttl=600, show_spinner=False)
def compute_classic_bench_data(team_id, max_gw):
    """
    Compute per-GW bench analysis for a Classic FPL team.

    Returns dict with 'per_gw' list, totals, etc.
    Bench Boost GWs are included in the table but excluded from points_lost total.
    Free Hit GWs are excluded entirely.
    """
    bootstrap = get_classic_bootstrap_static()
    if not bootstrap:
        return None

    elements = {p["id"]: p for p in bootstrap.get("elements", [])}
    POS_DISPLAY = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

    per_gw = []
    total_bench_pts = 0
    total_actual = 0
    total_optimal = 0
    total_points_lost = 0

    for gw in range(1, max_gw + 1):
        picks_data = get_classic_team_picks(team_id, gw)
        if not picks_data or not picks_data.get("picks"):
            continue

        picks = picks_data["picks"]
        active_chip = picks_data.get("active_chip")
        live_points = _get_classic_gw_live_points(gw)

        # Build player list with raw points and position
        all_players = []
        for pick in picks:
            eid = pick["element"]
            elem = elements.get(eid, {})
            raw_pts = live_points.get(eid, 0)
            pos = POS_DISPLAY.get(elem.get("element_type", 0), "MID")
            all_players.append({
                "element_id": eid,
                "position": pos,
                "points": raw_pts,
                "squad_position": pick["position"],
                "multiplier": pick.get("multiplier", 1),
                "is_captain": pick.get("is_captain", False),
                "web_name": elem.get("web_name", "Unknown"),
            })

        starters = [p for p in all_players if p["squad_position"] <= 11]
        bench = [p for p in all_players if p["squad_position"] > 11]

        # Actual score: sum(raw_pts * multiplier) for starters
        # With Bench Boost, all 15 play (bench positions still marked 12-15 but multiplier=1)
        if active_chip == "bboost":
            actual_score = sum(p["points"] * p["multiplier"] for p in all_players)
            bench_pts = 0
        else:
            actual_score = sum(p["points"] * p["multiplier"] for p in starters)
            bench_pts = sum(p["points"] for p in bench)

        # Optimal score: best 11, keeping the actual captain choice
        # (bench analysis measures lineup decisions, not captain decisions)
        captain = next((p for p in all_players if p.get("is_captain")), None)
        captain_mult = 3 if active_chip == "3xc" else 2

        if captain:
            optimal_11 = _find_optimal_keeping_captain(all_players, captain)
            optimal_score = (
                sum(p["points"] for p in optimal_11 if p["element_id"] != captain["element_id"])
                + captain["points"] * captain_mult
            )
        else:
            optimal_11 = find_optimal_gw_lineup(all_players)
            optimal_score = sum(p["points"] for p in optimal_11) if optimal_11 else actual_score

        # Top bench player
        if bench:
            top_bench_player = max(bench, key=lambda p: p["points"])
            top_bench_str = f"{top_bench_player['web_name']} ({top_bench_player['points']})"
        else:
            top_bench_str = "-"

        points_lost = max(0, optimal_score - actual_score)

        gw_data = {
            "gw": gw,
            "actual": actual_score,
            "bench_pts": bench_pts,
            "optimal": optimal_score,
            "points_lost": points_lost,
            "top_bench": top_bench_str,
            "active_chip": active_chip,
        }
        per_gw.append(gw_data)

        total_actual += actual_score
        total_bench_pts += bench_pts

        # Exclude BB and FH from points_lost total (they distort the analysis)
        if active_chip not in ("bboost", "freehit"):
            total_points_lost += points_lost
            total_optimal += optimal_score
        else:
            total_optimal += actual_score  # treat as "no loss" for these GWs

    return {
        "per_gw": per_gw,
        "total_bench_pts": total_bench_pts,
        "total_actual": total_actual,
        "total_optimal": total_optimal,
        "total_points_lost": total_points_lost,
    }


# =============================================================================
# DRAFT BENCH DATA
# =============================================================================

@memo(ttl=600, show_spinner=False)
def compute_draft_bench_data(entry_id, max_gw):
    """
    Compute per-GW bench analysis for a Draft FPL team.

    No captaincy in Draft — actual = sum(pts for starters), optimal = best 11.
    """
    player_map = get_fpl_player_mapping()
    if not player_map:
        return None

    per_gw = []
    total_bench_pts = 0
    total_actual = 0
    total_optimal = 0
    total_points_lost = 0

    for gw in range(1, max_gw + 1):
        # Fetch picks for this GW (cached — permanent for finished GWs)
        picks = _get_draft_entry_full_picks_for_gw(entry_id, gw)

        if not picks:
            continue

        live_points = _get_draft_gw_live_points(gw)

        POS_DISPLAY = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}

        all_players = []
        for pick in picks:
            eid = pick["element"]
            raw_pts = live_points.get(eid, 0)
            pinfo = player_map.get(eid, {})
            pos_short = pinfo.get("Position", "M")
            pos = POS_DISPLAY.get(pos_short, "MID")
            web_name = pinfo.get("Web_Name") or pinfo.get("Player", "Unknown")
            all_players.append({
                "element_id": eid,
                "position": pos,
                "points": raw_pts,
                "squad_position": pick["position"],
                "web_name": web_name,
            })

        starters = [p for p in all_players if p["squad_position"] <= 11]
        bench = [p for p in all_players if p["squad_position"] > 11]

        actual_score = sum(p["points"] for p in starters)
        bench_pts = sum(p["points"] for p in bench)

        # Optimal: best 11 (no captain in Draft)
        optimal_11 = find_optimal_gw_lineup(all_players)
        optimal_score = sum(p["points"] for p in optimal_11) if optimal_11 else actual_score

        # Top bench player
        if bench:
            top_bench_player = max(bench, key=lambda p: p["points"])
            top_bench_str = f"{top_bench_player['web_name']} ({top_bench_player['points']})"
        else:
            top_bench_str = "-"

        points_lost = max(0, optimal_score - actual_score)

        per_gw.append({
            "gw": gw,
            "actual": actual_score,
            "bench_pts": bench_pts,
            "optimal": optimal_score,
            "points_lost": points_lost,
            "top_bench": top_bench_str,
            "active_chip": None,
        })

        total_actual += actual_score
        total_bench_pts += bench_pts
        total_optimal += optimal_score
        total_points_lost += points_lost

    return {
        "per_gw": per_gw,
        "total_bench_pts": total_bench_pts,
        "total_actual": total_actual,
        "total_optimal": total_optimal,
        "total_points_lost": total_points_lost,
    }


# =============================================================================
# RENDERING
# =============================================================================

# One of nine page-local copies of this dict, in five variants. This one was
# byte-identical to two others, so the alias is a provable no-op --
# scripts/common/charts.py carries the rationale and the two that diverged.
_DARK_CHART_LAYOUT = charts.DARK_LAYOUT


BENCH_CHIP_SHORT = {"bboost": "BB", "3xc": "3xC", "freehit": "FH", "wildcard": "WC"}


def bench_view(bench_data):
    """The bench analysis as data: summary figures, the per-gameweek chart
    series and the table, or None without data. Bench Boost and Free Hit
    weeks are left out of the averages and the worst-week pick, since no
    bench decision was made in them; the chart keeps Bench Boost (muted) but
    not Free Hit."""
    per_gw = (bench_data or {}).get("per_gw") or []
    if not per_gw:
        return None
    eligible = [g for g in per_gw if g.get("active_chip") not in ("bboost", "freehit")]
    worst = max(eligible, key=lambda g: g["points_lost"]) if eligible else None
    chart = [{"gw": g["gw"], "points_lost": g["points_lost"], "bench_boost": g.get("active_chip") == "bboost"}
             for g in per_gw if g.get("active_chip") != "freehit"]
    rows = []
    for g in per_gw:
        chip = " (%s)" % BENCH_CHIP_SHORT.get(g["active_chip"], g["active_chip"]) if g.get("active_chip") else ""
        rows.append({"GW": f"{g['gw']}{chip}", "Actual": g["actual"], "Bench Pts": g["bench_pts"],
                     "Optimal": g["optimal"], "Pts Lost": g["points_lost"], "Top Bench Player": g["top_bench"]})
    rows.reverse()
    return {"total_bench_pts": bench_data["total_bench_pts"],
            "avg_bench_pts": bench_data["total_bench_pts"] / len(eligible) if eligible else 0,
            "total_points_lost": bench_data["total_points_lost"],
            "worst": None if worst is None else {"gw": worst["gw"], "points_lost": worst["points_lost"]},
            "chart": chart, "rows": rows}


# =============================================================================
# LEAGUE-LEVEL BENCH ANALYSIS
# =============================================================================

def _summarize_bench_data(team_name, bench_data, max_gw):
    """Convert per-team bench_data dict into a league summary row."""
    if not bench_data or not bench_data.get("per_gw"):
        return None

    per_gw = bench_data["per_gw"]
    total_bench = bench_data["total_bench_pts"]
    total_actual = bench_data["total_actual"]
    total_optimal = bench_data["total_optimal"]
    total_lost = bench_data["total_points_lost"]

    # Exclude BB/FH from GW count
    eligible = [g for g in per_gw if g.get("active_chip") not in ("bboost", "freehit")]
    num_gws = len(eligible)

    efficiency = (total_actual / total_optimal * 100) if total_optimal > 0 else 100.0

    # Worst GW (by points lost, excluding BB/FH)
    if eligible:
        worst = max(eligible, key=lambda g: g["points_lost"])
        worst_str = f"GW{worst['gw']}: {worst['points_lost']} pts"
    else:
        worst_str = "-"

    return {
        "Team": team_name,
        "Pts Scored": total_actual,
        "Pts Possible": total_optimal,
        "Total Bench Pts": total_bench,
        "Avg Bench/GW": round(total_bench / num_gws, 1) if num_gws > 0 else 0,
        "Total Pts Lost": total_lost,
        "Avg Lost/GW": round(total_lost / num_gws, 1) if num_gws > 0 else 0,
        "Selection %": round(efficiency, 1),
        "Bench Strength": 0,      # populated after normalization in compute functions
        "Bench Mgmt Score": 0,    # populated after normalization in compute functions
        "Worst GW": worst_str,
    }


def _normalize_league_bench_results(results):
    """Normalize Bench Strength and compute Bench Mgmt Score for league results."""
    if not results:
        return results

    # Normalize Bench Strength: linear scale min→0, max→100
    avg_benches = [r["Avg Bench/GW"] for r in results]
    min_b, max_b = min(avg_benches), max(avg_benches)
    for r in results:
        if max_b > min_b:
            r["Bench Strength"] = round((r["Avg Bench/GW"] - min_b) / (max_b - min_b) * 100, 1)
        else:
            r["Bench Strength"] = 50.0  # all equal

    # Normalize Selection % to 0-100 for composite calculation
    selections = [r["Selection %"] for r in results]
    min_s, max_s = min(selections), max(selections)
    for r in results:
        sel_norm = ((r["Selection %"] - min_s) / (max_s - min_s) * 100) if max_s > min_s else 50.0
        r["Bench Mgmt Score"] = round(0.5 * sel_norm + 0.5 * r["Bench Strength"], 1)

    # Sort by Bench Mgmt Score descending
    results.sort(key=lambda r: r["Bench Mgmt Score"], reverse=True)
    return results


@memo(ttl=600, show_spinner=False)
def compute_draft_league_bench_data(league_id, max_gw):
    """
    Compute league-wide bench analysis for all teams in a Draft league.

    Returns list of summary dicts sorted by Bench Efficiency descending.
    """
    league_data = get_draft_league_details(league_id)
    if not league_data:
        return []

    entries = league_data.get("league_entries", [])
    results = []

    for entry in entries:
        entry_id = entry.get("entry_id")
        entry_name = entry.get("entry_name", f"Team {entry_id}")

        if not entry_id:
            continue

        bench_data = compute_draft_bench_data(entry_id, max_gw)
        row = _summarize_bench_data(entry_name, bench_data, max_gw)
        if row:
            results.append(row)

    _normalize_league_bench_results(results)
    return results


@memo(ttl=600, show_spinner=False)
def compute_classic_league_bench_data(team_ids, team_names_json, max_gw):
    """
    Compute league-wide bench analysis for Classic FPL teams.

    Parameters:
    - team_ids: tuple of team IDs (tuple for cache hashability)
    - team_names_json: JSON string of {team_id: name} mapping (for cache hashability)
    - max_gw: last completed gameweek

    Returns list of summary dicts sorted by Bench Efficiency descending.
    """
    import json
    team_names = json.loads(team_names_json)

    results = []
    for tid in team_ids:
        tid_int = int(tid)
        team_name = team_names.get(str(tid_int), f"Team {tid_int}")

        bench_data = compute_classic_bench_data(tid_int, max_gw)
        row = _summarize_bench_data(team_name, bench_data, max_gw)
        if row:
            results.append(row)

    _normalize_league_bench_results(results)
    return results


