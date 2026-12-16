"""Trades worth proposing: N-for-N swaps (N = 1, 2) that raise *your* best XI
in expected points without weakening theirs.

The Trade Analyzer ranks proposals on a composite "trade value" (season
points, regression, form, fixtures, minutes) and an acceptance heuristic. This
asks the narrower question My Week needs, in the unit CLAUDE.md requires for
anything comparing across positions: **expected points of each team's best
legal XI**, before and after, at ``Proj_Next3 / 3`` a gameweek (the planner's
horizon). A proposal surfaces only if your XI gains at least
``MIN_GAIN_PER_GW`` and theirs does not lose: a trade the other manager is
worse off for is one they should refuse, so it is not worth the message.

Keyed on ``Player_Code`` throughout. Owners come from Draft element-status
(``owner`` is the entry id), translated out of the Draft id space through
``element_ids.code_maps()``; no name is matched.

Rules from ``draft-rules.md``: a trade swaps identical position multisets, and
a player ``in_accepted_trade`` cannot join another (``excluded``).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Set

import pandas as pd

from scripts.common.optimization import best_xi_index

#: Your XI must gain at least this, in expected points a gameweek, for a
#: trade to be worth the proposal (1.5 over the three-week horizon).
MIN_GAIN_PER_GW = 0.5

#: How many ideas reach the row.
TOP_IDEAS = 3

_POSITIONS = {"G", "D", "M", "F"}


def player_frame(pool: pd.DataFrame) -> pd.DataFrame:
    """``Position`` / ``Rate`` / ``Name`` / ``Team`` indexed by ``Player_Code``.

    ``Rate`` is ``Proj_Next3 / 3`` (expected points a gameweek over the
    planner's horizon), falling back to ``Proj``; unpriced is 0.
    """
    if pool is None or pool.empty or "Player_Code" not in pool.columns:
        return pd.DataFrame(columns=["Position", "Rate", "Name", "Team"])
    df = pool.dropna(subset=["Player_Code"]).drop_duplicates(subset=["Player_Code"]).copy()
    df.index = pd.to_numeric(df["Player_Code"], errors="coerce").astype("int64")
    proj = pd.to_numeric(df.get("Proj"), errors="coerce") if "Proj" in df.columns else 0.0
    rate = (pd.to_numeric(df["Proj_Next3"], errors="coerce") / 3.0
            if "Proj_Next3" in df.columns else pd.Series(float("nan"), index=df.index))
    name_col = "Display_Name" if "Display_Name" in df.columns else "Player"
    return pd.DataFrame({
        "Position": df["Position"],
        "Rate": rate.fillna(proj).fillna(0.0).astype(float),
        "Name": df[name_col].astype(str),
        "Team": df["Team"] if "Team" in df.columns else "",
    })


def rosters_from_states(states: Dict[int, dict], draft_to_code: Dict[int, int]) -> Dict[int, List[int]]:
    """``{owner entry id: [codes]}`` from Draft element-status."""
    out: Dict[int, List[int]] = {}
    for element, s in (states or {}).items():
        owner = (s or {}).get("owner")
        code = draft_to_code.get(int(element))
        if owner is None or code is None:
            continue
        out.setdefault(int(owner), []).append(int(code))
    return out


def excluded_codes(states: Dict[int, dict], draft_to_code: Dict[int, int]) -> Set[int]:
    return {draft_to_code[int(e)] for e, s in (states or {}).items()
            if (s or {}).get("in_accepted_trade") and int(e) in draft_to_code}


def xi_value(players: pd.DataFrame, codes: Iterable[int]) -> float:
    rows = players.loc[[c for c in codes if c in players.index]]
    if rows.empty:
        return 0.0
    return float(rows.loc[best_xi_index(rows, "Rate"), "Rate"].sum())


def _starters(players: pd.DataFrame, codes: List[int]) -> pd.DataFrame:
    rows = players.loc[[c for c in codes if c in players.index]]
    return rows.loc[best_xi_index(rows, "Rate")]


def find_trade_ideas(players: pd.DataFrame, rosters: Dict[int, List[int]], me: int,
                     excluded: Optional[Set[int]] = None, names: Optional[Dict[int, str]] = None,
                     min_gain: float = MIN_GAIN_PER_GW, top: Optional[int] = TOP_IDEAS,
                     per_opponent: int = 1, sizes: Sequence[int] = (1, 2)) -> List[dict]:
    """The best ``per_opponent`` proposals per opponent, ranked by your XI's gain.

    My Week takes the defaults (one per opponent, the top three). The Trade
    Analyzer asks for several per opponent and every opponent (``top=None``)
    so it can show all the trades open with one manager.

    Pruned to what can gain: at least one player you receive must out-rate
    the weakest starter in your XI who could make way for him (your keeper
    for a keeper; your weakest outfield starter otherwise). Anything else
    cannot lift your XI, so it is never evaluated.
    """
    excluded = excluded or set()
    names = names or {}
    mine = [c for c in rosters.get(me, []) if c in players.index]
    if len(mine) < 11:
        return []
    my_value = xi_value(players, mine)
    xi = _starters(players, mine)
    floor_g = float(xi.loc[xi["Position"] == "G", "Rate"].min()) if (xi["Position"] == "G").any() else 0.0
    out_xi = xi[xi["Position"] != "G"]
    floor_out = float(out_xi["Rate"].min()) if not out_xi.empty else 0.0
    pos = players["Position"].to_dict()
    rate = players["Rate"].to_dict()
    tradeable_mine = [c for c in mine if c not in excluded]

    ideas = []
    for opp, theirs_all in rosters.items():
        if opp == me:
            continue
        theirs = [c for c in theirs_all if c in players.index]
        if len(theirs) < 11:
            continue
        their_value = xi_value(players, theirs)
        tradeable_theirs = [c for c in theirs if c not in excluded]
        useful = [c for c in tradeable_theirs
                  if rate[c] > (floor_g if pos[c] == "G" else floor_out)]
        # The best `per_opponent` found so far, at most one per headline
        # player received (the best-rated one): otherwise one move fills every
        # slot, padded with a different bench filler each time. A candidate
        # must beat the one it would replace strictly, so with one kept the
        # first best wins, as it always has.
        found: Dict[int, dict] = {}
        for n in sizes:
            for recv in combinations(tradeable_theirs, n):
                if not any(r in useful for r in recv):
                    continue
                need = Counter(pos[r] for r in recv)
                for send in combinations(tradeable_mine, n):
                    if Counter(pos[s] for s in send) != need:
                        continue
                    my_new = [c for c in mine if c not in send] + list(recv)
                    gain = xi_value(players, my_new) - my_value
                    if gain < min_gain:
                        continue
                    head = max(recv, key=lambda c: rate[c])
                    if head in found:
                        rival = head
                    elif len(found) >= per_opponent:
                        rival = min(found, key=lambda h: found[h]["my_gain"])
                    else:
                        rival = None
                    if rival is not None and gain <= found[rival]["my_gain"]:
                        continue
                    their_new = [c for c in theirs if c not in recv] + list(send)
                    their_gain = xi_value(players, their_new) - their_value
                    if their_gain < 0:
                        continue
                    idea = {"opp": opp, "opp_name": names.get(opp, str(opp)),
                            "send": [_card(players, c) for c in send],
                            "receive": [_card(players, c) for c in recv],
                            "my_gain": round(gain, 2), "their_gain": round(their_gain, 2)}
                    if rival is not None:
                        del found[rival]
                    found[head] = idea
        ideas.extend(sorted(found.values(), key=lambda i: (-i["my_gain"], -i["their_gain"])))
    ideas.sort(key=lambda i: (-i["my_gain"], -i["their_gain"]))
    return ideas if top is None else ideas[:top]


def _card(players: pd.DataFrame, code: int) -> dict:
    row = players.loc[code]
    return {"code": int(code), "name": row["Name"], "position": row["Position"],
            "team": row["Team"], "rate": round(float(row["Rate"]), 2)}
