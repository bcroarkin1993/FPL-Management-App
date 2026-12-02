"""What the golden harness freezes.

Flat on purpose -- the PF precedent: a diff should name one number, not point
into a nested structure. Keys are `<area>.<thing>.<id>.<column>`, ids are
**entry ids and Player_Codes**, never names (two managers called "Change Name"
once shared a row on Classic Home; a name is not a join key here either).

Each `*_figures` function calls the same functions its page calls, with the
same arguments. When Phase 2 extracts a page into a service, its function here
switches to calling the service -- and the baseline must not move. That is the
whole proof that an extraction was behaviour-neutral.

Coverage grows by wave: Phase 0 freezes the projection engine and the two Home
pages (with My Week), which is what the first React wave ports. Add a function
here before porting a page, freeze, then port.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional
from unittest import mock

import pandas as pd

ENGINE_COLUMNS = ("Proj", "Proj_Start", "Start_Pct", "Proj_Next3")
DECIMALS = 4


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def scalar(v: Any) -> Any:
    """A JSON-stable scalar: floats rounded, NaN and NA to None, numpy unwrapped."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except (ValueError, AttributeError):
            pass
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        r = round(v, DECIMALS)
        return 0.0 if r == 0 else r
    if isinstance(v, (pd.Timestamp,)) or hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, (list, tuple)):
        return [scalar(x) for x in v]
    if isinstance(v, dict):
        return {str(k): scalar(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    return str(v)


def frame_figures(g: Dict[str, Any], prefix: str, df: Optional[pd.DataFrame],
                  key: Optional[str] = None,
                  columns: Optional[Iterable[str]] = None) -> None:
    """Every cell of a frame, keyed by `key` (or row position)."""
    if df is None:
        g[f"{prefix}.rows"] = None
        return
    # A named index is data (Draft standings index on Rank, which ties share),
    # so it becomes a column rather than being dropped.
    if (key and key not in df.columns) or (not key and df.index.name is not None):
        df = df.reset_index()
    g[f"{prefix}.rows"] = int(len(df))
    cols = [c for c in (columns or df.columns) if c in df.columns and c != key]
    g[f"{prefix}.columns"] = [str(c) for c in cols]
    # Ids come from the column itself: `iterrows` upcasts an all-numeric row to
    # float, which would turn entry 7 into "7.0" whenever no text column exists.
    ids = [scalar(v) for v in df[key].tolist()] if key else list(range(len(df)))
    for rid, (_, row) in zip(ids, df.iterrows()):
        for c in cols:
            g[f"{prefix}.{rid}.{c}"] = scalar(row[c])


def week_items(g: Dict[str, Any], prefix: str, items: Iterable[Any]) -> None:
    order = []
    for item in items or []:
        d = asdict(item) if is_dataclass(item) else dict(item)
        k = d.get("key")
        order.append(k)
        for field in ("status", "verdict", "detail", "page", "section"):
            g[f"{prefix}.{k}.{field}"] = scalar(d.get(field))
        g[f"{prefix}.{k}.evidence"] = scalar(d.get("evidence") or {})
    g[f"{prefix}.order"] = order


class _Capture:
    """Stands in for `st` inside a renderer and records what it was asked to say."""

    def __init__(self):
        self.messages: List[tuple] = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.messages.append((name, scalar(args[0]) if args else None))
            return mock.MagicMock()
        return record


@contextlib.contextmanager
def _captured_season_odds():
    """Run a Season Odds renderer and keep the simulation it would have drawn.

    Phase 0 deliberately does not refactor: the odds pipeline lives inside the
    render functions, so the harness swaps their `st` and `_render` rather than
    re-implementing the glue -- a second copy of it would freeze the copy.
    """
    from scripts.common import season_odds

    out: Dict[str, Any] = {}
    cap = _Capture()

    def fake_render(sim, names, **kwargs):
        out["sim"] = sim
        out["kwargs"] = kwargs

    with mock.patch.object(season_odds, "st", cap), \
            mock.patch.object(season_odds, "_render", fake_render):
        yield out
    out["messages"] = cap.messages


def season_odds_figures(g: Dict[str, Any], prefix: str, run: Callable[[], None]) -> None:
    with _captured_season_odds() as out:
        run()
    g[f"{prefix}.messages"] = scalar(out.get("messages"))
    sim = out.get("sim")
    if sim is None:
        g[f"{prefix}.simulated"] = False
        return
    g[f"{prefix}.simulated"] = True
    for k, v in sorted((out.get("kwargs") or {}).items()):
        g[f"{prefix}.kwargs.{k}"] = scalar(v)
    key = next((c for c in ("league_entry", "entry", "Team_ID", "team")
                if c in sim.columns), None)
    frame_figures(g, f"{prefix}.sim", sim, key=key)


# ---------------------------------------------------------------------------
# The projection engine -- what every page scores on
# ---------------------------------------------------------------------------
def engine_figures(g: Dict[str, Any], gameweek: int, rotowire_url: str) -> None:
    from scripts.common.player_pool import blended_pool

    pool = blended_pool(gameweek, rotowire_url)
    g["engine.rows"] = int(len(pool))
    if pool.empty:
        return
    for c in ENGINE_COLUMNS:
        if c in pool.columns:
            col = pd.to_numeric(pool[c], errors="coerce")
            g[f"engine.sum.{c}"] = scalar(col.sum())
            g[f"engine.nonnull.{c}"] = int(col.notna().sum())
    g["engine.priced"] = int((pd.to_numeric(pool.get("Proj"), errors="coerce") > 0).sum()) \
        if "Proj" in pool.columns else None
    if "Proj_Src" in pool.columns:
        for src, n in pool["Proj_Src"].fillna("none").value_counts().sort_index().items():
            g[f"engine.src.{src}"] = int(n)
    keyed = pool.dropna(subset=["Player_Code"]) if "Player_Code" in pool.columns else pool
    g["engine.keyed_rows"] = int(len(keyed))
    frame_figures(g, "engine.player", keyed, key="Player_Code",
                  columns=[c for c in ENGINE_COLUMNS + ("Proj_Src",) if c in pool.columns])


# ---------------------------------------------------------------------------
# Draft Home (+ My Week)
# ---------------------------------------------------------------------------
def draft_home_figures(g: Dict[str, Any], league_id: int, team_id: int,
                       gameweek: int) -> None:
    from scripts.common.fpl_draft_api import (get_draft_transaction_window,
                                              get_league_waiver_order)
    from scripts.common.season_odds import render_draft_season_odds
    from scripts.draft import home as draft_home
    from scripts.draft import my_week as draft_week

    p = "draft"
    standings = draft_home.get_fpl_draft_league_standings(
        league_id, show_luck_adjusted_stats=False)
    # No entry id on this frame, and Rank ties (method="min"), so rows are keyed
    # by position -- which is also the order the table renders in.
    frame_figures(g, f"{p}.standings", standings)

    luck = draft_home.get_fpl_draft_league_standings(
        league_id, show_luck_adjusted_stats=True)
    frame_figures(g, f"{p}.luck", luck)

    g[f"{p}.streaks"] = scalar(draft_home._compute_draft_current_streaks(league_id))

    window = get_draft_transaction_window(league_id)
    g[f"{p}.window"] = scalar(window)
    g[f"{p}.waiver_order"] = scalar(get_league_waiver_order(league_id))

    season_odds_figures(g, f"{p}.season_odds",
                        lambda: render_draft_season_odds(league_id, gameweek))

    signature = draft_week._squad_signature(league_id, team_id, gameweek)
    items, size, has_xi, plan, sig = draft_week._assemble(
        league_id, team_id, gameweek, {}, confirmed=False, signature=signature)
    g[f"{p}.week.squad_size"] = int(size)
    g[f"{p}.week.has_xi"] = bool(has_xi)
    g[f"{p}.week.signature"] = sig
    week_items(g, f"{p}.week.item", items)


# ---------------------------------------------------------------------------
# Classic Home (+ My Week), per configured league
# ---------------------------------------------------------------------------
def classic_home_figures(g: Dict[str, Any], league_ids: List[int], team_id: Optional[int],
                         gameweek: int) -> None:
    from scripts.classic import home as classic_home
    from scripts.classic import my_week as classic_week
    from scripts.common.luck_analysis import (build_classic_h2h_weekly_scores,
                                              calculate_h2h_streaks)
    from scripts.common.season_odds import (render_classic_h2h_season_odds,
                                            render_classic_points_season_odds)
    from scripts.common.fpl_classic_api import get_all_h2h_league_matches

    for league_id in league_ids:
        p = f"classic.{league_id}"
        data = classic_home.fetch_standings_data(league_id)
        if not data:
            g[f"{p}.loaded"] = False
            continue
        g[f"{p}.loaded"] = True
        scoring = data["scoring_type"]
        standings = data["standings"]
        g[f"{p}.scoring_type"] = scoring
        g[f"{p}.has_next"] = bool(standings.get("has_next"))

        if scoring == "H2H":
            df = classic_home.format_h2h_standings(standings)
            frame_figures(g, f"{p}.standings", df, key="entry_id")
            matches = get_all_h2h_league_matches(league_id)
            weekly = build_classic_h2h_weekly_scores(matches)
            streaks = calculate_h2h_streaks(weekly) if not weekly.empty else None
            frame_figures(g, f"{p}.streaks", streaks,
                          key="Team_ID" if streaks is not None and "Team_ID" in streaks.columns else None)
            frame_figures(g, f"{p}.luck",
                          classic_home.get_classic_h2h_luck_adjusted(league_id, standings))
            g[f"{p}.records"] = scalar(classic_home._season_records(weekly))
            season_odds_figures(g, f"{p}.season_odds", lambda: render_classic_h2h_season_odds(
                league_id, gameweek, standings.get("results") or [], matches or []))
        else:
            df = classic_home.format_classic_standings(standings)
            frame_figures(g, f"{p}.standings", df, key="entry_id")

            def points_odds():
                ids = df["entry_id"].head(10).tolist()
                names = dict(zip(df["entry_id"], df["Team"]))
                try:
                    sample = classic_home.fetch_team_histories(ids, names)
                except Exception:
                    sample = None
                odds_df = df.copy()
                odds_df.attrs["truncated"] = bool(standings.get("has_next"))
                render_classic_points_season_odds(league_id, gameweek, odds_df,
                                                  sigma_sample=sample)
            if not df.empty:
                season_odds_figures(g, f"{p}.season_odds", points_odds)

        if team_id:
            items, plan, size, has_xi, sig = classic_week._assemble(
                int(team_id), gameweek, league_id, scoring == "H2H", "")
            g[f"{p}.week.squad_size"] = int(size)
            g[f"{p}.week.has_xi"] = bool(has_xi)
            g[f"{p}.week.signature"] = sig
            g[f"{p}.week.plan"] = scalar(plan)
            week_items(g, f"{p}.week.item", items)


# ---------------------------------------------------------------------------
def compute_golden(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Every frozen figure, from a recording's `meta` (gameweek, ids, URL)."""
    g: Dict[str, Any] = {}
    gw = int(meta["gameweek"])
    sections = {
        "engine": lambda: engine_figures(g, gw, meta.get("rotowire_url") or ""),
        "draft": lambda: (draft_home_figures(g, int(meta["draft_league_id"]),
                                             int(meta["draft_team_id"]), gw)
                          if meta.get("draft_league_id") and meta.get("draft_team_id")
                          else None),
        "classic": lambda: classic_home_figures(
            g, [int(x) for x in meta.get("classic_league_ids") or []],
            meta.get("classic_team_id"), gw),
    }
    for name, run in sections.items():
        try:
            run()
            g[f"_section.{name}"] = "ok"
        except Exception as exc:  # a broken section is a figure, not a crash
            g[f"_section.{name}"] = f"error: {type(exc).__name__}: {exc}"
    return g
