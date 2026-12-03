"""
Player Matching Module

Provides canonical name normalization and the fuzzy merge that attaches
Rotowire projections to an FPL roster.

For resolving a name to a player, prefer ``ReferenceMatcher``
(``scripts/common/name_matching.py``): every tier below the first is scoped by
team and position, and one reference row is given to at most one player.

The key insight is that FPL names often contain accents (e.g., "Raúl Jiménez")
while Rotowire uses ASCII names (e.g., "Raul Jimenez"). By normalizing both
to a canonical form, we can match players reliably.
"""

from fuzzywuzzy import process, fuzz
import numpy as np
import pandas as pd

from scripts.common.text_helpers import (
    PLAYER_ALIASES,
    canonical_normalize,
    _clean_player_name,
    _map_position_to_rw,
    _norm_text,
    _strip_accents,
    _to_short_team_code,
)


# ``PlayerRecord``, ``PlayerRegistry``, ``get_player_registry`` and
# ``add_normalized_name_column`` were removed on 2026-10-30.
#
# The registry was built from the **Draft** bootstrap and stamped its ids as
# ``Player_ID``, which is the one id space the rest of the app does not speak:
# `draft.premierleague.com` and `fantasy.premierleague.com` number 64 of 669
# players differently, so an id from it resolves to a real but wrong player
# downstream, silently. Nothing in the app ever called it -- only its own tests
# did -- so it was not a live bug but a loaded one: the first caller would have
# reintroduced the failure `scripts/common/element_ids.py` exists for.
#
# ``add_normalized_name_column`` and ``normalize_for_merge`` had no callers at
# all. Left deleted rather than deprecated so a future caller cannot reach for
# them; `ReferenceMatcher` (`name_matching.py`) is the supported way to resolve
# a name, and the element id is carried, never re-derived.


# =============================================================================
# FUZZY MATCHING & MERGE FUNCTIONS (merged from utils.py Section 8)
# =============================================================================

# ``_backfill_player_ids`` was removed on 2026-10-30.
#
# It filled a missing ``Player_ID`` by scoring names with ``fuzz.WRatio`` at a
# threshold of 85, falling through team+position to position to **the whole
# league** -- the shape that gave Alex Palmer (backup GK) Cole Palmer's numbers,
# and the pattern CLAUDE.md bans outright. Comments at ``analytics`` and in the
# Waiver Wire already said not to use it.
#
# It could only go once the id it was patching over actually survived: the merge
# below used to take every field from the projection source and drop the
# caller's id, which is what created the gap. With ``_IDENTITY_COLS`` carried
# unconditionally and Rotowire resolved at the fetch boundary, measured on the
# live roster the name merge resolves 15 of 15 and this filled **0**.
#
# A name the merges genuinely cannot reach should now fall through to no id and
# degrade, rather than be guessed at league-wide scope.


#: Copied from the FPL side on every merge, whether or not the caller asks.
#:
#: A matched row otherwise takes *all* its fields from the projection source,
#: which publishes names and no ids -- so the element id the caller already had
#: was discarded, and anything keyed on it downstream silently did nothing.
#: `carry_cols=['Player_ID']` was the workaround, and **four of six callsites
#: used it while two forgot** -- the two that run pre-deadline, which is when a
#: projection is read. That is the recurring shape of this bug in this codebase,
#: so the fix belongs inside the function where no caller can forget it, the
#: same reasoning as locked-player filtering living inside
#: `_compute_transfer_suggestions`.
_IDENTITY_COLS = ("Player_ID", "Player_Code")


def merge_fpl_players_and_projections(fpl_players_df, projections_df,
                                      fuzzy_threshold=80, lower_fuzzy_threshold=60,
                                      carry_cols=None):
    """
    Robust merge of FPL players (Player/Team/Position) with projections.
    - Normalizes projections_df to RotoWire schema inside the function.
    - Uses canonical name normalization (strips accents) for reliable matching.
    - Tries exact match on normalized names first, then falls back to fuzzy matching.
    - Returns a table with players that *did* or *did not* match; unmatched get NA fields.

    carry_cols: extra FPL-side columns to copy onto the output rows. The
    identity columns in `_IDENTITY_COLS` are copied unconditionally, so a
    caller no longer has to ask for the element id -- passing it remains
    harmless.

    A matched row takes its 'Player' from the *projection* source, so anything
    keyed on the FPL name is lost here; join on the id, which now survives.
    """

    # -------- normalize projections to RW schema --------
    def _normalize_proj(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # case-insensitive rename - avoid duplicates by tracking which targets are used
        rename = {}
        targets_used = set()
        for c in df.columns:
            lc = c.strip().lower()
            target = None
            if lc in ('player', 'name', 'player_name'):                     target = 'Player'
            elif lc in ('team', 'team_short', 'teamname', 'team_name'):     target = 'Team'
            elif lc in ('matchup', 'fixture', 'opp', 'opponent'):           target = 'Matchup'
            elif lc in ('position', 'pos'):                                 target = 'Position'
            elif lc in ('points', 'point', 'proj', 'projection'):           target = 'Points'
            elif lc in ('pos rank','pos_rank','position rank','position_rank'):
                target = 'Pos Rank'
            elif lc in ('price',):                                          target = 'Price'
            elif lc in ('tsb','tsb%','tsb %','ownership'):                  target = 'TSB %'
            # Only rename if target not already used (avoid duplicate columns)
            if target and target not in targets_used:
                rename[c] = target
                targets_used.add(target)
        if rename:
            df = df.rename(columns=rename)

        # ensure required columns exist
        req_defaults = {
            'Player': None,
            'Team': None,
            'Matchup': '',
            'Position': None,
            'Points': np.nan,
            'Pos Rank': 'NA'
        }
        for k, v in req_defaults.items():
            if k not in df.columns:
                df[k] = v

        # optional (don't fail if they don't exist)
        if 'Price' not in df.columns:
            df['Price'] = np.nan
        if 'TSB %' not in df.columns:
            df['TSB %'] = np.nan

        # numeric coercions
        df['Points'] = pd.to_numeric(df['Points'], errors='coerce')
        # leave Pos Rank as-is; we'll handle at the end

        # return only the columns we use/expect
        keep = ['Player','Team','Matchup','Position','Points','Pos Rank','Price','TSB %']
        return df[[c for c in keep if c in df.columns]]

    proj_norm = _normalize_proj(projections_df)

    if 'Player' not in proj_norm.columns:
        raise ValueError(f"Normalized projections missing 'Player' column. Have: {list(proj_norm.columns)}")

    # -------- iterate FPL rows and assemble output --------
    out = []
    # case-insensitive accessors for FPL columns
    fpl_cols = {c.lower(): c for c in fpl_players_df.columns}
    need = {'player','team','position'}
    missing = need - set(fpl_cols.keys())
    if missing:
        raise ValueError(
            "fpl_players_df must include columns ['Player','Team','Position'] "
            f"(case-insensitive). Missing: {sorted(missing)}. "
            f"Columns seen: {list(fpl_players_df.columns)}"
        )

    # One reference row per player, every loose tier scoped to club and
    # position: `_claim_reference_rows`, the protocol every other cross-source
    # merge goes through. The fuzzy ladder this replaces let one Rotowire row be
    # claimed again and again, and fell back to a cross-club match on a shared
    # token -- live it gave nine rows to two to four players each: Zubimendi
    # held Odegaard's projection, all three Arsenal Gabriels shared one row, and
    # four Rayans shared Bournemouth's, Cherki's bench card reading "BOU".
    # An exact full name still crosses clubs (tier 6), for a transfer one
    # source has not caught up with.
    from scripts.common.analytics import _claim_reference_rows
    web_src = fpl_cols.get('web_name')
    probe = pd.DataFrame({
        'Player': fpl_players_df[fpl_cols['player']].astype(str).values,
        'Web_Name': (fpl_players_df[web_src].astype(str).values if web_src
                     else fpl_players_df[fpl_cols['player']].astype(str).values),
        'Team': fpl_players_df[fpl_cols['team']].values,
        'Position': fpl_players_df[fpl_cols['position']].values,
    })
    ref = proj_norm.reset_index(drop=True)
    claims = _claim_reference_rows(
        probe, ref, name_col='Player', ref_name_col='Player', ref_team_col='Team',
        allow_cross_team_exact=True, source_name='projections -> squad') if len(probe) else {}

    for pos, (_, r) in enumerate(fpl_players_df.iterrows()):
        fpl_player = r[fpl_cols['player']]
        fpl_team = r[fpl_cols['team']]
        fpl_position = r[fpl_cols['position']]
        match = pos in claims

        if match:
            mrow = ref.loc[claims[pos]]
            row = {
                'Player': mrow.get('Player'),
                'Team': mrow.get('Team'),
                'Matchup': mrow.get('Matchup', ''),
                'Position': mrow.get('Position'),
                'Price': mrow.get('Price', np.nan),
                'TSB %': mrow.get('TSB %', np.nan),
                'Points': mrow.get('Points'),
                'Pos Rank': mrow.get('Pos Rank', 'NA')
            }
        else:
            # keep the original FPL row but with NA projections
            row = {
                'Player': fpl_player,
                'Team': fpl_team,
                # Empty, not "N/A". Rotowire lists only expected starters, so
                # this branch is every squad player it left out -- and a fixture
                # is a property of the club, which is perfectly well known. The
                # pages backfill it from the fixture list via attach_matchups();
                # where one forgets, an empty cell renders as nothing, while
                # "N/A" renders as a confident statement that the club has no
                # fixture. The module's own other default here is already ''.
                'Matchup': '',
                'Position': fpl_position,
                'Price': np.nan,
                'TSB %': np.nan,
                'Points': np.nan,
                'Pos Rank': 'NA'
            }

        # Identity first, then whatever else the caller asked for. A caller
        # naming an identity column in carry_cols is a no-op, not a conflict.
        for col in tuple(_IDENTITY_COLS) + tuple(carry_cols or []):
            if col in fpl_players_df.columns and col not in row:
                row[col] = r[col]

        out.append(row)

    merged = pd.DataFrame(out)

    # clean Pos Rank => ints or 'NA'
    pr = pd.to_numeric(merged['Pos Rank'], errors='coerce')
    pr = pr.round().astype('Int64')  # pandas nullable int
    # convert to object with 'NA' for missing
    merged['Pos Rank'] = pr.astype(object).where(pr.notna(), 'NA')

    # final column order (don't fail if some are missing)
    order = ['Player','Team','Matchup','Position','Price','TSB %','Points','Pos Rank']
    for col in tuple(_IDENTITY_COLS) + tuple(carry_cols or []):
        if col in merged.columns and col not in order:
            order.append(col)
    merged = merged[[c for c in order if c in merged.columns]]

    # 1-based index
    merged.index = pd.RangeIndex(start=1, stop=len(merged) + 1, step=1)
    return merged



def normalize_fpl_players_to_rotowire_schema(fpl_df: pd.DataFrame,
                                             teams_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Convert an FPL players DataFrame (from bootstrap-static or your in-app tables) into
    the RotoWire-aligned schema.

    Expected columns (we handle flexible inputs):
      - Player name source: ('Player') OR ('first_name' + 'second_name') OR ('web_name')
      - Team source: ('Team') OR numeric `team` id (with teams_df) OR already short code
      - Position source: ('Position') OR numeric `element_type` OR text variants.

    Returns DF with at least: ['Player','Team','Position','Player_ID','Team_Short','Player_Clean']
    (we keep other columns you had, too).
    """
    df = fpl_df.copy()

    # Column finder (case-insensitive)
    cmap = {c.lower(): c for c in df.columns}
    def _c(name):
        return cmap.get(name.lower())

    # --- Player name ---
    player_col = _c("Player")
    if player_col is None:
        fn, sn, wn = _c("first_name"), _c("second_name"), _c("web_name")
        if fn and sn:
            df["Player"] = (df[fn].astype(str).str.strip() + " " + df[sn].astype(str).str.strip()).str.strip()
        elif wn:
            df["Player"] = df[wn].astype(str).str.strip()
        else:
            raise ValueError("FPL df needs 'Player' or ('first_name' and 'second_name') or 'web_name'.")
    elif player_col != "Player":
        # Rename to canonical 'Player' column
        df.rename(columns={player_col: "Player"}, inplace=True)

    # --- Team ---
    # Prefer short codes; if the frame has numeric 'team' id + teams_df (bootstrap teams), we can map.
    team_col = _c("Team")
    if team_col is None:
        # Check for various team column names: 'team' (numeric ID) or 'team_name' (full name)
        team_src = _c("team") or _c("team_name") or _c("team_short")
        if team_src is not None:
            # Convert to short code format
            if teams_df is None or not {"id", "short_name"}.issubset(set(teams_df.columns)):
                df["Team"] = df[team_src].apply(lambda v: _to_short_team_code(v, teams_df=None))
            else:
                df["Team"] = df[team_src].apply(lambda v: _to_short_team_code(v, teams_df=teams_df))
        else:
            # If there's no team col at all, create empty; you can fill later
            df["Team"] = ""
    elif team_col != "Team":
        # Rename to canonical 'Team' column and ensure it's converted to short codes
        df.rename(columns={team_col: "Team"}, inplace=True)
        df["Team"] = df["Team"].apply(lambda v: _to_short_team_code(v, teams_df=teams_df))

    # --- Position ---
    pos_col = _c("Position")
    if pos_col is None:
        pos_src = _c("element_type") or _c("pos") or _c("position_abbrv") or _c("position")
        if pos_src is None:
            raise ValueError("FPL df needs 'Position' or a mappable source like 'element_type' or 'pos'.")
        df["Position"] = df[pos_src].apply(_map_position_to_rw)
    elif pos_col != "Position":
        # Rename to canonical 'Position' column
        df.rename(columns={pos_col: "Position"}, inplace=True)

    # --- Player_ID (optional if present) ---
    pid_col = _c("id") or _c("player_id")
    if pid_col:
        df.rename(columns={pid_col: "Player_ID"}, inplace=True)

    # Normalize values / helpers
    df["Player"] = df["Player"].astype(str).str.strip()
    df["Team_Short"] = df["Team"].apply(_to_short_team_code)
    df["Player_Clean"] = df["Player"].map(_clean_player_name)

    # Reorder helpful basics at front if present
    front = [c for c in ["Player_ID","Player","Team","Position","Team_Short","Player_Clean"] if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    df = df[front + rest]

    return df


def normalize_rotowire_players(rotowire_df: pd.DataFrame) -> pd.DataFrame:
    """
    Take your RotoWire projections DataFrame in any reasonable form and return:
    columns ['Player','Team','Position', ...], plus helper columns:
    - 'Team_Short' (3-letter code)
    - 'Player_Clean' (accent- and punctuation-stripped lower key)
    No columns are dropped; we just add/fix and standardize casing.
    """
    df = rotowire_df.copy()

    # Unify column names (case-insensitive)
    colmap = {c.lower(): c for c in df.columns}
    def _get(col):
        for k in colmap:
            if k == col.lower():
                return colmap[k]
        return None

    # Ensure the three core columns exist
    pcol = _get("player") or _get("name")
    tcol = _get("team")
    ccol = _get("position") or _get("pos")

    if pcol is None or tcol is None or ccol is None:
        raise ValueError("RotoWire df must contain columns for player, team, and position.")

    # Standardize names
    if pcol != "Player":
        df.rename(columns={pcol: "Player"}, inplace=True)
    if tcol != "Team":
        df.rename(columns={tcol: "Team"}, inplace=True)
    if ccol != "Position":
        df.rename(columns={ccol: "Position"}, inplace=True)

    # Normalize values
    df["Player"] = df["Player"].astype(str).map(lambda s: s.strip())
    df["Team_Short"] = df["Team"].apply(_to_short_team_code)
    df["Position"] = df["Position"].apply(_map_position_to_rw)
    df["Player_Clean"] = df["Player"].map(_clean_player_name)

    return df



# ---------------------------------------------------------------------------
# Tiered reference matching
# ---------------------------------------------------------------------------
#
# ReferenceMatcher and its helpers now live in ``name_matching.py``, which is
# Streamlit-free so the projection engine and the GitHub Actions snapshot
# collector can import it. Re-exported here because this module is the
# documented home of cross-source matching and every existing callsite (and
# ``tests/common/test_player_matching.py``) imports them from here.
from scripts.common.name_matching import (  # noqa: F401  (re-export)
    ReferenceMatcher,
    _hyphen_split_normalize,
    _name_tokens,
)
