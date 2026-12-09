# scripts/fpl/league_setup.py
#
# Streamlit "League Setup" admin page: set and lock the Draft/Classic
# league and team IDs used throughout the app. Values are validated against
# the live FPL APIs (resolving league/team names) before being saved to
# league_settings.json (gitignored, local-only — see scripts/common/league_config.py).

# Every lookup, save and archive is in league_setup_service, which the API
# calls too; this module only draws it.

import streamlit as st
import streamlit.components.v1 as components

from scripts.common.league_config import load_settings, DEFAULT_SETTINGS
from scripts.fpl import league_setup_service as service

_SEASON_RE = service.SEASON_RE

# The helpers this page used to own, re-exported under their old names.
_archive_replaced_draft_league = service.archive_replaced_draft_league
_archive_replaced_classic_leagues = service.archive_replaced_classic_leagues
_lookup_draft_team_name = service.lookup_draft_team_name
_upsert_history_entry = service.upsert_draft_history
_remove_history_entry = service.remove_draft_history
_upsert_classic_history_entry = service.upsert_classic_history
_remove_classic_history_entry = service.remove_classic_history
_normalize_cookie = service.normalize_cookie


# =================================================================
# Scroll-position helpers
# =================================================================
# A plain st.rerun() snaps the browser back to the top of the page, which is
# jarring when you're deep in a column (Classic history, several fields down)
# and just clicked something. _rerun_scrolled_to() remembers which column you
# were in and _apply_pending_scroll() scrolls back there after the rerun.

def _rerun_scrolled_to(anchor_id: str):
    st.session_state["_lsu_scroll_to"] = anchor_id
    st.rerun()


def _anchor(anchor_id: str):
    st.markdown(f'<div id="{anchor_id}"></div>', unsafe_allow_html=True)


def _apply_pending_scroll():
    target = st.session_state.pop("_lsu_scroll_to", None)
    if not target:
        return
    # components.html renders in its own iframe, so the script must reach
    # into window.parent to find the anchor in the actual page. A short
    # retry loop covers the case where this component mounts slightly before
    # the rest of the rerun's DOM has painted.
    components.html(
        f"""
        <script>
        (function() {{
            const tryScroll = (attemptsLeft) => {{
                const doc = window.parent.document;
                const el = doc.getElementById("{target}");
                if (el) {{
                    el.scrollIntoView({{block: "start"}});
                }} else if (attemptsLeft > 0) {{
                    setTimeout(() => tryScroll(attemptsLeft - 1), 50);
                }}
            }};
            tryScroll(10);
        }})();
        </script>
        """,
        height=0,
    )


def show_league_setup_page():
    st.title("League Setup")
    st.caption(
        "Set your Draft and Classic league/team IDs here instead of editing `.env` by hand. "
        "Values are validated against the live FPL APIs, then locked to prevent accidental changes. "
        "Saved to `league_settings.json` on this machine (not committed to git)."
    )

    settings = load_settings()
    _show_season_nudge_banner(settings)

    st.divider()

    col_draft, col_classic = st.columns(2)
    with col_draft:
        _anchor("col-draft")
        _show_draft_section(settings)
        st.divider()
        _show_draft_history_section(settings)
    with col_classic:
        _anchor("col-classic")
        _show_classic_section(settings)
        st.divider()
        _show_classic_history_section(settings)
        st.divider()
        _anchor("col-fpl-account")
        _show_fpl_account_section()

    _apply_pending_scroll()


def _show_season_nudge_banner(settings: dict):
    """If a locked section hasn't been re-confirmed since the PL season last
    rolled over, nudge the user to double-check it — a proactive warning that
    fires earlier than reachability alone (an old ID can keep resolving right
    up until a commissioner actually recreates the league)."""
    current_season = service.season_label()
    stale_sections = service.stale_sections(settings)

    if stale_sections:
        st.info(
            f"📅 A new season may have started since you last confirmed your "
            f"{' and '.join(stale_sections)} league IDs (current season: {current_season}). "
            "Please double-check they're still correct below."
        )


# =================================================================
# Draft
# =================================================================

def _show_draft_section(settings: dict):
    st.header("📋 Draft")
    draft = settings.get("draft", DEFAULT_SETTINGS["draft"])

    is_locked = draft.get("locked") and not st.session_state.get("draft_unlocked")
    if is_locked:
        _show_draft_locked_view(draft)
    else:
        _show_draft_edit_form(draft)


def _show_draft_locked_view(draft: dict):
    status = service.draft_status({"draft": draft})
    league_id, team_id, team_name = status["league_id"], status["team_id"], status["team_name"]
    if not status["reachable"]:
        season_label = status["archived_as"]
        st.warning(
            f"⚠️ **League ID {league_id} no longer resolves** — archived under `{season_label}` "
            "in Draft League History below. Draft leagues don't carry over between seasons; "
            "create this season's league at "
            "[draft.premierleague.com](https://draft.premierleague.com), then unlock to enter "
            "its ID."
        )
    else:
        st.success(
            f"**League ID:** {league_id}  \n"
            f"**Your Team:** {team_name} (ID {team_id})"
        )

    if st.session_state.get("draft_unlock_pending"):
        st.warning(
            "Unlocking lets you change the Draft league/team ID. This affects live data "
            "across the app (Waiver Wire, Team Analysis, League Analysis, etc.). Are you sure?"
        )
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("Yes, unlock", key="draft_unlock_confirm", type="primary"):
                st.session_state["draft_unlock_pending"] = False
                st.session_state["draft_unlocked"] = True
                _rerun_scrolled_to("col-draft")
        with col2:
            if st.button("Cancel", key="draft_unlock_cancel"):
                st.session_state["draft_unlock_pending"] = False
                _rerun_scrolled_to("col-draft")
    else:
        if st.button("Unlock to Edit", key="draft_unlock_start"):
            st.session_state["draft_unlock_pending"] = True
            _rerun_scrolled_to("col-draft")


def _show_draft_edit_form(draft: dict):
    st.caption(
        "Enter your Draft league ID, look it up to confirm it resolves, then pick your team "
        "from the list — no need to know your numeric entry ID."
    )

    league_id_input = st.text_input(
        "Draft League ID",
        value=str(draft.get("league_id") or ""),
        key="draft_league_id_input",
    )

    if st.button("Look Up League", key="draft_lookup_btn"):
        league_id_input = league_id_input.strip()
        if not league_id_input.isdigit():
            st.error("Please enter a numeric league ID.")
        else:
            league_id = int(league_id_input)
            try:
                with st.spinner("Looking up league..."):
                    entries = service.lookup_draft_league(league_id)
            except LookupError:
                entries = {}
            if not entries:
                st.error(
                    "Could not resolve that league ID. Draft leagues don't carry over "
                    "between seasons — make sure you've created this season's league at "
                    "[draft.premierleague.com](https://draft.premierleague.com) and are using its ID."
                )
                st.session_state.pop("draft_lookup_entries", None)
            else:
                st.session_state["draft_lookup_league_id"] = league_id
                st.session_state["draft_lookup_entries"] = entries
                st.success(f"Found {len(entries)} teams in this league.")

    entries = st.session_state.get("draft_lookup_entries")
    if entries:
        team_names = list(entries.values())
        default_idx = 0
        if draft.get("team_name") in team_names:
            default_idx = team_names.index(draft.get("team_name"))
        chosen_name = st.selectbox(
            "Which team is yours?",
            options=team_names,
            index=default_idx,
            key="draft_team_select",
        )
        chosen_id = next(eid for eid, name in entries.items() if name == chosen_name)
        st.caption(f"Selected team entry ID: {chosen_id}")

        if st.button("Save & Lock", key="draft_save_btn", type="primary"):
            try:
                service.save_draft(st.session_state["draft_lookup_league_id"], int(chosen_id))
                st.session_state.pop("draft_lookup_entries", None)
                st.session_state.pop("draft_lookup_league_id", None)
                st.session_state["draft_unlocked"] = False
                st.success("Draft league/team saved and locked!")
                _rerun_scrolled_to("col-draft")
            except (LookupError, ValueError, OSError) as e:
                st.error(f"Failed to save settings: {e}")


# =================================================================
# Draft — cross-season history
# =================================================================

def _clear_history_lookup_state():
    for key in (
        "history_new_season",
        "history_manual_stats_team", "history_manual_stats_rank", "history_manual_stats_points",
        "history_manual_stats_wins", "history_manual_stats_draws", "history_manual_stats_losses",
        "history_manual_overwrite_pending",
    ):
        st.session_state.pop(key, None)


def _show_draft_history_section(settings: dict):
    st.subheader("📜 Draft League History")
    st.caption(
        "Draft leagues are recreated every season, so old league IDs are easy to lose once "
        "you roll over to a new one. Save past seasons here so Season Wrapped's cross-season "
        "history (\"Looking Back\") and your career-arc chart keep working."
    )

    draft = settings.get("draft", DEFAULT_SETTINGS["draft"])
    json_seasons = {h["season"] for h in draft.get("history", [])}
    merged = service.draft_history_rows(settings)

    if not merged:
        st.caption("No past seasons saved yet.")
    else:
        for entry in merged:
            col1, col2 = st.columns([4, 1])
            with col1:
                team_label = entry.get("team_name") or "Unresolved team"
                manual_stats = entry.get("manual_stats")
                if manual_stats:
                    line = (
                        f"**{entry['season']}** — {team_label} — "
                        f"Rank #{manual_stats.get('rank', '?')}, {manual_stats.get('total_points', 0)} pts "
                        f"({manual_stats.get('wins', 0)}-{manual_stats.get('draws', 0)}-{manual_stats.get('losses', 0)}) "
                        f"— *manually entered*"
                    )
                else:
                    line = f"**{entry['season']}** — {team_label} (League ID {entry['league_id']})"
                    if entry.get("_env_only"):
                        line += "  \n*From `.env` — not yet saved here*"
                st.markdown(line)
            with col2:
                if entry.get("_env_only"):
                    if st.button("Save here", key=f"history_save_{entry['season']}"):
                        with st.spinner("Resolving team..."):
                            service.save_env_draft_history(entry["season"])
                        _rerun_scrolled_to("col-draft")
                else:
                    if st.button("Remove", key=f"history_remove_{entry['season']}"):
                        _remove_history_entry(entry["season"])
                        _rerun_scrolled_to("col-draft")

    with st.expander("➕ Add a past season", expanded=False):
        st.caption(
            "League IDs are already gone once a season ends, so live lookup can't recover them — "
            "enter the final standings directly, e.g. from a saved Season Wrapped PDF export. This "
            "is a backstop for seasons that predate the automatic archiving above; going forward, "
            "your league is snapshotted automatically once a season completes."
        )
        season_input = st.text_input("Season (e.g. 2024/25)", key="history_new_season")
        season_clean = season_input.strip()
        season_valid = bool(_SEASON_RE.match(season_clean)) if season_clean else False
        if season_clean and not season_valid:
            st.error("Season must look like `2024/25`.")

        manual_team_name = st.text_input("Team name", key="history_manual_stats_team")
        col_r, col_p = st.columns(2)
        with col_r:
            manual_rank = st.number_input("Final Rank", min_value=1, step=1, key="history_manual_stats_rank")
        with col_p:
            manual_points = st.number_input("Total Points", min_value=0, step=1, key="history_manual_stats_points")
        col_w, col_d, col_l = st.columns(3)
        with col_w:
            manual_wins = st.number_input("Wins", min_value=0, step=1, key="history_manual_stats_wins")
        with col_d:
            manual_draws = st.number_input("Draws", min_value=0, step=1, key="history_manual_stats_draws")
        with col_l:
            manual_losses = st.number_input("Losses", min_value=0, step=1, key="history_manual_stats_losses")

        is_duplicate = season_valid and season_clean in json_seasons
        add_disabled = not season_valid or not manual_team_name.strip()

        if is_duplicate and not st.session_state.get("history_manual_overwrite_pending"):
            st.warning(f"`{season_clean}` is already saved — adding again will overwrite it.")
            if st.button("Overwrite existing entry", key="history_manual_overwrite_btn", disabled=add_disabled):
                st.session_state["history_manual_overwrite_pending"] = True
                _rerun_scrolled_to("col-draft")
        else:
            if st.button("Add to History", key="history_add_manual_btn", type="primary", disabled=add_disabled):
                try:
                    service.add_manual_draft_history(
                        season_clean, manual_team_name, manual_rank, manual_points,
                        manual_wins, manual_draws, manual_losses, overwrite=True,
                    )
                    _clear_history_lookup_state()
                    st.success(f"Saved {season_clean}.")
                    _rerun_scrolled_to("col-draft")
                except (ValueError, FileExistsError) as e:
                    st.error(str(e))


# =================================================================
# Classic
# =================================================================

def _show_classic_section(settings: dict):
    st.header("🏆 Classic")
    classic = settings.get("classic", DEFAULT_SETTINGS["classic"])

    is_locked = classic.get("locked") and not st.session_state.get("classic_unlocked")
    if is_locked:
        _show_classic_locked_view(classic)
    else:
        _show_classic_edit_form(classic)


def _show_classic_locked_view(classic: dict):
    status = service.classic_status({"classic": classic})
    team_id, team_name = status["team_id"], status["team_name"]
    ok_leagues, stale_leagues = status["ok_leagues"], status["stale_leagues"]
    season_label = status["archived_as"] or classic.get("last_confirmed_season") or service.season_label()

    if stale_leagues:
        stale_str = ", ".join(f"{l.get('name') or 'Unnamed'} (ID {l.get('id')})" for l in stale_leagues)
        st.warning(
            f"⚠️ **No longer resolves:** {stale_str} — archived under `{season_label}` in "
            "Classic League History below. Private mini-leagues are sometimes recreated with a "
            "new ID each season; find the current one on "
            "[fantasy.premierleague.com](https://fantasy.premierleague.com), then unlock to "
            "update it."
        )

    if ok_leagues:
        # Match Draft's single-line "League ID: X" format when there's only one
        # league — the "Leagues:" bulleted list is only useful once there's
        # actually more than one to distinguish between.
        if len(ok_leagues) == 1:
            leagues_display = f"**League ID:** {ok_leagues[0].get('id')}"
        else:
            leagues_str = "  \n".join(f"- {l.get('name') or 'Unnamed'} (ID {l.get('id')})" for l in ok_leagues)
            leagues_display = f"**Leagues:**  \n{leagues_str}"
        st.success(
            f"{leagues_display}  \n"
            f"**Your Team:** {team_name} (ID {team_id})"
        )
    elif not stale_leagues:
        st.success(f"_No leagues set_  \n**Your Team:** {team_name} (ID {team_id})")

    if st.session_state.get("classic_unlock_pending"):
        st.warning(
            "Unlocking lets you change your Classic league(s)/team ID. This affects live data "
            "across the app (Transfers, Team Analysis, League Analysis, etc.). Are you sure?"
        )
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("Yes, unlock", key="classic_unlock_confirm", type="primary"):
                st.session_state["classic_unlock_pending"] = False
                st.session_state["classic_unlocked"] = True
                _rerun_scrolled_to("col-classic")
        with col2:
            if st.button("Cancel", key="classic_unlock_cancel"):
                st.session_state["classic_unlock_pending"] = False
                _rerun_scrolled_to("col-classic")
    else:
        if st.button("Unlock to Edit", key="classic_unlock_start"):
            st.session_state["classic_unlock_pending"] = True
            _rerun_scrolled_to("col-classic")


def _show_classic_edit_form(classic: dict):
    if "classic_working_leagues" not in st.session_state:
        st.session_state["classic_working_leagues"] = list(classic.get("leagues", []))

    st.subheader("Leagues")
    working_leagues = st.session_state["classic_working_leagues"]

    if working_leagues:
        for i, league in enumerate(working_leagues):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"{league.get('name') or 'Unnamed'} (ID {league.get('id')})")
            with col2:
                if st.button("Remove", key=f"classic_remove_{i}"):
                    working_leagues.pop(i)
                    _rerun_scrolled_to("col-classic")
    else:
        st.caption("No leagues added yet.")

    st.markdown("**Add a league**")
    new_league_id_input = st.text_input("Classic League ID", key="classic_new_league_id")
    if st.button("Look Up League", key="classic_lookup_league_btn"):
        new_league_id_input = new_league_id_input.strip()
        if not new_league_id_input.isdigit():
            st.error("Please enter a numeric league ID.")
        else:
            league_id = int(new_league_id_input)
            try:
                with st.spinner("Looking up league..."):
                    found = service.lookup_classic_league(league_id)
            except LookupError:
                found = None
            if not found:
                st.error(
                    "Could not resolve that Classic league ID on either the Classic or H2H "
                    "endpoint. Double-check it, or note that league IDs aren't guaranteed to "
                    "carry over between seasons."
                )
            else:
                name = found["name"]
                if any(l["id"] == league_id for l in working_leagues):
                    st.info(f'"{name}" is already in your list.')
                else:
                    working_leagues.append({"id": league_id, "name": name})
                    st.success(f'Added "{name}" to your list.')
                    _rerun_scrolled_to("col-classic")

    st.subheader("Your Team")
    team_id_input = st.text_input(
        "Classic Team ID",
        value=str(classic.get("team_id") or ""),
        key="classic_team_id_input",
    )
    if st.button("Look Up Team", key="classic_lookup_team_btn"):
        team_id_input = team_id_input.strip()
        if not team_id_input.isdigit():
            st.error("Please enter a numeric team ID.")
        else:
            team_id = int(team_id_input)
            try:
                with st.spinner("Looking up team..."):
                    found = service.lookup_classic_team(team_id)
            except LookupError:
                found = None
            if not found:
                st.error("Could not resolve that team ID. Please double-check it.")
            else:
                team_name, manager_name = found["team_name"], found["manager_name"]
                st.session_state["classic_team_lookup"] = found
                st.success(f"Found team: {team_name} (Manager: {manager_name})")

    team_lookup = st.session_state.get("classic_team_lookup")
    if team_lookup:
        st.caption(f"Selected team: {team_lookup['team_name']} (Manager: {team_lookup['manager_name']})")

    if st.button("Save & Lock", key="classic_save_btn", type="primary"):
        if not working_leagues:
            st.error("Add at least one Classic league before saving.")
        elif not team_lookup:
            st.error("Look up and confirm your Classic team ID before saving.")
        else:
            try:
                service.save_classic(working_leagues, team_lookup["id"])
                st.session_state.pop("classic_working_leagues", None)
                st.session_state.pop("classic_team_lookup", None)
                st.session_state["classic_unlocked"] = False
                st.success("Classic leagues/team saved and locked!")
                _rerun_scrolled_to("col-classic")
            except (LookupError, ValueError, OSError) as e:
                st.error(f"Failed to save settings: {e}")


# =================================================================
# Classic — cross-season history
# =================================================================

def _clear_classic_history_lookup_state():
    for key in (
        "classic_history_new_season",
        "classic_history_manual_stats_league_name", "classic_history_manual_stats_league_id",
        "classic_history_manual_stats_rank", "classic_history_manual_stats_points",
        "classic_history_manual_overwrite_pending",
    ):
        st.session_state.pop(key, None)


def _show_classic_history_section(settings: dict):
    st.subheader("📜 Classic League History")
    st.caption(
        "Private Classic/H2H mini-leagues are sometimes recreated with a new ID each season — "
        "this is normally archived automatically once a season concludes, or flagged above if a "
        "league has already gone stale. Use this section to add older seasons by hand, or to fix "
        "up an auto-archived entry."
    )

    history = service.classic_history_rows(settings)

    if not history:
        st.caption("No past seasons saved yet.")
    else:
        for entry in history:
            col1, col2 = st.columns([4, 1])
            with col1:
                league_label = entry.get("league_name") or "Unnamed league"
                manual_stats = entry.get("manual_stats")
                if manual_stats:
                    line = (
                        f"**{entry['season']}** — {league_label} — "
                        f"Rank #{manual_stats.get('rank', '?')}, {manual_stats.get('total_points', 0)} pts "
                        f"— *manually entered*"
                    )
                else:
                    line = f"**{entry['season']}** — {league_label} (League ID {entry['league_id']})"
                    if entry.get("_env_only"):
                        line += "  \n*From `.env` — not yet saved here*"
                st.markdown(line)
            with col2:
                if entry.get("_env_only"):
                    if st.button("Save here", key=f"classic_history_save_env_{entry['league_id']}"):
                        service.save_env_classic_history(entry["league_id"])
                        _rerun_scrolled_to("col-classic")
                else:
                    if st.button(
                        "Remove", key=f"classic_history_remove_{entry['season']}_{entry.get('league_id')}"
                    ):
                        _remove_classic_history_entry(entry["season"], entry.get("league_id"))
                        _rerun_scrolled_to("col-classic")

    with st.expander("➕ Add a past season", expanded=False):
        st.caption(
            "League IDs are already gone once a season ends, so live lookup can't recover them — "
            "enter the league name and final standing directly. This is a backstop for seasons "
            "that predate the automatic archiving above; going forward, your leagues are "
            "snapshotted automatically once a season completes."
        )
        season_input = st.text_input("Season (e.g. 2024/25)", key="classic_history_new_season")
        season_clean = season_input.strip()
        season_valid = bool(_SEASON_RE.match(season_clean)) if season_clean else False
        if season_clean and not season_valid:
            st.error("Season must look like `2024/25`.")

        manual_league_name = st.text_input("League name", key="classic_history_manual_stats_league_name")
        manual_league_id_input = st.text_input(
            "League ID (if known, optional)", key="classic_history_manual_stats_league_id"
        )
        col_r, col_p = st.columns(2)
        with col_r:
            manual_rank = st.number_input(
                "Final Rank", min_value=1, step=1, key="classic_history_manual_stats_rank"
            )
        with col_p:
            manual_points = st.number_input(
                "Total Points", min_value=0, step=1, key="classic_history_manual_stats_points"
            )
        # No manual "% Finish" field here — Team Analysis's Season History table
        # already gets that live from FPL's entry-history endpoint (rank_percentage),
        # same as Points/Rank. Only League Placements has no live source.

        manual_league_id_clean = manual_league_id_input.strip()
        manual_league_id = int(manual_league_id_clean) if manual_league_id_clean.isdigit() else None
        is_duplicate = season_valid and any(
            h.get("season") == season_clean and h.get("league_id") == manual_league_id for h in history
        )
        add_disabled = not season_valid or not manual_league_name.strip()

        if is_duplicate and not st.session_state.get("classic_history_manual_overwrite_pending"):
            st.warning(f"`{season_clean}` is already saved for that league ID — adding again will overwrite it.")
            if st.button(
                "Overwrite existing entry", key="classic_history_manual_overwrite_btn", disabled=add_disabled
            ):
                st.session_state["classic_history_manual_overwrite_pending"] = True
                _rerun_scrolled_to("col-classic")
        else:
            if st.button(
                "Add to History", key="classic_history_add_manual_btn", type="primary", disabled=add_disabled
            ):
                try:
                    service.add_manual_classic_history(
                        season_clean, manual_league_name, manual_league_id,
                        manual_rank, manual_points, overwrite=True,
                    )
                    _clear_classic_history_lookup_state()
                    st.success(f"Saved {season_clean}.")
                    _rerun_scrolled_to("col-classic")
                except (ValueError, FileExistsError) as e:
                    st.error(str(e))


# =================================================================
# FPL Account (optional) — the only source of a pre-deadline squad
# =================================================================

def _show_fpl_account_section():
    """Store an FPL session credential for the authenticated my-team endpoint.

    Every public FPL endpoint reports the squad as it stood at the *last*
    deadline: `event/{gw}/picks/` 404s for an upcoming gameweek, `transfers/`
    returns nothing until the deadline passes, and an active chip does not
    appear in `history`. So a squad changed since the last deadline — after a
    wildcard, say — cannot be reconstructed from public data at all. This
    credential is what makes it visible.
    """
    st.subheader("🔐 FPL Account (optional)")
    st.caption(
        "Connect your FPL account to show your **live** squad before a deadline. "
        "Without it, every Classic page can only show the squad you had at the "
        "last deadline — FPL does not publish pending transfers or an active "
        "Wildcard until the next deadline passes."
    )

    auth = service.auth_status()
    connected = auth["connected"]

    if connected and not st.session_state.get("_fpl_auth_editing"):
        cookie_len = auth["cookie_chars"]
        saved_at = (auth["saved_at"] or "")[:16].replace("T", " ")
        st.success(
            f"Connected — session cookie set ({cookie_len} chars)"
            + (f", saved {saved_at} UTC" if saved_at else "")
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Test connection", key="fpl_auth_test_locked"):
                _test_fpl_connection()
        with c2:
            if st.button("Edit", key="fpl_auth_edit"):
                st.session_state["_fpl_auth_editing"] = True
                _rerun_scrolled_to("col-fpl-account")
        with c3:
            if st.button("Disconnect", key="fpl_auth_clear"):
                service.disconnect()
                st.session_state["_fpl_auth_editing"] = False
                _rerun_scrolled_to("col-fpl-account")
        return

    st.warning(
        "This is a **session credential for your FPL account**. It is stored in "
        "plain text in `.fpl_auth.json` on this machine only (gitignored), and is "
        "sent only to `fantasy.premierleague.com`."
    )

    with st.expander("How to get your session cookie", expanded=not connected):
        st.markdown(
            "1. Sign in at [fantasy.premierleague.com](https://fantasy.premierleague.com).\n"
            "2. Open DevTools (**F12** / **⌥⌘I**) → **Network** tab.\n"
            "3. Reload the page and click any request to `fantasy.premierleague.com/api/…`.\n"
            "4. Under **Request Headers**, copy the whole **`Cookie:`** value.\n"
            "5. Paste it below.\n\n"
            "The cookie expires every few weeks — if a page says your sign-in has "
            "expired, repeat these steps."
        )

    cookie = st.text_input(
        "Cookie header",
        value="",
        type="password",
        key="fpl_auth_cookie_input",
        help="The full Cookie value, e.g. pl_profile=...; sessionid=...",
    )
    with st.expander("Advanced"):
        bearer = st.text_input(
            "Bearer token (optional)",
            value="",
            type="password",
            key="fpl_auth_bearer_input",
            help=(
                "Only needed if FPL rejects the cookie alone. Copy the "
                "X-API-Authorization request header, without the leading 'Bearer '."
            ),
        )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Test connection", key="fpl_auth_test"):
            if not cookie.strip():
                st.error("Paste your Cookie header first.")
            else:
                _test_fpl_connection(cookie=cookie, bearer=bearer)
    with c2:
        if st.button("💾 Save", key="fpl_auth_save"):
            if not cookie.strip():
                st.error("Paste your Cookie header first.")
            else:
                service.save_credentials(cookie, bearer)
                st.session_state["_fpl_auth_editing"] = False
                st.success("Saved. Classic pages will now show your live squad.")
                _rerun_scrolled_to("col-fpl-account")


def _test_fpl_connection(cookie: str = None, bearer: str = None):
    """Validate a credential against the live endpoint and report precisely."""
    result = service.test_connection(cookie, bearer)
    (st.success if result["ok"] else st.error)(result["message"])
