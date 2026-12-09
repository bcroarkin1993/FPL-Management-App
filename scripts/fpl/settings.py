# scripts/fpl/settings.py
#
# Streamlit Settings page for configuring all alert types.

import streamlit as st
from scripts.common.alert_config import load_settings
from scripts.fpl import alert_settings_service as service


def show_settings_page():
    st.title("Alert Settings")
    st.caption(
        "Configure Discord notifications for deadline reminders and data source updates. "
        "Settings are saved to `alert_settings.json` and used by the GitHub Actions workflow."
    )

    settings = load_settings()

    # =================================================================
    # Discord Configuration
    # =================================================================
    st.header("Discord Configuration")
    st.info(
        "The Discord webhook URL is stored in your `.env` file (or GitHub Actions secrets) "
        "for security. Set `DISCORD_WEBHOOK_URL` there."
    )

    discord_cfg = settings.get("discord", {})
    col1, col2 = st.columns(2)
    with col1:
        mention_user = st.text_input(
            "Mention User ID",
            value=discord_cfg.get("mention_user_id", ""),
            help="Discord user ID to @mention in alerts (e.g., 123456789012345678)",
        )
    with col2:
        mention_role = st.text_input(
            "Mention Role ID",
            value=discord_cfg.get("mention_role_id", ""),
            help="Discord role ID to @mention in alerts (e.g., 987654321098765432)",
        )

    # =================================================================
    # Deadline Alerts
    # =================================================================
    st.header("Deadline Alerts")
    st.caption(
        "Choose when to get reminded before each deadline. "
        "Draft waivers close 25.5h before the first kickoff; Classic transfers close 1.5h before. "
        "Draft **trade offers** close with waivers, or a further 24h earlier where "
        "your league requires trades to be approved."
    )

    all_window_options = service.WINDOW_OPTIONS

    dl = settings.get("deadline_alerts", {})
    draft_cfg = dl.get("draft", {})
    classic_cfg = dl.get("classic", {})
    trade_cfg = dl.get("trade", {})

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Draft")
        st.caption("Deadline: 25.5h before kickoff")
        draft_enabled = st.toggle(
            "Enable Draft deadline alerts",
            value=draft_cfg.get("enabled", False),
            key="draft_enabled",
        )
        saved_draft_windows = draft_cfg.get("alert_windows", [24, 6, 1])
        draft_windows = st.multiselect(
            "Alert me before deadline",
            options=all_window_options,
            default=[w for w in saved_draft_windows if w in all_window_options],
            format_func=lambda h: f"{h}h before",
            key="draft_windows",
            help="Select which reminder intervals you want before the Draft deadline",
        )

    with col2:
        st.subheader("Classic")
        st.caption("Deadline: 1.5h before kickoff")
        classic_enabled = st.toggle(
            "Enable Classic deadline alerts",
            value=classic_cfg.get("enabled", False),
            key="classic_enabled",
        )
        saved_classic_windows = classic_cfg.get("alert_windows", [24, 6, 1])
        classic_windows = st.multiselect(
            "Alert me before deadline",
            options=all_window_options,
            default=[w for w in saved_classic_windows if w in all_window_options],
            format_func=lambda h: f"{h}h before",
            key="classic_windows",
            help="Select which reminder intervals you want before the Classic deadline",
        )

    st.subheader("Draft Trades")
    st.caption(
        "Deadline: with waivers (25.5h before kickoff), or 49.5h before kickoff if "
        "your league requires administrator or manager approval. Needs "
        "FPL_DRAFT_LEAGUE_ID available to the notifier to read your league's setting; "
        "without it the earlier deadline is assumed and the alert says so."
    )
    trade_enabled = st.toggle(
        "Enable Draft trade deadline alerts",
        value=trade_cfg.get("enabled", False),
        key="trade_enabled",
    )
    saved_trade_windows = trade_cfg.get("alert_windows", [24, 6, 1])
    trade_windows = st.multiselect(
        "Alert me before deadline",
        options=all_window_options,
        default=[w for w in saved_trade_windows if w in all_window_options],
        format_func=lambda h: f"{h}h before",
        key="trade_windows",
        help="Select which reminder intervals you want before the trade deadline",
    )

    # =================================================================
    # Data Source Alerts
    # =================================================================
    st.header("Data Source Alerts")
    st.caption(
        "Get notified on Discord when new gameweek data becomes available. "
        "Checked every 15 minutes via GitHub Actions."
    )

    ds = settings.get("data_source_alerts", {})

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Rotowire")
        rotowire_enabled = st.toggle(
            "Enable Rotowire alerts",
            value=ds.get("rotowire", {}).get("enabled", False),
            key="rotowire_enabled",
        )
        st.caption("Alerts when the GW player rankings article is published.")

    with col2:
        st.subheader("Fantasy Football Pundit")
        ffp_enabled = st.toggle(
            "Enable FFP alerts",
            value=ds.get("ffp", {}).get("enabled", False),
            key="ffp_enabled",
        )
        st.caption("Alerts when FFP updates their projections spreadsheet for the current GW.")

    # =================================================================
    # Data Source Status
    # =================================================================
    st.header("Data Source Status")
    st.caption("Check whether data sources have published data for the current gameweek.")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Check Rotowire", key="check_rotowire"):
            with st.spinner("Checking Rotowire..."):
                r = service.check_source("rotowire")
                gw = r["gameweek"]
                if r["error"]:
                    st.error(f"Check failed: {r['error']}")
                elif r["available"]:
                    st.success(f"Rotowire GW {gw} rankings are available!")
                else:
                    st.warning(f"Rotowire GW {gw} rankings not yet published.")

    with col2:
        if st.button("Check FFP", key="check_ffp"):
            with st.spinner("Checking FFP..."):
                r = service.check_source("ffp")
                gw = r["gameweek"]
                if r["error"]:
                    st.error(f"Check failed: {r['error']}")
                elif r["available"]:
                    st.success(f"FFP GW {gw} projections are available!")
                else:
                    st.warning(f"FFP GW {gw} projections not yet updated.")

    # Show last alert state
    state = service.view()["alert_state"]
    last_rw, last_ffp = state["rotowire"], state["ffp"]
    if last_rw or last_ffp:
        st.caption(
            f"Last alerts sent ({state['season']}): Rotowire GW {last_rw}, FFP GW {last_ffp}"
        )

    # =================================================================
    # Test Alerts
    # =================================================================
    st.header("Test Alerts")
    st.caption(
        "Send a test message to Discord for each alert type to verify your webhook and mention settings are working."
    )

    def _send_test(kind: str, windows=None) -> bool:
        try:
            service.send_test(kind, mention_user, mention_role, windows)
            return True
        except Exception as e:
            st.error(f"Failed to send: {e}")
            return False

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Test Draft Deadline", key="test_draft"):
            if _send_test("draft", draft_windows):
                st.success("Draft deadline test alert sent!")

        if st.button("Test Rotowire Alert", key="test_rotowire"):
            if _send_test("rotowire"):
                st.success("Rotowire test alert sent!")

    with col2:
        if st.button("Test Classic Deadline", key="test_classic"):
            if _send_test("classic", classic_windows):
                st.success("Classic deadline test alert sent!")

        if st.button("Test FFP Alert", key="test_ffp"):
            if _send_test("ffp"):
                st.success("FFP test alert sent!")

    # =================================================================
    # Save / Reset
    # =================================================================
    st.divider()
    col1, col2, _ = st.columns([1, 1, 4])

    with col1:
        if st.button("Save Settings", type="primary"):
            try:
                service.save({
                    "discord": {"mention_user_id": mention_user, "mention_role_id": mention_role},
                    "deadline_alerts": {
                        "draft": {"enabled": draft_enabled, "alert_windows": draft_windows},
                        "classic": {"enabled": classic_enabled, "alert_windows": classic_windows},
                        "trade": {"enabled": trade_enabled, "alert_windows": trade_windows},
                    },
                    "data_source_alerts": {
                        "rotowire": {"enabled": rotowire_enabled},
                        "ffp": {"enabled": ffp_enabled},
                    },
                })
                st.success("Settings saved!")
            except (ValueError, OSError) as e:
                st.error(f"Failed to save settings: {e}")

    with col2:
        if st.button("Reset to Defaults"):
            try:
                service.reset()
                st.success("Settings reset to defaults! Refresh the page to see changes.")
            except OSError as e:
                st.error(f"Failed to reset settings: {e}")
