# Deadline alerts (Discord notifier)

`scripts/common/waiver_alerts.py`, run by `.github/workflows/fpl-notifications.yml`.
It sends Discord reminders for the Draft waiver deadline, the Draft trade deadline
and the Classic transfer deadline, plus the Rotowire/FFP "data is out" notices.

## The GW16 miss (2026-12-18)

No Draft waiver reminder was sent for GW16 (waivers closed 2026-12-18 11:00 UTC).
The workflow was declared `*/15 * * * *`, but GitHub ran it every 3–8 hours
(Dec 17–18: 09:12, 15:49, 20:15, 23:44, 02:46, 09:05 UTC). A reminder fired only
when a run landed within ±30 min of 24h / 6h / 1h before the deadline, and the two
nearest runs fell 8.2h and 1.9h before it. Neither matched, so nothing was sent,
and every run reported success. The projection-snapshot job had already hit the
same throttling (see `projection-accuracy.md`).

Two changes, both needed:

1. **An external trigger.** cron-job.org POSTs `workflow_dispatch` every 15
   minutes, around the clock. The GitHub cron stays as a fallback.
2. **Catch-up windows** (`scripts/common/alert_state.py`). A window is *due* once
   the deadline is no further away than it and the window has not been sent for
   that `(kind, gameweek)`. A late run sends one reminder, for the smallest due
   window, quotes the real time left ("~1.9h"), and marks every window it has
   passed as sent, so a reminder never goes backwards in urgency. Nothing is sent
   after the deadline. A Discord post that fails is not marked as sent; the next
   run retries it.

Replaying the miss with `FPL_ALERTS_NOW=2026-12-18T09:05:00Z` now sends the
reminder ("due in ~1.9h"). The regression test is `tests/common/test_alert_catch_up.py`.

## State

`.alert_state.json` (gitignored) holds the sent windows per `kind:gw`, the season,
and `last_run`. Actions carries it between runs in the Actions cache: it is restored
newest-first and saved every run, even after a later step fails. It is not kept in
`alert_settings.json`, because that file is committed to a public repo and this
state will later record whether waiver claims were recommended and entered.

Losing the file (a cache miss) costs at most one repeated reminder, never a missed
one. State from another season is discarded, because GW numbers repeat.

**Heartbeat.** Each run records `last_run`. When the previous run was over an hour
ago and a deadline is less than 26 hours away, the reminder adds a line saying it
may be late. A stalled scheduler then shows up in Discord rather than only in logs
nobody reads.

## Which gameweek

`_get_current_gameweek()` stays on gameweek N until its last match finishes. For a
midweek gameweek, though, N+1's waivers (and Classic deadline) close while N is
still being played. `_next_open_deadline()` therefore takes the first of N, N+1
whose deadline is still ahead. The trade alert already did this
(`resolve_trade_deadline`).

The Classic deadline is FPL's published `deadline_time`, read from the Draft
bootstrap (Draft and Classic publish the same value; checked GW16–19 on 2026-12-18),
and falls back to kickoff − 1.5h.

## Setting up the external trigger (once, by hand)

The fine-grained token from the snapshot job works here if it covers this
repository with **Actions: Read and write**. Otherwise, create one the same way.

1. In cron-job.org, create a job:
   `POST https://api.github.com/repos/<owner>/FPL-Management-App/actions/workflows/fpl-notifications.yml/dispatches`,
   with headers `Authorization: Bearer <token>`,
   `Accept: application/vnd.github+json` and
   `X-GitHub-Api-Version: 2022-11-28`, and body `{"ref":"main"}`. Schedule it
   every 15 minutes, all hours, every day, and turn on its failure notification.
   GitHub answers 204.
2. Check `gh run list --workflow fpl-notifications.yml`: the runs show the event
   `workflow_dispatch`, about 15 minutes apart.

The workflow's `concurrency` group queues a dispatched run behind a cron run, so
the two cannot read the same state and send a reminder twice.

## Dry run

```bash
DISCORD_WEBHOOK_URL=<a test channel's webhook> \
FPL_ALERTS_NOW=2026-12-25T09:00:00Z \
python -m scripts.common.waiver_alerts
```

`FPL_ALERTS_NOW` pins the clock. The run writes `.alert_state.json` locally. That
never reaches Actions, but delete it afterwards so the next local run starts clean.
