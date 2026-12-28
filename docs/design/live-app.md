# The live app

An always-on copy of `main`, reachable at one fixed private URL from this Mac
and from your phone, without opening a terminal. Built 24 Dec 2026 and modelled
on Personal Finance's `deploy/app.sh`. The script is `deploy/live.sh`, reached
through `./app`.

```
phone / browser (tailnet only)
  -> https://<this-mac>.<tailnet>.ts.net:8445    tailscaled: TLS + cert renewal
  -> http://127.0.0.1:8110                       uvicorn, launchd com.fplmanagement.api
       /api/*   the routers
       else     web/dist (FPL_WEB_DIST), index.html for client routes
```

## Commands

```
./app live setup [--ref <branch>]   one time: first release, launchd service, tailscale serve
./app deploy [--ref <branch>]       ship main (or try a branch live); health check + rollback
./app rollback                      previous release
./app live                          status: up?, commit, behind main?, URL
./app open | ./app logs
```

Deploying is a manual step after a merge. The working copy's `./app` (Vite on
5180, API on 8100) is unaffected and can run at the same time.

## Why it is built this way

- **A copy, not the working checkout.** The checkout lives in iCloud-synced
  Documents and switches branches. Served from there, a feature branch would go
  live the next time launchd restarted the process. Releases are `git archive`
  exports under `~/dev/fpl-live/releases/<time>-<sha>`, and `current` is a symlink,
  so a rollback just repoints it. The last 5 are kept. It is not a git worktree,
  because this machine's git (2.35) can leak a worktree's sparse checkout into
  the shared config (Personal Finance hit this).
- **The state is shared and the code is not.** `.env`, `league_settings.json`,
  `alert_settings.json`, `.fpl_auth.json`, `.fpl_pending_transfers.json`,
  `.fpl_ft_overrides.json`, `.fpl_lineup_confirmations.json` and `archive/`
  are symlinks back to the working checkout. That gives one set of settings,
  and the FFP and projection archives land where git sees them. The link holds
  because the app writes these files in place. **A temp-file-plus-rename write
  to any of them would replace the link with a private copy** and quietly fork
  the state. Deleting has the same trap: `fpl_auth.clear_auth()` unlinks the
  resolved path.
- **The SQLite cache is not shared with the working copy**, because two
  processes on a WAL file in iCloud is how the old one was corrupted. The live
  service keeps its own at `~/dev/fpl-live/shared/fpl_cache.db`
  (`FPL_CACHE_DB`), outside iCloud, and it carries over between releases. At
  first each release started cold, and Availability then took about 6 minutes
  on its first load after a deploy; with the shared cache it takes 7.6 s
  (26 Dec 2026).
- **A deploy rewrites the plist and reloads the job when it changed** (launchd
  reads a plist only at load). `bootout` returns before the job is gone, so the
  reload waits for it. Bootstrapping too early fails with "5: Input/output
  error", and the first version of this left the service down without rolling
  back. A failed restart now takes the rollback path.
- **One process.** When `FPL_WEB_DIST` is set (only the live service sets it),
  FastAPI serves the React build itself, so no Caddy is needed. An unknown
  `/api/...` stays a JSON 404 and is never `index.html`
  (`tests/api/test_api_web_build.py`).
- **Ports.** The live service uses 8110 locally and 8445 on the tailnet.
  Personal Finance holds tailnet 443 (pointing at its Caddy on 8443) and local
  8000; dev holds 8100 and 5180. It uses `tailscale serve`, never `funnel`,
  so it is reachable only from your own tailnet devices. The API has no
  authentication, so that boundary is the only one. **If the tailnet is ever
  shared with someone else, add an identity check** on `Tailscale-User-Login`
  (which serve injects) before they join.
- **No `--reload`** in the service: it watches files and restarts mid-request.
- **Background jobs** (`FPL_BACKGROUND_JOBS=1`) run in the live service too:
  the transfer-news warmer and the projection-source warmer (`blended_pool`
  every 240s, so a first open from the phone finds every feed fresh). With dev
  running as well, each warmer runs twice. That is harmless, because each
  process warms its own cache.
- A shared venv (`~/dev/fpl-live/shared/venv`, Python 3.12) is re-synced only
  when `requirements.txt` changes. `node_modules` is APFS-cloned from the
  previous release when `package-lock.json` is unchanged.

Logs go to `~/Library/Logs/FPLApp/api.log`.

## Why the phone sometimes can't reach it

**27 Dec 2026.** The phone could not open the app. The service was fine: the
MacBook had gone into Clamshell Sleep at 13:44 (lid closed, on battery at 6%)
and stayed asleep until 15:04. The log had no request in that window, because
none arrived. A sleeping laptop is not a server, and no change to the app can
make it answer.

A paid always-on host (about $5 a month) was ruled out on cost. What is built
instead is the best that is free. **The accepted limit: on battery, or away from
power and Wi-Fi, the app is offline.**

### Awake on AC power: `sudo ./app live keepawake install`

- macOS sleeps on lid close whatever assertions are held. `caffeinate -s` does
  not stop it; only an external display or `pmset disablesleep 1` does.
- `disablesleep` is global, so left on it would also keep a Mac in a bag awake
  on battery. A root LaunchDaemon (`com.fplmanagement.keepawake`, running
  `deploy/keepawake.sh`) checks the power source every 30s and sets it to 1 on
  AC power and 0 otherwise. An unreadable power source, or the daemon stopping,
  sets 0.
- The install copies the script to `/Library/Application Support/FPLApp/`,
  because a root daemon cannot count on reading iCloud-synced `~/Documents`. It
  also sets the charger's idle sleep to Never (`pmset -c sleep 0`) and records
  the old value, which `keepawake uninstall` restores.
- `./app live` prints a `Power:` line saying whether the Mac will stay up. The
  log is `/Library/Logs/FPLApp/keepawake.log`.
- This also keeps Personal Finance's live copy up while the Mac is plugged in.

### The offline view: the last data, labelled with its age

When the Mac is unreachable, the phone opens on the last data it loaded, under
a yellow banner that says when that data was saved. It is never shown as live.

- **The shell** comes from a service worker (`web/public/sw.js`). Navigations go
  to the network first and fall back to the cached `index.html` after 4s,
  because a sleeping Mac makes a request hang rather than fail. `/assets/*` are
  cache-first. The worker never caches `/api/*`. It is the same file in every
  build, so it is not reinstalled on deploy. Instead, an `index.html` that differs
  from the cached copy makes it precache the new build's assets (from
  `sw-assets.json`, which a plugin in `vite.config.ts` writes) and drop the old ones.
- **The data** is TanStack Query's cache, saved to IndexedDB (localStorage's
  ~5MB is too small for the Hub). Saved data lasts 7 days and is dropped by the next
  build (`buster: __BUILD_ID__`). `gcTime` matches the 7 days, or restored
  data would leave memory before it is shown.
- **Unreachable** is decided in `web/src/lib/reach.ts` and handed to TanStack's
  `onlineManager`. While offline, a query *pauses* on its data rather than
  failing, so the 159 `QueryState` call sites needed no change. A request still
  running after 6s probes `/api/ready`. If the probe answers, the request keeps
  waiting, since some pages are slow on purpose. If it does not, the request is
  abandoned as unreachable. A 502 or 504 (from `tailscale serve`, the service
  down) also counts as unreachable; the API's own JSON 503 does not. The
  app also probes once at start-up, on focus, and every 15s while offline.
- **Writes never queue.** Mutations run with `networkMode: "always"`, are never
  saved, and fail at once with "Offline … Nothing was saved." A claim
  acknowledgement or lineup confirmation replayed hours later could act on a
  stale week.
- Every request goes through `api.ts`'s `apiFetch`, the pages' own small
  `post` helpers included, or it would hang with no banner.
- Online but showing saved data more than 15 minutes old while it refreshes,
  a quieter blue note says so.

Measured on 28 Dec 2026 (Playwright, iPhone viewport, server frozen with
`kill -STOP` as a stand-in for sleep): shell in 4.0s, banner at 8.4s with
the saved data shown. With the server killed: banner in 34ms, and a save
refused in 60ms with nothing written.
