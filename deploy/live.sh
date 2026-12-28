#!/usr/bin/env bash
# The live copy of the app: always on, the same URL on this Mac and your phone.
#
#   ./app live setup     one time: first release, the launchd service, and the
#                        private Tailscale address
#   ./app deploy         ship `main`: new release, build, restart, health check,
#                        automatic rollback if it does not come up
#                        (--ref <branch> to try a branch live before merging)
#   ./app rollback       back to the previous release
#   ./app live           status: running?, which commit, is it `main`, the URL
#   ./app open           open the live app in the browser
#   ./app logs           tail the service log
#   sudo ./app live keepawake install|uninstall   stay awake on AC power, lid
#                        closed included (./app live keepawake: its status)
#
# ── Why a copy, not the working checkout ─────────────────────────────────────
# The working checkout is in iCloud-synced Documents and switches branches.
# Serving from it would make whatever branch is checked out the live app the
# next time launchd restarts the process. The service instead runs from
#
#   ~/dev/fpl-live/current  ->  releases/<time>-<sha>
#
# an export of `main` (git archive), outside iCloud, whose local state
# (.env, league_settings.json, credentials, archive/, ...) is symlinked back to
# the working checkout: one set of settings and archives, while CODE only
# changes on deploy. A plain directory rather than a git worktree because this
# machine's git (2.35) can leak a worktree's sparse checkout into the shared
# config. Personal Finance's deploy/app.sh does the same; see
# docs/design/live-app.md.
#
# ── Ports ────────────────────────────────────────────────────────────────────
# Live API (which also serves web/dist): 127.0.0.1:8110. Not 8100/5180, so
# `./app` dev keeps working alongside it. Personal Finance holds tailnet :443
# (-> its Caddy on 8443) and 8000/8443 locally; this app takes tailnet :8445.
set -euo pipefail

WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="${FPL_LIVE_DIR:-$HOME/dev/fpl-live}"
RELEASES="$LIVE/releases"
CURRENT="$LIVE/current"
SHARED="$LIVE/shared"
KEEP_RELEASES=5
PORT=8110
TS_PORT=8445
LABEL=com.fplmanagement.api
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG_DIR="$HOME/Library/Logs/FPLApp"
KA_LABEL=com.fplmanagement.keepawake
KA_PLIST="/Library/LaunchDaemons/$KA_LABEL.plist"
KA_DIR="/Library/Application Support/FPLApp"
KA_LOG=/Library/Logs/FPLApp/keepawake.log
TAILSCALE=/Applications/Tailscale.app/Contents/MacOS/Tailscale
NODE_BIN="$HOME/.local/node-v22/bin"
PY312="$HOME/.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/bin/python3.12"
[[ -x "$PY312" ]] || PY312="$(command -v python3.12 || true)"
export PATH="$NODE_BIN:$PATH"

# Local, gitignored state the live app reads and writes, shared with the
# working checkout. alert_settings.json is tracked but the app writes it, so it
# is shared too. archive/ holds the committed FFP and projection archives plus
# the local Wrapped exports; the live app keeps writing them where `git` sees
# them. The SQLite cache is NOT shared with the working copy (a second process
# on a WAL file in iCloud is how the old one got corrupted). The live copy keeps
# its own in $SHARED, outside iCloud, across releases (FPL_CACHE_DB), so a
# deploy does not start cold.
STATE_FILES=(.env league_settings.json alert_settings.json .fpl_auth.json
             .fpl_pending_transfers.json .fpl_ft_overrides.json
             .fpl_lineup_confirmations.json)
STATE_DIRS=(archive)

say()  { printf '%s\n' "$*"; }
die()  { printf '%s\n' "$*" >&2; exit 1; }
uid()  { id -u; }
has_live() { [[ -L "$CURRENT" && -d "$CURRENT/" ]]; }

url() {
  local host
  host="$("$TAILSCALE" status --json 2>/dev/null \
          | "$WORK/venv/bin/python" -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))' 2>/dev/null)" || true
  if [[ -n "$host" ]]; then echo "https://$host:$TS_PORT"; else echo "http://127.0.0.1:$PORT"; fi
}

wait_ready() {
  local i
  for i in $(seq 1 30); do
    curl -fsS -m 2 "http://127.0.0.1:$PORT/api/ready" 2>/dev/null | grep -q '"ok"' && return 0
    sleep 1
  done
  return 1
}

# ── releases ────────────────────────────────────────────────────────────────

link_state() {  # release dir
  local r="$1" f d
  for f in "${STATE_FILES[@]}"; do
    # A missing file is still linked: the app writes in place (no temp file
    # + rename), so its first write goes through the link and creates the
    # file in the working copy. .env alone is only ever made by hand.
    [[ "$f" == .env && ! -e "$WORK/$f" ]] && continue
    rm -f "$r/$f"
    ln -s "$WORK/$f" "$r/$f"
  done
  for d in "${STATE_DIRS[@]}"; do
    rm -rf "${r:?}/$d"
    mkdir -p "$WORK/$d"
    ln -s "$WORK/$d" "$r/$d"
  done
  ln -s "$SHARED/venv" "$r/venv"
}

sync_venv() {
  local stamp="$SHARED/venv/.requirements.sha" want
  want="$(shasum -a 256 "$1/requirements.txt" | cut -d' ' -f1)"
  if [[ ! -x "$SHARED/venv/bin/python" ]]; then
    [[ -n "$PY312" ]] || die "No python3.12 found for the live venv."
    say "Creating the live venv (Python 3.12)..."
    "$PY312" -m venv "$SHARED/venv"
  fi
  if [[ "$(cat "$stamp" 2>/dev/null)" != "$want" ]]; then
    say "Installing Python requirements..."
    "$SHARED/venv/bin/pip" install -q -r "$1/requirements.txt"
    echo "$want" > "$stamp"
  fi
}

build_web() {  # release dir, previous release dir (may be empty)
  local r="$1" prev="$2"
  if [[ -n "$prev" && -d "$prev/web/node_modules" ]] \
     && cmp -s "$prev/web/package-lock.json" "$r/web/package-lock.json"; then
    cp -cR "$prev/web/node_modules" "$r/web/node_modules"   # APFS clone: instant
  else
    say "Installing web dependencies..."
    (cd "$r/web" && npm ci --silent --no-audit --no-fund)
  fi
  say "Building the web app..."
  (cd "$r/web" && npm run build --silent >/dev/null)
  [[ -f "$r/web/dist/index.html" ]] || die "Web build produced no index.html."
}

make_release() {  # sha, previous release -> echoes the new dir
  local sha="$1" prev="$2" dest
  dest="$RELEASES/$(date +%Y%m%d-%H%M%S)-${sha:0:7}"
  mkdir -p "$dest"
  git -C "$WORK" archive "$sha" | tar -x -C "$dest"
  echo "$sha" > "$dest/.release-commit"
  link_state "$dest"
  sync_venv "$dest" >&2
  build_web "$dest" "$prev" >&2
  echo "$dest"
}

prune_releases() {
  local keep cur
  cur="$(readlink "$CURRENT" || true)"
  # shellcheck disable=SC2012
  ls -1d "$RELEASES"/*/ 2>/dev/null | sed 's:/$::' | sort -r | tail -n +$((KEEP_RELEASES + 1)) \
    | while read -r keep; do [[ "$keep" == "$cur" ]] || rm -rf "$keep"; done
}

# ── the service ─────────────────────────────────────────────────────────────

write_plist() {
  mkdir -p "$LOG_DIR" "$(dirname "$PLIST")"
  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<!-- Written by deploy/live.sh in the FPL Management App; edit that, not this. -->
<plist version="1.0">
<dict>
    <key>Label</key><string>$LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$CURRENT/venv/bin/python</string>
        <string>-m</string><string>uvicorn</string><string>api.app:app</string>
        <string>--host</string><string>127.0.0.1</string>
        <string>--port</string><string>$PORT</string>
    </array>
    <key>WorkingDirectory</key><string>$CURRENT</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>FPL_BACKGROUND_JOBS</key><string>1</string>
        <key>FPL_WEB_DIST</key><string>$CURRENT/web/dist</string>
        <key>FPL_CACHE_DB</key><string>$SHARED/fpl_cache.db</string>
        <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
    </dict>
    <key>StandardOutPath</key><string>$LOG_DIR/api.log</string>
    <key>StandardErrorPath</key><string>$LOG_DIR/api.log</string>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ThrottleInterval</key><integer>10</integer>
</dict>
</plist>
EOF
}

# Rewrite the plist; succeed (0) only if its content changed. launchd reads a
# plist when the job is loaded, so a changed one needs a reload, not a kick.
write_plist_if_changed() {
  local old=""
  [[ -f "$PLIST" ]] && old="$(cat "$PLIST")"
  write_plist
  [[ "$old" != "$(cat "$PLIST")" ]]
}

loaded() { launchctl print "gui/$(uid)/$LABEL" >/dev/null 2>&1; }

restart() {  # [reload]  -- returns non-zero (never exits) so a deploy can roll back
  local i
  if [[ -n "${1:-}" ]] && loaded; then
    launchctl bootout "gui/$(uid)/$LABEL" 2>/dev/null || true
    # bootout returns before the job is gone; bootstrapping into a job still
    # being torn down fails with "5: Input/output error" (26 Dec 2026: the
    # service stayed down). Wait for it to go.
    for i in $(seq 1 30); do loaded || break; sleep 0.5; done
  fi
  if loaded; then
    launchctl kickstart -k "gui/$(uid)/$LABEL"
    return
  fi
  for i in $(seq 1 10); do
    launchctl bootstrap "gui/$(uid)" "$PLIST" 2>/dev/null && return 0
    sleep 1
  done
  say "launchctl could not load $PLIST" >&2
  return 1
}

# ── keep awake on AC power ──────────────────────────────────────────────────
# A sleeping Mac cannot answer the phone (27 Dec 2026: the lid closed on
# battery and the app was unreachable for 80 minutes while it ran fine). A root
# LaunchDaemon sets `pmset disablesleep` on AC power only; see keepawake.sh.

power_line() {
  local src dis
  src="$(pmset -g ps 2>/dev/null | head -1)"
  dis="$(pmset -g 2>/dev/null | awk '$1 == "SleepDisabled" {print $2}')"
  if [[ ! -f "$KA_PLIST" ]]; then
    say "Power:    keep-awake not installed: the app is offline whenever the Mac sleeps"
    say "          (sudo ./app live keepawake install)"
  elif [[ "$src" == *"'AC Power'"* && "${dis:-0}" == 1 ]]; then
    say "Power:    AC: stays awake (lid closed OK)"
  elif [[ "$src" == *"'AC Power'"* ]]; then
    say "Power:    AC, but sleep is NOT disabled yet (see $KA_LOG)"
  else
    say "Power:    battery: the Mac sleeps as usual, and the app is offline while it does"
  fi
}

ka_install() {
  [[ "$(id -u)" == 0 ]] || die "Needs root: sudo ./app live keepawake install"
  mkdir -p "$KA_DIR" "$(dirname "$KA_LOG")"
  install -m 0755 -o root -g wheel "$WORK/deploy/keepawake.sh" "$KA_DIR/keepawake.sh"
  # Remember the charger's idle-sleep setting once, so uninstall restores it.
  if [[ ! -f "$KA_DIR/ac-sleep.before" ]]; then
    pmset -g custom | awk '/^AC Power:/ {ac=1} ac && $1 == "sleep" {print $2; exit}' \
      > "$KA_DIR/ac-sleep.before"
  fi
  cat > "$KA_PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<!-- Written by deploy/live.sh in the FPL Management App; edit that, not this. -->
<plist version="1.0">
<dict>
    <key>Label</key><string>$KA_LABEL</string>
    <key>ProgramArguments</key>
    <array><string>/bin/bash</string><string>$KA_DIR/keepawake.sh</string></array>
    <key>StandardOutPath</key><string>$KA_LOG</string>
    <key>StandardErrorPath</key><string>$KA_LOG</string>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ThrottleInterval</key><integer>10</integer>
</dict>
</plist>
PLIST
  chown root:wheel "$KA_PLIST"; chmod 0644 "$KA_PLIST"
  launchctl bootout "system/$KA_LABEL" 2>/dev/null || true
  local i
  for i in $(seq 1 20); do launchctl print "system/$KA_LABEL" >/dev/null 2>&1 || break; sleep 0.5; done
  launchctl bootstrap system "$KA_PLIST"
  # Never idle-sleep on the charger (lid open). Display sleep is untouched.
  pmset -c sleep 0
  sleep 2
  say "Installed. On AC power the Mac now stays awake, lid closed included."
  power_line
}

ka_uninstall() {
  [[ "$(id -u)" == 0 ]] || die "Needs root: sudo ./app live keepawake uninstall"
  launchctl bootout "system/$KA_LABEL" 2>/dev/null || true
  rm -f "$KA_PLIST"
  pmset -a disablesleep 0
  local before
  before="$(cat "$KA_DIR/ac-sleep.before" 2>/dev/null || true)"
  [[ "$before" =~ ^[0-9]+$ ]] && pmset -c sleep "$before"
  rm -rf "$KA_DIR"
  say "Removed. The Mac sleeps normally again (charger idle sleep: ${before:-unchanged} min)."
}

cmd_keepawake() {
  case "${1:-status}" in
    install)   ka_install ;;
    uninstall) ka_uninstall ;;
    status)    power_line; if [[ -f "$KA_LOG" ]]; then tail -n 5 "$KA_LOG"; fi ;;
    *) die "Usage: ./app live keepawake [install|uninstall|status]" ;;
  esac
}

# ── commands ────────────────────────────────────────────────────────────────

cmd_deploy() {  # [--force] [--ref <branch or commit>]  (default: main)
  local sha prev new ref=main force=
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --force) force=1 ;;
      --ref) ref="${2:?--ref needs a branch or commit}"; shift ;;
      *) die "Unknown option: $1" ;;
    esac
    shift
  done
  sha="$(git -C "$WORK" rev-parse --verify "$ref^{commit}")" || die "No such ref: $ref"
  prev="$(readlink "$CURRENT" 2>/dev/null || true)"
  if [[ -n "$prev" && "$(cat "$prev/.release-commit" 2>/dev/null)" == "$sha" && -z "$force" ]]; then
    say "$ref (${sha:0:7}) is already live. (--force to rebuild.)"
    return 0
  fi
  mkdir -p "$RELEASES" "$SHARED"
  say "Deploying $ref ${sha:0:7}..."
  new="$(make_release "$sha" "$prev")"
  ln -sfn "$new" "$CURRENT"
  plist_changed=; write_plist_if_changed && plist_changed=1
  if restart "$plist_changed" && wait_ready; then
    prune_releases
    say "Live: ${sha:0:7}  ->  $(url)"
  else
    say "The new release did not come up; see $LOG_DIR/api.log"
    if [[ -n "$prev" ]]; then
      ln -sfn "$prev" "$CURRENT"
      restart
      wait_ready && say "Rolled back to $(basename "$prev")." || say "Rollback did not come up either."
    fi
    exit 1
  fi
}

cmd_rollback() {
  local cur prev
  cur="$(readlink "$CURRENT")"
  prev="$(ls -1d "$RELEASES"/*/ | sed 's:/$::' | sort -r | grep -vxF "$cur" | head -1)"
  [[ -n "$prev" ]] || die "No earlier release to roll back to."
  ln -sfn "$prev" "$CURRENT"
  restart
  wait_ready && say "Rolled back to $(basename "$prev")." || die "Did not come up; see $LOG_DIR/api.log"
}

cmd_setup() {  # [--ref <branch>]
  [[ -x "$TAILSCALE" ]] || die "Tailscale.app not found at $TAILSCALE."
  # Write the plist first; the deploy loads it. (Booting it out and straight
  # back in races: bootout is asynchronous, and bootstrap then fails with
  # "5: Input/output error".)
  write_plist
  cmd_deploy --force "$@"
  # Tailnet only (serve, never funnel): reachable from your own devices, not
  # the internet. --bg persists across reboots; tailscaled renews the cert.
  "$TAILSCALE" serve --bg --https "$TS_PORT" "http://127.0.0.1:$PORT"
  say ""
  say "Set up. The live app is at:  $(url)"
  say "On your phone: install Tailscale, sign in with the same account, open that URL."
}

cmd_status() {
  local sha main_sha
  if ! has_live; then say "No live copy yet. Run: ./app live setup"; return; fi
  sha="$(cat "$CURRENT/.release-commit" 2>/dev/null)"
  main_sha="$(git -C "$WORK" rev-parse main)"
  say "Release:  $(basename "$(readlink "$CURRENT")")"
  if [[ "$sha" == "$main_sha" ]]; then say "Commit:   ${sha:0:7} (= main)"
  else say "Commit:   ${sha:0:7}  (main is ${main_sha:0:7}: run ./app deploy)"; fi
  if curl -fsS -m 2 "http://127.0.0.1:$PORT/api/ready" >/dev/null 2>&1; then say "Service:  up"
  else say "Service:  DOWN (see ./app logs)"; fi
  say "URL:      $(url)"
  power_line
}

case "${1:-status}" in
  deploy)   shift; cmd_deploy "$@" ;;
  rollback) cmd_rollback ;;
  setup)    shift; cmd_setup "$@" ;;
  status)   cmd_status ;;
  keepawake) shift; cmd_keepawake "$@" ;;
  open)     open "$(url)" ;;
  logs)     tail -n 100 -f "$LOG_DIR/api.log" ;;
  url)      url ;;
  *)        sed -n '2,10p' "$0"; exit 2 ;;
esac
