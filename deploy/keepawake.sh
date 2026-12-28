#!/bin/bash
# Keep this Mac awake while it is on AC power, lid closed included, so the live
# app stays reachable from the phone. On battery it sleeps as usual.
#
# Runs as root under the LaunchDaemon com.fplmanagement.keepawake, which
# `sudo ./app live keepawake install` writes (deploy/live.sh). The install
# copies this file out of the iCloud-synced checkout to
# /Library/Application Support/FPLApp/, because a root daemon cannot rely on
# reading ~/Documents.
#
# Why `pmset disablesleep` and not `caffeinate`: macOS sleeps on lid close
# whatever assertions are held, unless an external display is attached or
# SleepDisabled is set. SleepDisabled is global (battery too), so this loop
# sets it only while on AC power and clears it the moment the Mac unplugs.
# Fails safe: a power source it cannot read clears it.
# See docs/design/live-app.md, "Why the phone sometimes can't reach it".
#
#   keepawake.sh          the loop (what the daemon runs)
#   keepawake.sh --once   one pass, then exit (tests and manual checks)
set -u

INTERVAL="${KEEPAWAKE_INTERVAL:-30}"
PMSET="${KEEPAWAKE_PMSET:-/usr/bin/pmset}"

log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }

# "ac", "battery" or "unknown".
power_source() {
  local line
  line="$("$PMSET" -g ps 2>/dev/null | head -1)" || { echo unknown; return; }
  case "$line" in
    *"'AC Power'"*)      echo ac ;;
    *"'Battery Power'"*) echo battery ;;
    *)                   echo unknown ;;
  esac
}

# "1", "0" (SleepDisabled is absent from `pmset -g` until first set).
sleep_disabled() {
  local v
  v="$("$PMSET" -g 2>/dev/null | awk '$1 == "SleepDisabled" {print $2}')"
  echo "${v:-0}"
}

one_pass() {
  local src want have
  src="$(power_source)"
  if [[ "$src" == ac ]]; then want=1; else want=0; fi
  have="$(sleep_disabled)"
  if [[ "$have" != "$want" ]]; then
    if "$PMSET" -a disablesleep "$want" >/dev/null 2>&1; then
      log "power=$src: disablesleep $have -> $want"
    else
      log "power=$src: pmset disablesleep $want FAILED"
    fi
  fi
}

if [[ "${1:-}" == --once ]]; then one_pass; exit 0; fi

log "started (every ${INTERVAL}s)"
# Clear on the way out, so stopping the daemon never leaves the Mac unable to
# sleep on battery.
trap 'log "stopping: disablesleep 0"; "$PMSET" -a disablesleep 0 >/dev/null 2>&1; exit 0' TERM INT
while true; do
  one_pass
  sleep "$INTERVAL" &
  wait $!
done
