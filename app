#!/usr/bin/env bash
# One entry point for the app: FastAPI + React.
#
#   ./app dev      API on :8100 (reloading) + React on :5180   -- the new app
#   ./app api      API only
#   ./app web      React dev server only (expects the API on :8100)
#   ./app check    offline tests, golden check, typecheck, web build
#   ./app mobile-check  every page at phone + laptop width (Playwright); needs
#                  the app up (./app, or FPL_E2E_URL=http://127.0.0.1:8110)
#   ./app setup    venv + requirements, .env from .env.example, pre-push hook
#
#   The live copy (always on, also on your phone; deploy/live.sh):
#   ./app live setup | ./app deploy | ./app rollback | ./app live | ./app open | ./app logs
#   sudo ./app live keepawake install   stay awake on AC power, lid closed too
#
# A shell script rather than a Makefile, because `make` fails in some shells
# here on an xcrun arch mismatch.
#
# Ports 8100/5180 rather than the 8000/5173 defaults: Personal Finance's live
# service holds those on this machine, and a web server proxying to the wrong
# API is a silent failure, so both ports are strict.
set -euo pipefail
cd "$(dirname "$0")"
PY=venv/bin/python

api() { FPL_BACKGROUND_JOBS=1 exec "$PY" -m uvicorn api.app:app --host 127.0.0.1 --port "${FPL_API_PORT:-8100}" --reload \
          --reload-dir api --reload-dir scripts; }
web() { cd web && { [ -d node_modules ] || npm install; } && exec npm run dev; }

case "${1:-dev}" in
  dev)
    FPL_BACKGROUND_JOBS=1 "$PY" -m uvicorn api.app:app --host 127.0.0.1 --port "${FPL_API_PORT:-8100}" --reload \
      --reload-dir api --reload-dir scripts &
    API_PID=$!
    trap 'kill $API_PID 2>/dev/null' EXIT INT TERM
    (cd web && { [ -d node_modules ] || npm install; } && npm run dev)
    ;;
  api) api ;;
  web) web ;;
  mobile-check) cd web && exec npx playwright test "${@:2}" ;;
  live)     shift; exec deploy/live.sh "${@:-status}" ;;
  deploy|rollback|open|logs) exec deploy/live.sh "$@" ;;
  legacy) echo "The Streamlit app was removed in Dec 2026 (after GW17). Run ./app for the React app." >&2; exit 2 ;;
  setup)
    python3.12 -m venv venv
    venv/bin/pip install -r requirements.txt
    [ -f .env ] || cp .env.example .env
    git config core.hooksPath .githooks
    echo "Set up. Edit .env with your league/team IDs, then run ./app"
    ;;
  check)
    FPL_SKIP_LIVE_TESTS=1 "$PY" -m pytest -m "not live" -q
    "$PY" scripts/golden_numbers.py --check
    (cd web && npx tsc --noEmit && npm run build)
    ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
