#!/usr/bin/env bash
# One entry point for both frontends during the React migration.
#
#   ./app dev      API on :8100 (reloading) + React on :5180   -- the new app
#   ./app api      API only
#   ./app web      React dev server only (expects the API on :8100)
#   ./app legacy   Streamlit on :8501                          -- the legacy app
#   ./app check    offline tests, golden check, typecheck, web build
#   ./app setup    venv + requirements, .env from .env.example, pre-push hook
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
  legacy) exec venv/bin/streamlit run main.py ;;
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
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
