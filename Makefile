.PHONY: setup run dev api web check test test-unit test-smoke waiver-alerts golden-record golden-check golden-freeze

VENV := venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
STREAMLIT := $(VENV)/bin/streamlit
PYTEST := $(VENV)/bin/pytest

# Create venv, install deps, copy .env, and enable the pre-push test hook
setup:
	python3.12 -m venv $(VENV)
	$(PIP) install -r requirements.txt
	test -f .env || cp .env.example .env
	git config core.hooksPath .githooks

# The app: API on :8100 + React on :5180 (see ./app)
run: dev

dev:
	./app dev

# The legacy Streamlit app on :8501, kept for a few gameweeks after cutover
legacy:
	./app legacy

api:
	./app api

web:
	./app web

# Offline tests, golden check, typecheck and web build
check:
	./app check

# Run the full test suite
test:
	$(PYTEST)

# Run unit tests only
test-unit:
	$(PYTEST) tests/common/

# Run smoke tests only
test-smoke:
	$(PYTEST) tests/draft/ tests/classic/ tests/fpl/

# Run Discord waiver alerts (same entrypoint used by GitHub Actions)
waiver-alerts:
	$(PYTHON) -m scripts.common.waiver_alerts

# Golden numbers -- the "a refactor moved no figure" gate (scripts/golden/)
golden-record:
	$(PYTHON) scripts/golden_numbers.py --record

golden-check:
	$(PYTHON) scripts/golden_numbers.py --check

golden-freeze:
	$(PYTHON) scripts/golden_numbers.py --freeze
