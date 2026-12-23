VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
PYTEST ?= $(if $(wildcard $(VENV)/bin/pytest),$(VENV)/bin/pytest,pytest)
ISSUE ?= Fix the reported issue

.PHONY: setup run test lint

setup:
	@if [ ! -d "$(VENV)" ]; then python3 -m venv $(VENV); fi
	@$(VENV)/bin/pip install -r requirements.txt

run:
	$(PYTHON) -m ai_harness.main --issue "$(ISSUE)"

test:
	$(PYTEST)

lint:
	$(PYTHON) -m ruff check ai_harness tests benchmarks
