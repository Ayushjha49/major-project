.PHONY: install test lint typecheck check smoke clean dashboard-install dashboard-build dashboard-check

install:
	uv sync --all-extras --group dev

test:
	uv run pytest

cov:
	uv run pytest --cov=triage --cov-report=term-missing

lint:
	uv run ruff check triage tests scripts
	uv run ruff format --check triage tests scripts

format:
	uv run ruff format triage tests scripts
	uv run ruff check --fix triage tests scripts

typecheck:
	uv run mypy triage

check: lint typecheck test

smoke:  ## whole pipeline on synthetic data → outputs/smoke/<ts>/reports/SUMMARY.md (pipeline test)
	uv run python scripts/smoke.py

# M12 dashboard (Node 22+, npm). Gate: `make check` and `make dashboard-check`.
dashboard-install:
	cd dashboard && npm ci --no-fund --no-audit

dashboard-check:  ## TypeScript strict type check + vitest (one worker, low memory)
	cd dashboard && npm run check

dashboard-build:  ## → dashboard/dist, served by scripts/serve.py at http://127.0.0.1:8000/ui/
	cd dashboard && npm run build

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
