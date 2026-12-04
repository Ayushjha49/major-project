.PHONY: install test lint typecheck check smoke clean dashboard-install dashboard-build dashboard-check \
	gpu-image gpu-env gpu-smoke report report-adr report-clean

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

# M13 lab GPU server (docs/sops/gpu_server_runbook.md). Run on the server, from the repository root.
COMPOSE = UID=$$(id -u) GID=$$(id -g) docker compose -f docker/compose.yaml

gpu-image:  ## build the environment image (only after pyproject.toml / uv.lock change)
	$(COMPOSE) build

gpu-env:  ## environment + weights check in the image, needs a GPU → outputs/env_check/<ts>/env.json
	$(COMPOSE) run --rm triage python scripts/check_gpu_env.py --require-cuda

gpu-smoke:  ## acceptance test: TimeSformer fusion, 3 phases × 3 steps, synthetic data, on the GPU
	$(COMPOSE) run --rm triage python scripts/train.py gpu_smoke_synthetic

# M14 LaTeX report (report/README.md). Export first: scripts/export_report.py <evaluate.py --out> [--research]
report:  ## build report/main.pdf (needs TeX Live with latexmk); unexported results print [not yet measured]
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

report-adr:  ## regenerate Appendix A from docs/design_decisions.md
	uv run python scripts/make_adr_appendix.py

report-clean:
	cd report && latexmk -C main.tex

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
