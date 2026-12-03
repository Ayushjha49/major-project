.PHONY: install test lint typecheck check smoke clean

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

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
